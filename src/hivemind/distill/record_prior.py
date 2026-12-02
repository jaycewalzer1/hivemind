"""The stored search prior of HDST v4/v5 records (selfplay --record-prior; hivemind.distill.data has the layout)
for surprise weighting (strength plan rank 6, distill-train --surprise-stored-prior).

A record with a stored prior carries, for each of its policy entries (every legal move and the pass of each
board on turn), the root's network prior as the search made it: softmax at the engine's policy temperature, the
wait offset added when on, before Dirichlet noise, plan carry, the hybrid pass floor and enhanced checks. So the
surprise KL(search policy || prior) of such a record is against the prior that search really started from, also
for replay rows from older generators. Records without one (v2/v3 chunks, or a v4 record written without it) keep
the recomputed prior (distill-train --surprise-prior).
"""
import numpy as np


def ensure(chunk):
    """Adds has_prior [N] False and an empty-valued prior_probability to a chunk without a stored prior."""
    if "has_prior" not in chunk:
        chunk["has_prior"] = np.zeros(len(chunk["value"]), bool)
        chunk["prior_probability"] = np.zeros(len(chunk["policy_probability"]), np.float16)
    return chunk


def dataset_class(base=None):
    """`base` (default DistillDataset) with the stored priors in each batch: `prior` [(dense [B, 4672], has [B])]
    per board, the dense prior normalised over the board's entries (zeros where the record has none)."""
    import torch

    from hivemind.distill.data import POLICY_SIZE, DistillDataset

    class RecordPriorDataset(base or DistillDataset):
        def __init__(self, chunks, device, source=0):
            chunks = [ensure(chunk) for chunk in chunks]
            super().__init__(chunks, device, source=source)
            cat = lambda key: np.concatenate([c[key] for c in chunks])  # noqa: E731
            self.has_prior = torch.from_numpy(cat("has_prior").astype(bool)).to(device)
            self.prior_probability = torch.from_numpy(cat("prior_probability").astype(np.float16)).to(device)

        def prior_targets(self, index, board):
            counts = self.policy_counts[index, board]
            starts = self.policy_starts[index, board]
            total = int(counts.sum())
            prior = torch.zeros(len(index), POLICY_SIZE, device=self.device)
            if total:
                rows = torch.repeat_interleave(torch.arange(len(index), device=self.device), counts,
                                               output_size=total)
                offsets = torch.cumsum(counts, 0) - counts
                within = torch.arange(total, device=self.device) - torch.repeat_interleave(
                    offsets, counts, output_size=total)
                entries = torch.repeat_interleave(starts, counts, output_size=total) + within
                prior.index_put_((rows, self.policy_index[entries].long()),
                                 self.prior_probability[entries].float(), accumulate=True)
            mass = prior.sum(1, keepdim=True)
            has = self.has_prior[index] & (counts > 0) & (mass.squeeze(1) > 0)
            return prior / mass.clamp_min(1e-8), has

        def batch(self, index):
            out = super().batch(index)
            out["prior"] = [self.prior_targets(index, board) for board in (0, 1)]
            return out

    return RecordPriorDataset

