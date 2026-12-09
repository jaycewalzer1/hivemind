"""Train a student network on the teacher's policy, WDL and moves-left.

    hivemind distill-train --data data/distill/train --val data/distill/val \\
        --size twin-m --out artifacts/distill/twin-m

Data comes from the engine's `gendistill` command (raw teacher outputs)
and, optionally, `hivemind selfplay --distill-output` (--search-data: MCTS
visit distributions, root Q, and finished-game WDL and moves-left targets). Every
batch mixes the two in a fixed proportion (--search-fraction, by default
their share of all positions). Generate validation sets with their own seeds
so they share no games with the training sets.

An epoch visits every raw position once: chunks are shuffled, loaded a window
at a time, and each window is shuffled and consumed without replacement; the
search pool cycles the same way alongside, and so does --replay-data (older
self-play, a replay buffer) in its own share of each batch. The best
checkpoint by validation loss is exported to ONNX with the same inputs and
outputs as the teacher, so the engine loads it with --model.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hivemind.architectures.twin_board import (
    STEM_WEIGHT,
    TWIN_BOARD_SIZES,
    extra_outputs,
    get_twin_board_model,
    load_twin_board_checkpoint,
)
from hivemind.distill.data import DistillDataset, chunk_paths, chunk_positions, head_chunk, read_chunk
from hivemind.constants import NUM_CLOCKED_CHANNELS_PER_BOARD, NUM_WIDE_CHANNELS_PER_BOARD
from hivemind.paths import PROJECT_ROOT


TERMS = ("policy_a", "policy_b", "wdl", "value", "moves_left", "arrivals", "think_gain", "wait", "kl_anchor",
         "opp_reply", "pass_anchor", "final_material", "optimistic_policy")
# Wave 2b arrivals loss: per piece type P, N, B, R, Q, the same in all four
# pockets; a lost queen in a partner's pocket matters most.
ARRIVALS_TYPE_WEIGHTS = (1.0, 2.0, 2.0, 2.0, 4.0)


def amp_autocast_dtype(device):
    """bfloat16 on Ampere+ (SM >= 8.0), float16 on Turing/Volta (SM < 8.0) where
    PyTorch emulates bfloat16 in software (~30x slower and skipped by torch.compile)."""
    if device.type != "cuda":
        return torch.bfloat16
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def arrivals_loss(predicted, target):
    """Per-row weighted mean squared error over the 20 arrival counts."""
    weights = predicted.float().new_tensor(ARRIVALS_TYPE_WEIGHTS).repeat(4)
    return ((predicted.float() - target.float()) ** 2 * weights).sum(1) / weights.sum()


def think_gain_loss(logits, target, mask):
    """Spec v7 think_gain term: binary cross-entropy on the two logits [A, B],
    labelled boards only. Per row: (mean BCE over its labelled boards, number
    of labelled boards), so the normalized term is the mean over labelled
    boards and a row without labels contributes no loss and no gradient."""
    bce = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    mask = mask.float()
    count = mask.sum(1)
    return (bce * mask).sum(1) / count.clamp_min(1), count


# talisman docs/time_strength_runs.md: --train-heads, the wait head and the KL
# anchor. The pass is entry 0 of each board's policy (the engine's
# get_fast_policy_index; the map's 64 "pass" entries resolve to index 0).
PASS_INDEX = 0
TRAIN_HEADS = ("all", "strength", "time")
# Parameters --train-heads time trains and --train-heads strength freezes.
TIME_HEADS = ("wait_head.", "think_gain_head.")
# Terms --train-heads time leaves at weight 0 (their parameters are frozen).
STRENGTH_TERMS = ("policy_a", "policy_b", "wdl", "value", "moves_left", "arrivals", "kl_anchor", "pass_anchor")
# Strength plan rank 7 (docs/time_strength_runs.md section 8): the opponent-reply term's weight when on.
DEFAULT_OPP_REPLY_WEIGHT = 0.15
# Rank 7's other half: the end-of-game material/pocket term's weight when on (small: an auxiliary regression).
DEFAULT_FINAL_MATERIAL_WEIGHT = 0.1
# v9 KataGo optimistic policy head's default loss weight when on.
DEFAULT_OPTIMISTIC_POLICY_WEIGHT = 0.5


class Heads:
    """What the trainer's loss adds to today's (None in _loss_rows: nothing).

    mode: --train-heads ("all", "strength": the policy loss over non-pass
    actions only, "time"); wait: train the wait head's term; anchor: the KL
    anchor network (frozen, eval) or None, and `anchor_narrow` when it reads
    the 78 narrow planes of wide inputs."""

    def __init__(self, mode="all", wait=False, anchor=None, anchor_narrow=False, opp_reply=False, surprise=0.0,
                 prior=None, prior_narrow=False):
        self.mode, self.wait, self.anchor, self.anchor_narrow = mode, wait, anchor, anchor_narrow
        # Strength plan ranks 7 and 6 (section 8): the opponent-reply term, and surprise weighting with its
        # prior network (frozen, eval; prior_narrow like anchor_narrow).
        self.opp_reply, self.surprise, self.prior, self.prior_narrow = opp_reply, surprise, prior, prior_narrow
        # Audit 2026-11-29 (strength mode): pass_ref, the frozen network whose pass-vs-move split the pass anchor
        # holds (pass_ref_narrow like anchor_narrow), and mass_weight, each row's policy loss weighted by the
        # target's non-pass share.
        self.pass_ref, self.pass_ref_narrow, self.mass_weight = None, False, False
        # Rank 7's other half: the end-of-game material/pocket head's term (training only).
        self.final_material = False
        # Rank 6 with a stored prior (--surprise-stored-prior): the KL against the record's own root prior where the
        # record has one (hivemind.distill.record_prior), the recomputed prior (self.prior) elsewhere.
        self.stored_prior = False
        # v9 KataGo optimistic policy head: upweights policy targets on rows with positive value surprise.
        self.optimistic_policy = False


def opp_reply_loss(logits, targets):
    """The opponent-reply term: per board, cross-entropy of the head's softmax over all 4672 entries (the
    opponent's legal set is not known at our record) against the label (hivemind.distill.opp_reply). Per row:
    (mean over its labelled boards, their number)."""
    losses, valids = [], []
    for board_logits, (target, mask) in zip(logits, targets):
        log_probs = F.log_softmax(board_logits.float(), dim=1)
        losses.append(-(target * log_probs).sum(1))
        valids.append(mask.float())
    loss, valid = torch.stack(losses, 1), torch.stack(valids, 1)
    count = valid.sum(1)
    return (loss * valid).sum(1) / count.clamp_min(1), count


def final_material_loss(predicted, target, mask):
    """The end-of-game material/pocket term: per row the mean squared error over the 40 values (counts / 8,
    hivemind.distill.final_material), and the row's label mask."""
    return ((predicted.float() - target.float()) ** 2).mean(1), mask.float()


def optimistic_policy_loss(opt_logits, policies, value_pred, value_target):
    """KataGo optimistic policy loss: cross-entropy over legal moves weighted by
    positive value surprise sigmoid(3 * (z_val - 1.2)), where
    z_val = (value_target - value_pred.detach()) / rms_error."""
    with torch.no_grad():
        residual = (value_target.float() - value_pred.detach().float().squeeze(1)).clamp(-2.0, 2.0)
        finite = torch.isfinite(residual)
        residual = torch.where(finite, residual, torch.zeros_like(residual))
        sigma = torch.sqrt((residual ** 2).mean().clamp_min(1e-4))
        z = (residual / sigma).clamp(-5.0, 5.0)
        opt_w = torch.sigmoid(3.0 * (z - 1.2))
        opt_w = opt_w / opt_w.mean().clamp_min(1e-6)
    losses, valids = [], []
    for logits, (target, legal, mask) in zip(opt_logits, policies):
        log_probs = F.log_softmax(logits.float().masked_fill(~legal, float("-inf")), dim=1)
        ce = -torch.where(legal, target * log_probs, 0.0).sum(1)
        losses.append(ce)
        valids.append(mask.float() * opt_w)
    loss, valid = torch.stack(losses, 1), torch.stack(valids, 1)
    count = valid.sum(1)
    return (loss * valid).sum(1) / count.clamp_min(1e-6), count


def surprise_kl(policy_targets, prior_logits):
    """Per row: KL(target || prior) over each board's legal actions, averaged over the boards on turn, and
    whether the row has any (a playout-cap fast record has none)."""
    kls, valids = [], []
    for (target, legal, mask), prior in zip(policy_targets, prior_logits):
        log_q = torch.where(legal, F.log_softmax(prior.float().masked_fill(~legal, float("-inf")), dim=1), 0.0)
        positive = legal & (target > 0)
        log_p = torch.where(positive, target.clamp_min(1e-30).log(), 0.0)
        kls.append(torch.where(positive, target * (log_p - log_q), 0.0).sum(1).clamp_min(0))
        valids.append(mask.float())
    kl, valid = torch.stack(kls, 1), torch.stack(valids, 1)
    count = valid.sum(1)
    return (kl * valid).sum(1) / count.clamp_min(1), count > 0


def stored_prior_kl(policy_targets, stored):
    """Per row: KL(target || stored prior) over each board's legal actions, the stored prior (record_prior,
    normalised over the record's entries) renormalised over them (so over the non-pass actions when the caller
    passes non_pass_targets), averaged over the boards on turn; and whether every such board has a stored prior."""
    kls, valids, covered = [], [], []
    for (target, legal, mask), (prior, has) in zip(policy_targets, stored):
        q = torch.where(legal, prior.float(), 0.0)
        q = q / q.sum(1, keepdim=True).clamp_min(1e-12)
        positive = legal & (target > 0)
        log_p = torch.where(positive, target.clamp_min(1e-30).log(), 0.0)
        log_q = torch.where(positive, q.clamp_min(1e-8).log(), 0.0)
        kls.append(torch.where(positive, target * (log_p - log_q), 0.0).sum(1).clamp_min(0))
        valids.append(mask.float())
        covered.append(has | ~mask)
    kl, valid = torch.stack(kls, 1), torch.stack(valids, 1)
    return (kl * valid).sum(1) / valid.sum(1).clamp_min(1), covered[0] & covered[1]


@torch.no_grad()
def surprise_weights(batch, heads):
    """Strength plan rank 6: per-row loss weights (1 - s) + s * KL_i / mean KL, s = heads.surprise, on search
    rows (source 1) with a policy; every other row 1. KL(target || prior): with heads.stored_prior the record's
    own stored root prior (HDST v4/v5, selfplay --record-prior) where every board on turn has one, else the prior
    recomputed by heads.prior. The mean is over the batch's weighted rows, so their mean weight is 1; the weights
    carry no gradient."""
    source = batch.get("source", torch.zeros_like(batch["value"]))
    policies = batch["policy"]
    if heads.mode == "strength":
        policies = [non_pass_targets(*policy) for policy in policies]
    stored, covered = None, None
    if heads.stored_prior and "prior" in batch:
        stored, covered = stored_prior_kl(policies, batch["prior"])
    if covered is not None and bool(covered.all()):
        kl, has_policy = stored, (policies[0][2] | policies[1][2])
    else:
        planes = batch["planes"]
        if heads.prior_narrow:
            from hivemind.wide import narrow_inputs
            planes = narrow_inputs(planes)
        prior = heads.prior(planes)[1]
        kl, has_policy = surprise_kl(policies, prior)
        if covered is not None:
            kl = torch.where(covered, stored, kl)
    eligible = (source == 1) & has_policy
    weights = torch.ones_like(kl)
    if bool(eligible.any()):
        mean = kl[eligible].mean()
        if float(mean) > 1e-12:
            weights = torch.where(eligible, (1 - heads.surprise) + heads.surprise * kl / mean, weights)
    return weights


def non_pass_targets(target, legal, mask):
    """One board's (target, legal, mask) with the pass taken out: its target
    entry zeroed and the rest renormalised, the pass not legal, so the softmax
    and the loss are over the moves alone and the pass-vs-move split is not
    learned. Rows whose search put every visit on the pass, or with no legal
    move but the pass, are masked out (all-legal, like rows not on turn)."""
    legal = legal.clone()
    legal[:, PASS_INDEX] = False
    target = target.clone()
    target[:, PASS_INDEX] = 0
    mass = target.sum(1, keepdim=True)
    mask = mask & (mass.squeeze(1) > 0) & legal.any(1)
    legal[~mask] = True
    return target / mass.clamp_min(1e-8), legal, mask


def human_non_pass(policies, source):
    """--human-data rows (source 2) with the pass taken out (non_pass_targets): a BPGN record labels the move a
    human played, and a human wait is not in it (it shows up as a later move), so a target of 0 on the legal pass
    would teach "never wait". Every other row is returned exactly as it was (torch.where)."""
    if source is None:
        return policies
    human = source == 2
    out = []
    for target, legal, mask in policies:
        t2, l2, m2 = non_pass_targets(target, legal, mask)
        rows = human.unsqueeze(1)
        out.append((torch.where(rows, t2, target), torch.where(rows, l2, legal), torch.where(human, m2, mask)))
    return out


def pass_anchor_loss(policy_logits, ref_logits, policy_targets):
    """The pass anchor (--pass-anchor-weight, under --train-heads strength): per board where the pass and a move
    are legal, BCE of sigmoid(z) against sigmoid(z_ref), z = pass_logit (P(pass) of the legal softmax) and z_ref
    the reference network's; the non-pass policy loss leaves z free, this holds the pass-vs-move split where the
    reference has it. `policy_targets`: the batch's own (target, legal, mask), the pass legal. Per row: (mean
    over the valid boards, their number)."""
    losses, valids = [], []
    for logits, ref, (_, legal, mask) in zip(policy_logits, ref_logits, policy_targets):
        z, valid = pass_logit(logits, legal, mask)
        z_ref, _ = pass_logit(ref.detach(), legal, mask)
        target = torch.sigmoid(z_ref)
        # minus the target's own entropy, so the term is 0 at the reference (a KL on the binary split)
        floor = F.binary_cross_entropy_with_logits(z_ref, target, reduction="none")
        losses.append(F.binary_cross_entropy_with_logits(z, target, reduction="none") - floor)
        valids.append(valid.float())
    loss, valid = torch.stack(losses, 1), torch.stack(valids, 1)
    count = valid.sum(1)
    return (loss * valid).sum(1) / count.clamp_min(1), count


def pass_logit(logits, legal, mask):
    """(z [B], valid [B]): z = the pass logit minus the logsumexp of the legal
    non-pass logits, so sigmoid(z) is P(pass) of the legal softmax and
    sigmoid(z + w) is P(pass) after the engine adds w to the pass logit.
    valid: on turn, the pass legal and at least one legal move besides it."""
    logits = logits.float()
    moves = legal.clone()
    moves[:, PASS_INDEX] = False
    valid = mask & legal[:, PASS_INDEX] & moves.any(1)
    rest = torch.logsumexp(logits.masked_fill(~moves, float("-inf")), dim=1)
    return torch.where(valid, logits[:, PASS_INDEX] - rest, 0.0), valid


def wait_loss(offsets, policy_logits, policy_targets):
    """The wait head's term. Label per board on turn: the target's pass entry,
    the share of root visits on joint actions whose component on that board is
    the pass (the engine's per-board search policy is that marginal). The
    prediction is sigmoid(z + w), z from the policy head (detached: this term
    trains the wait head only) and w the head's offset. Per row: (mean BCE
    over its valid boards, number of valid boards)."""
    losses, valids = [], []
    for board, (logits, (target, legal, mask)) in enumerate(zip(policy_logits, policy_targets)):
        z, valid = pass_logit(logits, legal, mask)
        label = target[:, PASS_INDEX].float().clamp(0, 1)
        losses.append(F.binary_cross_entropy_with_logits(z.detach() + offsets[:, board].float(), label,
                                                         reduction="none"))
        valids.append(valid.float())
    loss, valid = torch.stack(losses, 1), torch.stack(valids, 1)
    count = valid.sum(1)
    return (loss * valid).sum(1) / count.clamp_min(1), count


def kl_anchor_loss(policy_logits, anchor_logits, policy_targets):
    """KL(pi_theta || pi_anchor) per row, over each board's legal actions (the
    caller passes non_pass_targets under --train-heads strength), boards on
    turn only. Per row: (mean KL over its boards on turn, their number)."""
    losses, valids = [], []
    for logits, anchor, (_, legal, mask) in zip(policy_logits, anchor_logits, policy_targets):
        # Illegal entries are -inf in both: they are set to 0 before the
        # product, so neither the value nor its gradient sees -inf - -inf.
        log_p = torch.where(legal, F.log_softmax(logits.float().masked_fill(~legal, float("-inf")), dim=1), 0.0)
        log_q = torch.where(legal, F.log_softmax(anchor.float().masked_fill(~legal, float("-inf")), dim=1), 0.0)
        losses.append((legal * log_p.exp() * (log_p - log_q)).sum(1))
        valids.append(mask.float())
    loss, valid = torch.stack(losses, 1), torch.stack(valids, 1)
    count = valid.sum(1)
    return (loss * valid).sum(1) / count.clamp_min(1), count


def freeze_for(model, mode):
    """--train-heads: requires_grad off for what the mode does not train
    (strength: the wait and think_gain heads; time: everything else), and
    under time the frozen modules in eval mode, so their BatchNorm statistics
    stay as they are too. "all" changes nothing."""
    if mode == "all":
        return
    for name, parameter in model.named_parameters():
        trains = name.startswith(TIME_HEADS)
        parameter.requires_grad_(trains if mode == "time" else not trains)
    model._train_heads = mode
    resume_training(model)


def resume_training(model):
    """model.train(), keeping --train-heads time's frozen modules in eval."""
    model.train()
    if getattr(model, "_train_heads", "all") == "time":
        for name, child in model.named_children():
            if name + "." not in TIME_HEADS:
                child.eval()


def head_weights(weights, mode, wait_weight):
    """The loss weights under --train-heads (a copy): the wait term at
    wait_weight on search rows (its label is root visits) and 0 on raw rows;
    strength: the wait and think_gain terms 0; time: everything else 0."""
    out = {}
    for source, table in weights.items():
        table = dict(table)
        table["wait"] = wait_weight if source == "search" else 0.0
        for name in list(table):
            if (mode == "time" and name in STRENGTH_TERMS) or (mode == "strength" and name in ("wait",
                                                                                               "think_gain")):
                table[name] = 0.0
        out[source] = table
    return out


def layout(model):
    """The plane layout a model reads (hivemind.distill.data.read_chunk)."""
    return "wide" if getattr(model, "arrivals_head", None) is not None \
        or model.planes_per_board == NUM_WIDE_CHANNELS_PER_BOARD else "narrow"


def q_wdl(value):
    """A WDL target [loss, draw, win] from a root Q in [-1, 1]: win (1 + q) / 2,
    loss (1 - q) / 2, no draw mass. The engine writes outcome WDL at index
    outcome + 1 (-1 loss, 0 draw, +1 win) and root Q from the same team's
    side, so q = +1 is a certain win."""
    q = value.float().clamp(-1, 1)
    return torch.stack(((1 - q) / 2, torch.zeros_like(q), (1 + q) / 2), dim=1)


def q_blend_rows(batch):
    """Rows whose WDL target --search-q-blend changes: search rows (source > 0)
    with an outcome WDL (not a macro-ply-limit game), a policy on at least one
    board (not a playout-cap fast record: its root Q comes from a smaller
    search) and a finite root Q in [-1, 1]."""
    value = batch["value"]
    source = batch.get("source", torch.zeros_like(value))
    has_policy = batch["policy"][0][2] | batch["policy"][1][2]
    # source 1 (not > 0): --human-data rows (source 2) keep their outcome.
    return ((source == 1) & (batch["wdl"].sum(1) > 0) & has_policy
            & torch.isfinite(value) & (value.abs() <= 1))


def wdl_target(batch, q_blend=0.0):
    """The WDL target: the outcome, or with --search-q-blend lambda > 0
    (1 - lambda) * outcome + lambda * q_wdl(root Q) on q_blend_rows. Lambda 0
    returns the outcome tensor itself, untouched."""
    if not q_blend:
        return batch["wdl"]
    outcome = batch["wdl"].float()
    blended = (1 - q_blend) * outcome + q_blend * q_wdl(batch["value"])
    return torch.where(q_blend_rows(batch).unsqueeze(1), blended, outcome)


def _loss_rows(model, batch, q_blend=0.0, heads=None, human=False):
    """Loss numerators and target masks before normalization. `q_blend` mixes
    root Q into the WDL target (wdl_target); 0 is the outcome alone. `heads`
    (Heads) adds --train-heads strength's non-pass policy, the wait term and
    the KL anchor; None is today's loss. `human` (--human-data): those rows' pass out of the policy loss
    (human_non_pass)."""
    opp_reply, final_material, opt_policy = None, None, None
    if heads is not None and (heads.final_material or heads.optimistic_policy):
        outputs, aux = model.forward_with_aux(
            batch["planes"], opp_reply=heads.opp_reply, final_material=heads.final_material,
            optimistic_policy=heads.optimistic_policy)
        opp_reply = aux.get("opp_reply")
        final_material = aux.get("final_material")
        opt_policy = aux.get("optimistic_policy")
    elif heads is not None and heads.opp_reply:
        outputs, opp_reply = model.forward_with_opp_reply(batch["planes"])
    else:
        outputs = model(batch["planes"])
    value, (policy_a, policy_b), _, wdl_logits, plys = outputs[:5]
    per_row = {}
    policies = batch["policy"]
    if human:
        policies = human_non_pass(policies, batch.get("source"))
    if heads is not None and heads.mode == "strength":
        policies = [non_pass_targets(*policy) for policy in policies]
    for board, (name, logits, (target, legal, mask)) in enumerate((("policy_a", policy_a, policies[0]),
                                                                   ("policy_b", policy_b, policies[1]))):
        # The engine softmaxes over legal moves and the pass only; so does the loss.
        log_probs = F.log_softmax(logits.float().masked_fill(~legal, float("-inf")), dim=1)
        valid = mask.float()
        if heads is not None and heads.mass_weight:
            # --non-pass-mass-weight: a row counts by the share of its search visits not on the pass, so a row the
            # search spent almost all on the pass does not teach the moves from a handful of visits at full weight.
            valid = valid * (1 - batch["policy"][board][0][:, PASS_INDEX].float()).clamp(0, 1)
        per_row[name] = (-torch.where(legal, target * log_probs, 0.0).sum(1), valid)
    has_wdl = (batch["wdl"].sum(1) > 0).float()
    per_row["wdl"] = (-(wdl_target(batch, q_blend) * F.log_softmax(wdl_logits.float(), dim=1)).sum(1), has_wdl)
    per_row["value"] = ((value.float().squeeze(1) - batch["value"]) ** 2, torch.ones_like(has_wdl))
    # A resigned game has a result but no length: MOVES_LEFT_UNKNOWN (< 0).
    has_moves_left = has_wdl * (batch["moves_left"] >= 0).float()
    per_row["moves_left"] = ((plys.float().squeeze(1) - batch["moves_left"]) ** 2, has_moves_left)
    if getattr(model, "arrivals_head", None) is not None and "arrivals" in batch:
        per_row["arrivals"] = (arrivals_loss(outputs[5], batch["arrivals"]), batch["has_arrivals"].float())
    if getattr(model, "think_gain_head", None) is not None and "think_gain" in batch:
        # The think_gain head is always the last output.
        per_row["think_gain"] = think_gain_loss(outputs[-1], batch["think_gain"], batch["has_think_gain"])
    if heads is not None and heads.wait and getattr(model, "wait_head", None) is not None:
        per_row["wait"] = wait_loss(extra_outputs(model, outputs)["wait"], (policy_a, policy_b), batch["policy"])
    if heads is not None and heads.anchor is not None:
        planes = batch["planes"]
        if heads.anchor_narrow:
            from hivemind.wide import narrow_inputs
            planes = narrow_inputs(planes)
        with torch.no_grad():
            anchor_a, anchor_b = heads.anchor(planes)[1]
        per_row["kl_anchor"] = kl_anchor_loss((policy_a, policy_b), (anchor_a, anchor_b), policies)
    if heads is not None and heads.pass_ref is not None:
        planes = batch["planes"]
        if heads.pass_ref_narrow:
            from hivemind.wide import narrow_inputs
            planes = narrow_inputs(planes)
        # The reference in eval mode (the network the engine plays), the model as it trains: on the strength1
        # smoke data this holds the eval-mode split on the trained positions (audit 2026-11-29, section 15.6);
        # a train-mode reference, or the model's eval-mode logits, held it less.
        with torch.no_grad():
            ref_a, ref_b = heads.pass_ref(planes)[1]
        per_row["pass_anchor"] = pass_anchor_loss((policy_a, policy_b), (ref_a, ref_b), batch["policy"])
    if opp_reply is not None and "opp_reply" in batch:
        per_row["opp_reply"] = opp_reply_loss(opp_reply, batch["opp_reply"])
    if final_material is not None and "final_material" in batch:
        per_row["final_material"] = final_material_loss(final_material, batch["final_material"],
                                                        batch["has_final_material"])
    if opt_policy is not None:
        per_row["optimistic_policy"] = optimistic_policy_loss(opt_policy, policies, value, batch["value"])
    return per_row, (value, policy_a, policy_b)


def _source_masks(batch, weights):
    source = batch.get("source", torch.zeros_like(batch["value"]))
    if "human" in weights:
        # --human-data: BPGN rows (hivemind.data.bpgn, source 2) are their own group.
        return (("raw", source == 0), ("search", source == 1), ("human", source == 2))
    if "raw" in weights:
        return (("raw", source == 0), ("search", source > 0))
    return ((None, torch.ones_like(source, dtype=torch.bool)),)


def losses(model, batch, weights, q_blend=0.0, heads=None):
    """Normalize each term within its source, then add fixed source weights.

    Flat weights retain a single mean over all applicable rows. Unlabelled
    games contribute to neither WDL nor moves-left. `q_blend` (training only,
    --search-q-blend) blends root Q into the search rows' WDL target; the
    validation metrics (evaluate) keep the outcome target, so runs with
    different lambdas report comparable losses. `heads`: _loss_rows.
    """
    human = {"human": True} if isinstance(weights, dict) and "human" in weights else {}
    per_row, outputs = (_loss_rows(model, batch, q_blend, heads=heads, **human) if heads is not None
                        else _loss_rows(model, batch, q_blend, **human))
    # --surprise-weight (strength plan rank 6): a weighted mean within each source; validation is unweighted.
    row_weight = surprise_weights(batch, heads) if heads is not None and heads.surprise else None
    total, terms = 0.0, {}
    for name, (loss, valid) in per_row.items():
        for source, mask in _source_masks(batch, weights):
            active = valid * mask
            if row_weight is not None:
                active = active * row_weight
            weight = (weights[source] if source is not None else weights).get(name, 0.0)
            total = total + weight * (loss * active).sum() / active.sum().clamp_min(1)
        terms[name] = (loss * valid).sum() / valid.sum().clamp_min(1)
    return total, terms, outputs


@torch.no_grad()
def evaluate(model, dataset, weights, batch_size=2048, heads=None):
    model.eval()
    sums, counts, count = {}, {}, 0
    agree = [0, 0]
    rows = [0, 0]
    value_error = 0.0
    for start in range(0, len(dataset), batch_size):
        index = torch.arange(start, min(start + batch_size, len(dataset)), device=dataset.device)
        batch = dataset.batch(index)
        amp_dtype = amp_autocast_dtype(dataset.device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=dataset.device.type == "cuda"):
            per_row, (value, policy_a, policy_b) = (_loss_rows(model, batch, heads=heads) if heads is not None
                                                    else _loss_rows(model, batch))
        for name, (loss, valid) in per_row.items():
            for source, mask in _source_masks(batch, weights):
                key = (source, name)
                active = valid * mask
                sums[key] = sums.get(key, 0.0) + float((loss * active).sum())
                counts[key] = counts.get(key, 0.0) + float(active.sum())
        count += len(index)
        value_error += float((value.float().squeeze(1) - batch["value"]).abs().sum())
        for board, logits in enumerate((policy_a, policy_b)):
            target, legal, mask = batch["policy"][board]
            # Top-move agreement among the legal moves.
            student_best = logits.float().masked_fill(~legal, float("-inf")).argmax(1)
            teacher_best = target.argmax(1)
            agree[board] += int(((student_best == teacher_best) & mask).sum())
            rows[board] += int(mask.sum())
    resume_training(model)
    metrics = {}
    total = 0.0
    for name in TERMS:
        keys = [key for key in sums if key[1] == name]
        if not keys:
            continue
        metrics[name] = sum(sums[key] for key in keys) / max(1, sum(counts[key] for key in keys))
        for source, term in keys:
            weight = (weights[source] if source is not None else weights).get(term, 0.0)
            total += weight * sums[(source, term)] / max(1, counts[(source, term)])
    metrics["loss"] = total
    metrics["value_mae"] = value_error / count
    metrics["top1_a"] = agree[0] / max(1, rows[0])
    metrics["top1_b"] = agree[1] / max(1, rows[1])
    return metrics


# The arrivals head (wave 2b) and the think_gain head (spec v7) start from
# zero, so they train at the heads' rate.
HEADS = ("policy_head.", "value_head.", "arrivals_head.", "think_gain_head.", "wait_head.", "opp_reply_head.",
         "final_material_head.", "optimistic_policy_head.")


def parameter_groups(model, lr, trunk_lr=None):
    """AdamW parameter groups: one at `lr`, or the trunk at `trunk_lr` and
    the heads at `lr`. The LR schedule scales every group alike.
    Frozen parameters (requires_grad off, --train-heads) are left out, so
    they get neither steps nor weight decay."""
    if trunk_lr is None:
        return [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    heads, trunk = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (heads if name.startswith(HEADS) else trunk).append(parameter)
    groups = [{"params": trunk, "lr": trunk_lr, "name": "trunk"}, {"params": heads, "lr": lr, "name": "heads"}]
    return [group for group in groups if group["params"]]


class NewInputRate:
    """Wave 2b: the stem weights of a wide network's 26 new planes per board
    start at zero, like the arrivals head, but sit inside the trunk's stem
    tensor, so parameter groups cannot give them the heads' rate. After each
    optimizer step this scales their update by lr / trunk_lr. AdamW's step
    (decoupled weight decay included) is proportional to the group's rate,
    so that is exactly a step at the heads' rate."""

    def __init__(self, model, lr, trunk_lr):
        weight = dict(model.named_parameters()).get(STEM_WEIGHT)
        self.active = (trunk_lr is not None and trunk_lr > 0 and lr != trunk_lr and weight is not None
                       and weight.shape[1] == NUM_WIDE_CHANNELS_PER_BOARD and weight.requires_grad)
        self.weight = weight
        self.ratio = lr / trunk_lr if self.active else 1.0
        self.before = None

    def _slice(self):
        return self.weight.data[:, NUM_CLOCKED_CHANNELS_PER_BOARD:NUM_WIDE_CHANNELS_PER_BOARD]

    def save(self):
        if self.active:
            self.before = self._slice().clone()

    def apply(self):
        if self.active:
            new = self._slice()
            new.copy_(self.before + (new - self.before) * self.ratio)


def concat_batches(first, second):
    """One batch from two (the raw and search streams)."""
    merged = {key: torch.cat((first[key], second[key])) for key in first
              if key not in ("policy", "opp_reply", "prior")}
    merged["policy"] = [tuple(torch.cat(pair) for pair in zip(a, b))
                        for a, b in zip(first["policy"], second["policy"])]
    for key in ("opp_reply", "prior"):  # --opp-reply-head, --surprise-stored-prior: per board (target, mask)
        if key in first:
            merged[key] = [tuple(torch.cat(pair) for pair in zip(a, b)) for a, b in zip(first[key], second[key])]
    return merged


def frozen_policy_net(source, model, flag):
    """(network, narrow) for the KL anchor's kind of side network: the checkpoint at `source` without the
    optional heads, frozen and in eval mode; narrow when it reads the narrow planes of a wide model's inputs."""
    net = load_twin_board_checkpoint(source, think_gain=False, wait_head=False, opp_reply_head=False,
                                     final_material_head=False, optimistic_policy_head=False)[0].eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    if net.planes_per_board == model.planes_per_board:
        return net, False
    if net.planes_per_board == NUM_CLOCKED_CHANNELS_PER_BOARD and model.planes_per_board == NUM_WIDE_CHANNELS_PER_BOARD:
        return net, True
    raise SystemExit(f"{flag} reads {net.planes_per_board} planes per board, the network {model.planes_per_board}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="*", default=[],
                        help="Teacher (raw) HDST chunks; omit with --search-fraction 1 to train on "
                             "self-play alone")
    parser.add_argument("--val", nargs="+", default=[],
                        help="Teacher validation chunks; optional for self-play-only training")
    parser.add_argument("--search-data", nargs="+", default=[], help="Search (selfplay) HDST chunks")
    parser.add_argument("--search-val", nargs="+", default=[])
    parser.add_argument("--search-fraction", type=float, default=None,
                        help="Share of each batch from --search-data (default: its share of positions)")
    parser.add_argument("--search-window-chunks", type=int, default=2)
    parser.add_argument("--replay-data", nargs="+", default=[],
                        help="Older self-play HDST chunks (a replay buffer), weighted like --search-data")
    parser.add_argument("--replay-fraction", type=float, default=0.0,
                        help="Share of each batch from --replay-data, taken out of the search share")
    parser.add_argument("--replay-window-chunks", type=int, default=2)
    parser.add_argument("--human-data", nargs="+", default=[],
                        help="Human games as HDST chunks (hivemind bpgn convert), a supervised mix-in "
                             "(strength plan rank 10); needs --human-weight > 0")
    parser.add_argument("--human-weight", type=float, default=0.0,
                        help="Loss weight of the --human-data rows (each term normalised within them, "
                             "times the teacher rows' weight of that term). 0 (default): off")
    parser.add_argument("--human-fraction", type=float, default=0.125,
                        help="--human-data rows per batch, as a share of --batch-size, added to it")
    parser.add_argument("--search-policy-weight", type=float, default=1.0)
    parser.add_argument("--search-value-weight", type=float, default=1.0,
                        help="Weight of root-Q value MSE on search rows")
    parser.add_argument("--search-wdl-weight", type=float, default=1.0,
                        help="Weight of game-result WDL on search rows (only finished games carry one)")
    parser.add_argument("--search-moves-left-weight", type=float, default=None,
                        help="Default: --moves-left-weight")
    parser.add_argument("--search-q-blend", type=float, default=0.0, metavar="LAMBDA",
                        help="Search balance: train the WDL head of search rows that carry a policy "
                             "and a game result on (1 - LAMBDA) * outcome + LAMBDA * root-Q WDL "
                             "(win (1 + q) / 2, loss (1 - q) / 2, draw 0). Validation keeps the "
                             "outcome target. 0 (default) is the outcome alone")
    parser.add_argument("--init", type=Path, default=None,
                        help="Start from this checkpoint (its size and variant replace --size and the "
                             "architecture flags)")
    parser.add_argument("--steps", type=int, default=None, help="Train this many steps (overrides --epochs)")
    parser.add_argument("--export", default="best", choices=["best", "last"],
                        help="Export the best checkpoint by validation loss or the last one")
    parser.add_argument("--train-probe", type=int, default=200_000,
                        help="Training positions evaluated like the validation set, for the gap (0 = off)")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "artifacts" / "distill" / "run")
    parser.add_argument("--size", default="twin-m", choices=sorted(TWIN_BOARD_SIZES))
    parser.add_argument("--mid-attention", action="store_true",
                        help="Add a cross-board attention halfway through the trunk")
    parser.add_argument("--value-diff", action="store_true",
                        help="Feed the value head |A - B| next to A + B")
    parser.add_argument("--blocks", type=int, default=None, help="Override the size's block count")
    parser.add_argument("--channels", type=int, default=None, help="Override the size's trunk width")
    parser.add_argument("--attention-dim", type=int, default=None,
                        help="Override the final attention width (0 = no attention)")
    parser.add_argument("--attention-style", default="full", choices=["full", "lite"])
    parser.add_argument("--block", default="bottleneck", choices=["bottleneck", "dense"])
    parser.add_argument("--se-every", type=int, default=4, help="ECA every this many blocks (0 = none)")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=2048,
                        help="Positions per validation batch; reduce when GPU memory is limited")
    parser.add_argument("--epochs", type=float, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--trunk-lr", type=float, default=None,
                        help="Learning rate of the trunk (stem, blocks, exchanges, attention); the "
                             "policy and value heads keep --lr. A fine-tune keeps the trunk slow "
                             "(default: --lr for everything)")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--window-chunks", type=int, default=4,
                        help="Chunks held on the device at once")
    parser.add_argument("--eval-every", type=int, default=2000, help="Steps between validations")
    parser.add_argument("--moves-left-weight", type=float, default=0.1)
    parser.add_argument("--new-inputs-lr", choices=("heads", "trunk"), default="heads",
                        help="Wave 2b, with --trunk-lr: the rate of the stem weights of the 26 new "
                             "(zero-initialised) planes per board of a wide network: the heads' --lr "
                             "(default, like the arrivals head) or the trunk's")
    parser.add_argument("--arrivals-weight", type=float, default=0.05,
                        help="Weight of the wave 2b arrivals loss (wide networks, rows with a label)")
    parser.add_argument("--wide", action="store_true",
                        help="Wave 2b: widen the --init network to the wide planes and add the arrivals "
                             "head (zero-initialised; a wide checkpoint stays wide without this)")
    parser.add_argument("--think-weight", type=float, default=0.0,
                        help="Spec v7: weight of the think_gain loss (masked BCE on rows labelled by "
                             "hivemind.think labels, think_labels.npz next to the chunks). Above 0, a "
                             "network without the head gets a fresh one (p = 1/3). 0 (default): off")
    group = parser.add_argument_group("time / strength runs (talisman docs/time_strength_runs.md)")
    group.add_argument("--train-heads", choices=TRAIN_HEADS, default="all",
                       help="all (default): everything trains, as before; strength: trunk, policy and value "
                            "train, the policy loss over non-pass actions only (the pass-vs-move split is not "
                            "learned), the wait and think_gain heads frozen; time: only the wait and think_gain "
                            "heads train (the rest frozen, out of the optimizer and weight decay)")
    group.add_argument("--wait-head", action="store_true",
                       help="Add a fresh wait head (offsets 0: no change) to a network without one")
    group.add_argument("--wait-weight", type=float, default=None,
                       help="Weight of the wait term on search rows, for a network with a wait head "
                            "(default 1.0; 0 under --train-heads strength)")
    group.add_argument("--think-timing", action="store_true",
                       help="The think_gain head reads the timing planes too (a spec v7 head gets zero "
                            "weights for them: same logits); with --think-weight > 0 a fresh head has them")
    group.add_argument("--kl-anchor-weight", type=float, default=0.0,
                       help="Add W * KL(pi_theta || pi_anchor) on every batch (strength plan rank 3), over "
                            "legal actions (non-pass ones under --train-heads strength). 0 (default): off")
    group.add_argument("--kl-anchor-model", type=Path, default=None,
                       help="The anchor's training checkpoint (default: twin-s-clock-it13's, "
                            "hivemind.network.DESTINATIONS['clock-it13-checkpoint'])")
    group.add_argument("--pass-anchor-weight", type=float, default=0.0, metavar="W",
                       help="Under --train-heads strength: add W * the binary KL of P(pass) (the pass-vs-move "
                            "split of the legal softmax, per board) to --pass-anchor-model's, so the split the "
                            "non-pass loss leaves free stays where the reference has it. 0 (default): off")
    group.add_argument("--pass-anchor-model", type=Path, default=None,
                       help="The pass anchor's checkpoint (default: --init, the iteration's generator in rl-loop)")
    group.add_argument("--non-pass-mass-weight", action="store_true",
                       help="Under --train-heads strength: weight each row's policy loss by its target's non-pass "
                            "share (1 - target[pass]), so rows the search spent almost all on the pass count little")
    group = parser.add_argument_group("strength plan extras (talisman docs/time_strength_runs.md section 8)")
    group.add_argument("--opp-reply-head", action="store_true",
                       help="Rank 7: add (or keep) the opponent-reply head and train it on the other team's next "
                            "search policy on each board (hivemind.distill.opp_reply labels, built next to the "
                            "search chunks when missing). Training only: the ONNX export drops it")
    group.add_argument("--opp-reply-weight", type=float, default=None,
                       help=f"Weight of the opponent-reply term (default {DEFAULT_OPP_REPLY_WEIGHT}; needs "
                            f"--opp-reply-head)")
    group.add_argument("--final-material-head", action="store_true",
                       help="Rank 7's other half: add (or keep) the end-of-game material/pocket head and train it on "
                            "each board's pieces and pockets at the game's last record (hivemind.distill.final_material "
                            "labels, built next to the search chunks when missing). Training only: the ONNX export "
                            "drops it")
    group.add_argument("--final-material-weight", type=float, default=None,
                       help=f"Weight of the final material term (default {DEFAULT_FINAL_MATERIAL_WEIGHT}; needs "
                            f"--final-material-head)")
    group.add_argument("--optimistic-policy-head", action="store_true",
                       help="v9 KataGo optimistic policy head: train an auxiliary policy head upweighted on "
                            "positive value-surprise rows; blended into pi_a/pi_b at export when --optimistic-blend > 0")
    group.add_argument("--optimistic-policy-weight", type=float, default=None,
                       help=f"Weight of the optimistic policy term (default {DEFAULT_OPTIMISTIC_POLICY_WEIGHT}; needs "
                            f"--optimistic-policy-head)")
    group.add_argument("--optimistic-blend", type=float, default=0.0,
                       help="At ONNX export, blend W * optimistic_policy + (1 - W) * policy into pi_a/pi_b "
                            "(0 = off, drops optimistic_policy_head as training-only)")
    group.add_argument("--surprise-weight", type=float, default=0.0, metavar="S",
                       help="Rank 6: weight search rows that carry a policy by (1 - S) + S * KL(target || prior) / "
                            "batch mean, the prior recomputed by --surprise-prior. 0 (default): off")
    group.add_argument("--surprise-prior", type=Path, default=None,
                       help="Checkpoint whose raw policy is the prior (default: --init, the generator in rl-loop)")
    group.add_argument("--surprise-stored-prior", action="store_true",
                       help="With --surprise-weight: a record that stores its root's network prior (HDST v4/v5, "
                            "selfplay --record-prior) is weighted by KL against that prior; the others against "
                            "--surprise-prior's, recomputed")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true",
                        help="Resume from out/resume.pt when present and matching total_steps")
    parser.add_argument("--no-compile", action="store_true",
                        help="Skip torch.compile of the residual blocks (about 1.5x slower)")
    args = parser.parse_args()
    if args.batch_size < 1 or args.eval_batch_size < 1:
        parser.error("--batch-size and --eval-batch-size must be positive")
    if not 0 <= args.search_q_blend <= 1:
        parser.error("--search-q-blend must be in [0, 1]")
    if args.think_weight < 0:
        parser.error("--think-weight must be >= 0")
    if args.wait_weight is not None and args.wait_weight < 0:
        parser.error("--wait-weight must be >= 0")
    if args.kl_anchor_weight < 0:
        parser.error("--kl-anchor-weight must be >= 0")
    if args.kl_anchor_model is not None and not args.kl_anchor_weight:
        parser.error("--kl-anchor-model needs --kl-anchor-weight > 0")
    if args.kl_anchor_weight and args.train_heads == "time":
        parser.error("--kl-anchor-weight trains the policy: not with --train-heads time")
    if args.pass_anchor_weight < 0:
        parser.error("--pass-anchor-weight must be >= 0")
    if args.pass_anchor_model is not None and not args.pass_anchor_weight:
        parser.error("--pass-anchor-model needs --pass-anchor-weight > 0")
    if (args.pass_anchor_weight or args.non_pass_mass_weight) and args.train_heads != "strength":
        parser.error("--pass-anchor-weight and --non-pass-mass-weight go with --train-heads strength")
    if args.pass_anchor_weight and args.pass_anchor_model is None and args.init is None:
        parser.error("--pass-anchor-weight needs a reference: --init or --pass-anchor-model")
    if args.opp_reply_weight is not None and (not args.opp_reply_head or args.opp_reply_weight < 0):
        parser.error("--opp-reply-weight needs --opp-reply-head and must be >= 0")
    if not 0 <= args.surprise_weight <= 1:
        parser.error("--surprise-weight must be in [0, 1]")
    if args.surprise_prior is not None and not args.surprise_weight:
        parser.error("--surprise-prior needs --surprise-weight > 0")
    if args.surprise_stored_prior and not args.surprise_weight:
        parser.error("--surprise-stored-prior needs --surprise-weight > 0")
    if args.human_data and args.train_heads == "time":
        parser.error("--human-data trains the policy: not with --train-heads time")
    if args.surprise_weight and args.surprise_prior is None and args.init is None:
        parser.error("--surprise-weight needs a prior: --init or --surprise-prior")
    if (args.opp_reply_head or args.surprise_weight) and args.train_heads == "time":
        parser.error("--opp-reply-head and --surprise-weight train the trunk and policy: not with --train-heads time")
    if args.final_material_weight is not None and (not args.final_material_head or args.final_material_weight < 0):
        parser.error("--final-material-weight needs --final-material-head and must be >= 0")
    if args.final_material_head and args.train_heads == "time":
        parser.error("--final-material-head trains the trunk: not with --train-heads time")
    if args.optimistic_policy_weight is not None and (not args.optimistic_policy_head or args.optimistic_policy_weight < 0):
        parser.error("--optimistic-policy-weight needs --optimistic-policy-head and must be >= 0")
    if not 0.0 <= args.optimistic_blend <= 1.0:
        parser.error("--optimistic-blend must be in [0, 1]")
    if args.optimistic_policy_head and args.train_heads == "time":
        parser.error("--optimistic-policy-head trains the trunk: not with --train-heads time")

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    raw_weights = {"policy_a": 1.0, "policy_b": 1.0, "wdl": 1.0, "value": 1.0,
                   "moves_left": args.moves_left_weight, "arrivals": args.arrivals_weight,
                   "think_gain": args.think_weight}
    search_moves_left = (args.moves_left_weight if args.search_moves_left_weight is None
                         else args.search_moves_left_weight)
    search_weights = {"policy_a": args.search_policy_weight, "policy_b": args.search_policy_weight,
                      "wdl": args.search_wdl_weight, "value": args.search_value_weight,
                      "moves_left": search_moves_left, "arrivals": args.arrivals_weight,
                      "think_gain": args.think_weight}
    weights = {"raw": raw_weights, "search": search_weights}
    human_pool = chunk_paths(args.human_data)
    if bool(human_pool) != (args.human_weight > 0):
        raise SystemExit("--human-data and --human-weight > 0 go together")
    human_rows = round(args.batch_size * args.human_fraction) if human_pool else 0
    if human_pool:
        if human_rows < 1:
            raise SystemExit("--human-fraction gives no --human-data rows per batch")
        weights["human"] = {name: args.human_weight * value for name, value in raw_weights.items()}
        weights["human"]["think_gain"] = 0.0      # BPGN rows carry no think_gain label

    pool = chunk_paths(args.data)
    positions = sum(chunk_positions(path) for path in pool)
    rotation = np.random.default_rng(args.seed)
    window = min(args.window_chunks, len(pool))

    search_pool = chunk_paths(args.search_data)
    search_positions = sum(chunk_positions(path) for path in search_pool)
    fraction = args.search_fraction
    if fraction is None:
        fraction = search_positions / (positions + search_positions)
    search_rows = round(args.batch_size * fraction) if search_pool else 0
    raw_rows = args.batch_size - search_rows
    if raw_rows < 0 or (raw_rows == 0) != (not pool) or (not pool and not search_pool):
        raise SystemExit("--data is needed unless --search-fraction is 1 with --search-data, "
                         "and is unused then")
    if raw_rows and not args.val:
        raise SystemExit("--val is required when training on teacher data")
    if not raw_rows and not args.search_val:
        raise SystemExit("--search-val is required for self-play-only training")
    replay_pool = chunk_paths(args.replay_data)
    replay_rows = round(args.batch_size * args.replay_fraction) if replay_pool else 0
    if bool(replay_pool) != (args.replay_fraction > 0):
        raise SystemExit("--replay-data and --replay-fraction go together")
    if replay_pool and not 0 < replay_rows < search_rows:
        raise SystemExit("--replay-fraction must leave part of the search share for --search-data")
    search_rows -= replay_rows

    variant = {"mid_attention": args.mid_attention, "value_diff": args.value_diff,
               "blocks": args.blocks, "channels": args.channels, "attention_dim": args.attention_dim,
               "attention_style": args.attention_style, "block": args.block, "se_every": args.se_every}
    size = args.size
    if args.init:
        # A network from before the clock planes starts reading them with
        # zero weights, computing exactly what it did until training moves them.
        # --think-weight > 0 adds a fresh think_gain head to a network without one.
        model, size, variant = load_twin_board_checkpoint(
            args.init, wide=True if args.wide else None, think_gain=True if args.think_weight > 0 else None,
            **({"think_gain_timing": True} if args.think_timing else {}),
            **({"wait_head": True} if args.wait_head else {}),
            **({"opp_reply_head": True} if args.opp_reply_head else {}),
            **({"final_material_head": True} if args.final_material_head else {}),
            **({"optimistic_policy_head": True} if args.optimistic_policy_head else {}))
        print(f"starting from {args.init} ({size}, {variant})", flush=True)
    else:
        if args.wide:
            variant.update(planes_per_board=NUM_WIDE_CHANNELS_PER_BOARD, arrivals=True)
        if args.think_weight > 0:
            variant.update(think_gain=True)
            if args.think_timing:
                variant.update(think_gain_timing=True)
        if args.wait_head:
            variant.update(wait_head=True)
        if args.opp_reply_head:
            variant.update(opp_reply_head=True)
        if args.final_material_head:
            variant.update(final_material_head=True)
        if args.optimistic_policy_head:
            variant.update(optimistic_policy_head=True)
        model = get_twin_board_model(size, **variant)
    planes_layout = layout(model)
    heads = None
    has_wait = getattr(model, "wait_head", None) is not None
    if args.train_heads == "time" and not has_wait and getattr(model, "think_gain_head", None) is None:
        parser.error("--train-heads time needs a wait or think_gain head (--wait-head, --think-weight > 0)")
    if (args.train_heads != "all" or has_wait or args.kl_anchor_weight or args.opp_reply_head or args.surprise_weight
            or args.final_material_head or args.optimistic_policy_head):
        wait_weight = 1.0 if args.wait_weight is None else args.wait_weight
        weights = head_weights(weights, args.train_heads, wait_weight)
        for table in weights.values():
            table["kl_anchor"] = 0.0 if args.train_heads == "time" else args.kl_anchor_weight
        anchor, anchor_narrow = None, False
        if args.kl_anchor_weight:
            from hivemind.network import DESTINATIONS
            source = args.kl_anchor_model or DESTINATIONS["clock-it13-checkpoint"]
            if not Path(source).is_file():
                raise SystemExit(f"--kl-anchor-weight: no anchor checkpoint at {source}")
            anchor = load_twin_board_checkpoint(
                source, think_gain=False, wait_head=False, opp_reply_head=False,
                final_material_head=False, optimistic_policy_head=False)[0].eval()
            for parameter in anchor.parameters():
                parameter.requires_grad_(False)
            if anchor.planes_per_board != model.planes_per_board:
                if not (anchor.planes_per_board == NUM_CLOCKED_CHANNELS_PER_BOARD
                        and model.planes_per_board == NUM_WIDE_CHANNELS_PER_BOARD):
                    raise SystemExit(f"--kl-anchor-model reads {anchor.planes_per_board} planes per board, "
                                     f"the network {model.planes_per_board}")
                anchor_narrow = True
            print(f"KL anchor {source} at weight {args.kl_anchor_weight}"
                  + (" (on the narrow planes of the wide inputs)" if anchor_narrow else ""), flush=True)
        heads = Heads(args.train_heads, wait=has_wait and args.train_heads != "strength", anchor=anchor,
                      anchor_narrow=anchor_narrow)
        if args.pass_anchor_weight:
            ref_source = args.pass_anchor_model or args.init
            if not Path(ref_source).is_file():
                raise SystemExit(f"--pass-anchor-weight: no checkpoint at {ref_source}")
            heads.pass_ref, heads.pass_ref_narrow = frozen_policy_net(ref_source, model, "--pass-anchor-model")
            for table in weights.values():
                table["pass_anchor"] = args.pass_anchor_weight
            print(f"pass anchor {ref_source} at weight {args.pass_anchor_weight}"
                  + (" (on the narrow planes of the wide inputs)" if heads.pass_ref_narrow else ""), flush=True)
        if args.non_pass_mass_weight:
            heads.mass_weight = True
            print("policy rows weighted by their non-pass share", flush=True)
        if args.opp_reply_head:
            heads.opp_reply = True
            opp_weight = DEFAULT_OPP_REPLY_WEIGHT if args.opp_reply_weight is None else args.opp_reply_weight
            for table in weights.values():
                table["opp_reply"] = opp_weight
            print(f"opponent-reply head at weight {opp_weight} (not exported)", flush=True)
        if args.final_material_head:
            heads.final_material = True
            material_weight = (DEFAULT_FINAL_MATERIAL_WEIGHT if args.final_material_weight is None
                               else args.final_material_weight)
            for table in weights.values():
                table["final_material"] = material_weight
            print(f"final material head at weight {material_weight} (not exported)", flush=True)
        if args.optimistic_policy_head:
            heads.optimistic_policy = True
            opt_weight = (DEFAULT_OPTIMISTIC_POLICY_WEIGHT if args.optimistic_policy_weight is None
                          else args.optimistic_policy_weight)
            for table in weights.values():
                table["optimistic_policy"] = opt_weight
            print(f"optimistic policy head at weight {opt_weight} (export blend {args.optimistic_blend})", flush=True)
        if args.surprise_weight:
            prior_source = args.surprise_prior or args.init
            heads.surprise = args.surprise_weight
            heads.prior, heads.prior_narrow = frozen_policy_net(prior_source, model, "--surprise-prior")
            heads.stored_prior = args.surprise_stored_prior
            print(f"surprise weighting {args.surprise_weight}, prior "
                  + ("the records' stored prior, else " if heads.stored_prior else "") + f"{prior_source}"
                  + (" (on the narrow planes of the wide inputs)" if heads.prior_narrow else ""), flush=True)
        freeze_for(model, args.train_heads)
        print(f"train heads {args.train_heads}: "
              f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.4f}M of "
              f"{sum(p.numel() for p in model.parameters()) / 1e6:.4f}M parameters train"
              + (f", wait weight {wait_weight}" if heads.wait else ""), flush=True)
    head_kwargs = {"heads": heads} if heads is not None else {}

    dataset_type = DistillDataset
    label_dirs = list(dict.fromkeys(path.parent for path in chunk_paths(
        [*args.search_data, *args.replay_data, *args.search_val])))
    if args.opp_reply_head:
        from hivemind.distill import opp_reply
        dataset_type = opp_reply.dataset_class()
        for directory in label_dirs:
            try:
                print(f"opponent-reply labels {json.dumps(opp_reply.write_labels(directory))}", flush=True)
            except opp_reply.LabelError as error:
                raise SystemExit(f"--opp-reply-head: {error}")
    if args.final_material_head:
        from hivemind.distill import final_material
        dataset_type = final_material.dataset_class(dataset_type)
        for directory in label_dirs:
            try:
                print(f"final material labels {json.dumps(final_material.write_labels(directory))}", flush=True)
            except final_material.LabelError as error:
                raise SystemExit(f"--final-material-head: {error}")

    if args.surprise_stored_prior:
        from hivemind.distill import record_prior
        dataset_type = record_prior.dataset_class(dataset_type)

    def read(path):
        chunk = read_chunk(path, layout=planes_layout)
        if args.opp_reply_head:
            chunk = opp_reply.attach(path, chunk)
        if args.final_material_head:
            chunk = final_material.attach(path, chunk)
        return chunk

    def probe_chunk(chunk, count):
        cut = head_chunk(chunk, count)
        if args.opp_reply_head:
            cut = {**cut, **opp_reply.head(chunk, count)}
        if args.final_material_head:
            cut = {**cut, **final_material.head(chunk, count)}
        return cut

    def batches(paths, window, rows, source):
        """Endless batches of `rows` positions; every position once per pass."""
        while True:
            order = rotation.permutation(len(paths))
            for start in range(0, len(order), window):
                data = None  # free the previous window before loading the next
                data = dataset_type([read(paths[i]) for i in order[start:start + window]], device,
                                    source=source)
                shuffled = torch.randperm(len(data), device=device)
                for first in range(0, len(data) - rows + 1, rows):
                    yield data.batch(shuffled[first:first + rows])

    raw_stream = batches(pool, window, raw_rows, source=0) if raw_rows else None
    search_stream = (batches(search_pool, min(args.search_window_chunks, len(search_pool)), search_rows,
                             source=1)
                     if search_rows else None)
    replay_stream = (batches(replay_pool, min(args.replay_window_chunks, len(replay_pool)), replay_rows,
                             source=1)
                     if replay_rows else None)

    human_stream = (batches(human_pool, min(args.search_window_chunks, len(human_pool)), human_rows, source=2)
                    if human_rows else None)

    def next_batch():
        parts = [next(stream) for stream in (raw_stream, search_stream, replay_stream, human_stream)
                 if stream is not None]
        batch = parts[0]
        for part in parts[1:]:
            batch = concat_batches(batch, part)
        return batch

    val = (dataset_type([read(p) for p in chunk_paths(args.val)], device)
           if args.val else None)
    # A fixed slice of the training data, scored like the validation set: the
    # gap between the two says whether more data would help.
    train_probe = (dataset_type([probe_chunk(read((pool or search_pool)[0]), args.train_probe)], device,
                                source=0 if pool else 1)
                   if args.train_probe else None)
    search_val = (dataset_type([read(p) for p in chunk_paths(args.search_val)], device, source=1)
                  if args.search_val else None)
    print(f"train {len(pool)} chunks ({positions} positions, window {window}), "
          f"val {len(val) if val is not None else 0}", flush=True)
    if search_pool:
        print(f"search {len(search_pool)} chunks ({search_positions} positions), "
              f"{search_rows}/{args.batch_size} of each batch, val {len(search_val) if search_val else 0}",
              flush=True)
    if args.search_q_blend:
        print(f"search q blend {args.search_q_blend}: WDL target of policy-carrying search rows = "
              f"(1 - lambda) outcome + lambda root-Q WDL", flush=True)
    if human_pool:
        print(f"human {len(human_pool)} chunks ({sum(chunk_positions(path) for path in human_pool)} positions), "
              f"{human_rows} rows added to each batch, weight {args.human_weight}", flush=True)
    if replay_pool:
        print(f"replay {len(replay_pool)} chunks "
              f"({sum(chunk_positions(path) for path in replay_pool)} positions), "
              f"{replay_rows}/{args.batch_size} of each batch", flush=True)

    # An epoch is one pass over the raw data, or over the search data without it.
    steps_per_epoch = max(1, positions // raw_rows if raw_rows else search_positions // search_rows)
    total_steps = args.steps if args.steps else int(args.epochs * steps_per_epoch)
    init_sha = (hashlib.sha256(Path(args.init).read_bytes()).hexdigest()
                if args.init and Path(args.init).is_file() else None)
    resume_path = args.out / "resume.pt"
    resume_meta_path = args.out / "resume.json"
    resume_ckpt = None
    if args.resume and resume_path.is_file():
        try:
            cand = torch.load(resume_path, map_location="cpu", weights_only=False)
            if (cand.get("total_steps") == total_steps
                    and cand.get("init_sha256") == init_sha
                    and 0 < int(cand.get("step", 0)) < total_steps):
                model.load_state_dict(cand["model"])
                resume_ckpt = cand
        except Exception as exc:
            print(f"warning: ignoring unreadable {resume_path}: {exc}", flush=True)

    model = model.to(device)
    if heads is not None and heads.anchor is not None:
        heads.anchor = heads.anchor.to(device)
    if heads is not None and heads.prior is not None:
        heads.prior = heads.prior.to(device)
    if heads is not None and heads.pass_ref is not None:
        heads.pass_ref = heads.pass_ref.to(device)
    amp_dtype = amp_autocast_dtype(device)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    if device.type == "cuda":
        print(f"precision: cuda autocast {amp_dtype}" + (" + GradScaler" if use_scaler else ""), flush=True)
    if device.type == "cuda" and not args.no_compile:
        # In place, so state_dict keys are unchanged. The whole model does not
        # compile (its heads return views of shared tensors).
        torch.backends.cudnn.benchmark = True
        for block in model.blocks:
            block.compile()
        if heads is not None:
            for side_net in (heads.anchor, heads.prior, heads.pass_ref):
                if side_net is not None and hasattr(side_net, "blocks"):
                    for block in side_net.blocks:
                        block.compile()
    print(f"{size}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)
    optimizer = torch.optim.AdamW(parameter_groups(model, args.lr, args.trunk_lr), lr=args.lr,
                                  weight_decay=args.weight_decay)
    new_inputs = NewInputRate(model, args.lr, args.trunk_lr if args.new_inputs_lr == "heads" else None)
    if args.trunk_lr is not None:
        print(f"learning rates: trunk {args.trunk_lr}, heads {args.lr}"
              + (", wide new-plane stem weights at the heads' rate" if new_inputs.active else ""), flush=True)
    warmup = min(1000, total_steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / max(1, warmup))
        * (0.5 * (1 + math.cos(math.pi * min(step, total_steps) / total_steps)) * 0.99 + 0.01))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 1
    best, history, elapsed_before = math.inf, [], 0.0
    if resume_ckpt is not None:
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        schedule.load_state_dict(resume_ckpt["schedule"])
        if use_scaler and resume_ckpt.get("scaler") is not None:
            scaler.load_state_dict(resume_ckpt["scaler"])
        best = float(resume_ckpt.get("best", math.inf))
        history = list(resume_ckpt.get("history", []))
        elapsed_before = float(resume_ckpt.get("elapsed", 0.0))
        start_step = int(resume_ckpt["step"]) + 1
        rotation = np.random.default_rng(args.seed + start_step)
        print(f"resumed from {resume_path} at step {start_step}/{total_steps} (best {best:.5f})", flush=True)
        resume_ckpt = None

    ckpt_every = max(1, min(args.eval_every, 1500))
    started = time.time() - elapsed_before

    def save_resume(curr_step):
        if curr_step >= total_steps:
            return
        tmp_pt = args.out / "resume.pt.tmp"
        tmp_meta = args.out / "resume.json.tmp"
        elapsed_now = round(time.time() - started, 2)
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "schedule": schedule.state_dict(),
            "scaler": scaler.state_dict() if use_scaler else None,
            "step": curr_step,
            "total_steps": total_steps,
            "init_sha256": init_sha,
            "best": best,
            "history": history,
            "elapsed": elapsed_now,
        }, tmp_pt)
        tmp_pt.replace(resume_path)
        tmp_meta.write_text(json.dumps({
            "init_sha256": init_sha,
            "total_steps": total_steps,
            "step": curr_step,
            "elapsed": elapsed_now,
        }) + "\n")
        tmp_meta.replace(resume_meta_path)

    for step in range(start_step, total_steps + 1):
        batch = next_batch()
        with torch.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            # Lambda 0 makes the same call as before the flag existed.
            total, _, _ = (losses(model, batch, weights, q_blend=args.search_q_blend, **head_kwargs)
                           if args.search_q_blend else losses(model, batch, weights, **head_kwargs))
        optimizer.zero_grad(set_to_none=True)
        if use_scaler:
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            new_inputs.save()
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            new_inputs.apply()
            if scaler.get_scale() >= old_scale or getattr(optimizer, "_step_count", 0) > 0:
                schedule.step()
        else:
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            new_inputs.save()
            optimizer.step()
            new_inputs.apply()
            schedule.step()

        is_eval = (step % args.eval_every == 0 or step == total_steps)
        if is_eval:
            metrics = (evaluate(model, val, weights, batch_size=args.eval_batch_size, **head_kwargs)
                       if val is not None else {})
            if train_probe is not None:
                probe = evaluate(model, train_probe, weights, batch_size=args.eval_batch_size, **head_kwargs)
                metrics.update(train_loss=probe["loss"], train_top1_a=probe["top1_a"],
                               train_value_mae=probe["value_mae"])
            if search_val is not None:
                search_metrics = evaluate(model, search_val, weights, batch_size=args.eval_batch_size,
                                          **head_kwargs)
                metrics.update({f"search_{k}": v for k, v in search_metrics.items()})
                # Self-play-only runs select exclusively on their own targets.
                # Mixed runs retain the fixed sum of source validation losses.
                metrics["selection_loss"] = (search_metrics["loss"] if not raw_rows else
                                             metrics["loss"] +
                                             (search_metrics["loss"] if search_rows else 0.0))
            metrics.update(epoch=round(step / steps_per_epoch, 2), lr=schedule.get_last_lr()[-1],
                           seconds=round(time.time() - started))
            history.append(metrics)
            print(json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in metrics.items()}),
                  flush=True)
            selection = metrics["selection_loss"] if "selection_loss" in metrics else metrics["loss"]
            if selection < best:
                best = selection
                torch.save({"model": model.state_dict(), "size": size, "variant": variant,
                            "step": step, "selection_loss": selection},
                           args.out / "best.pt")
            save_resume(step)
        elif step % ckpt_every == 0:
            save_resume(step)

    torch.save({"model": model.state_dict(), "size": size, "variant": variant}, args.out / "last.pt")
    (args.out / "history.json").write_text(json.dumps(history, indent=1))
    export(args.out, size, checkpoint_name=f"{args.export}.pt", optimistic_blend=args.optimistic_blend)
    resume_path.unlink(missing_ok=True)
    resume_meta_path.unlink(missing_ok=True)


OUTPUT_NAMES = ("value", "pi_a", "pi_b", "auxiliary_out", "wdl_out", "moves_left")
# Wave 2b: wide networks add this output last; the engine matches outputs by
# name and does not read it.
ARRIVALS_OUTPUT = "arrivals"
# Spec v7: a network with the think_gain head adds this output last (after
# arrivals): [batch, 2] logits, boards A and B.
THINK_GAIN_OUTPUT = "think_gain"
# talisman docs/time_strength_runs.md: a network with the wait head adds this
# output after arrivals and before think_gain: [batch, 2], boards A and B, the
# offset the engine adds to that board's pass logit (pi_a / pi_b index 0).
WAIT_OUTPUT = "wait"


class _OptimisticExportWrapper(torch.nn.Module):
    """Wraps a TwinBoardNet to blend optimistic_policy_head into pi_a/pi_b at ONNX export."""

    def __init__(self, model, blend):
        super().__init__()
        self.model = model
        self.blend = float(blend)

    def forward(self, x):
        outputs, aux = self.model.forward_with_aux(x, optimistic_policy=True)
        value, (pi_a, pi_b), auxiliary, wdl, plys = outputs[:5]
        opt_a, opt_b = aux["optimistic_policy"]
        w = self.blend
        blended = ((1.0 - w) * pi_a + w * opt_a, (1.0 - w) * pi_b + w * opt_b)
        return (value, blended, auxiliary, wdl, plys) + outputs[5:]


def export(out, size, checkpoint_name="best.pt", path=None, fp32_path=None, optimistic_blend=0.0):
    """ONNX export with the teacher's inputs and outputs (value, pi_a, pi_b,
    wdl_out, moves_left, arrivals for a wide network, wait and think_gain for
    a network with those heads); FP16 weights with
    FP32 inputs and outputs, plus an all-FP32 copy at `fp32_path` if given."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    from onnxsim import simplify

    from hivemind.inference.onnx_graph import topologically_sort_graph

    # The opponent-reply and final-material heads are training only: never in the play network.
    keep_opt = True if optimistic_blend > 0.0 else False
    model, size, _ = load_twin_board_checkpoint(
        out / checkpoint_name, opp_reply_head=False, final_material_head=False,
        optimistic_policy_head=None if keep_opt else False)
    model.eval()
    export_module = (_OptimisticExportWrapper(model, optimistic_blend).eval()
                     if keep_opt and getattr(model, "optimistic_policy_head", None) is not None else model)
    names = (OUTPUT_NAMES + ((ARRIVALS_OUTPUT,) if model.arrivals_head is not None else ())
             + ((WAIT_OUTPUT,) if getattr(model, "wait_head", None) is not None else ())
             + ((THINK_GAIN_OUTPUT,) if getattr(model, "think_gain_head", None) is not None else ()))
    path = Path(path) if path else out / f"distill-{size}-v3.0.onnx"
    torch.onnx.export(export_module, (torch.ones(1, 2 * model.planes_per_board, 8, 8),), str(path),
                      input_names=["data"], output_names=list(names),
                      dynamic_axes={name: {0: "batch"} for name in ("data", *names)},
                      dynamo=False, export_params=True, opset_version=18,
                      do_constant_folding=True, keep_initializers_as_inputs=False)
    simplified, check = simplify(onnx.load(str(path)))
    if not check:
        raise RuntimeError("Simplified ONNX model could not be validated")
    if fp32_path is not None:
        fp32 = onnx.load_from_string(simplified.SerializeToString())
        kept = [output for output in fp32.graph.output if output.name != "auxiliary_out"]
        del fp32.graph.output[:]
        fp32.graph.output.extend(kept)
        onnx.checker.check_model(fp32)
        onnx.save(fp32, str(fp32_path))
    fp16 = convert_float_to_float16(simplified, keep_io_types=True)
    topologically_sort_graph(fp16)
    onnx.checker.check_model(fp16)
    # The engine reads value, both policies, WDL and moves-left; drop the unused auxiliary head.
    outputs = [output for output in fp16.graph.output if output.name != "auxiliary_out"]
    del fp16.graph.output[:]
    fp16.graph.output.extend(outputs)
    onnx.save(fp16, str(path))
    print(f"exported {out}")

if __name__ == "__main__":
    main()
