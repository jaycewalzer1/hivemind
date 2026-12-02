"""End-of-game material and pocket labels (strength plan rank 7's second half, talisman
docs/time_strength_runs.md section 10).

The final material head (hivemind.architectures.twin_board, variant final_material_head) predicts, for every
record, what each board holds at the end of the game: per board, in the record team's frame (block A: our seat
and its opponent; block B: our partner's seat and its opponent, as the planes), 20 values

    ours on the board P, N, B, R, Q | theirs on the board P..Q | our pocket P..Q | their pocket P..Q

in counts / SCALE. The label is read from the game's last record in the chunk dir (the last searched position of
the game; the move played from it is not in any record). A record of the other team has the same blocks with
ours and theirs swapped, so its label is that record's counts with the halves swapped. On the board the counts
are the piece planes' bitboards (channels 0..4 ours, 6..10 theirs; a promoted piece counts as what it became),
in the pockets the pocket planes (12..16 ours, 17..21 theirs, count / 16).

Records of a game that did not finish (no WDL target: cut at the macro-ply limit, or the segment stopped) get no
label. Teams and games come from the segment's records dir, as for the opponent-reply labels
(hivemind.distill.opp_reply.record_teams): seat_clocks.tsv or states.jsonl. League games write only our team's
records; their last one is ours, which is fine.

  python -m hivemind.distill.final_material labels DIR [DIR ...] [--force]
      Writes DIR/final_material_labels.npz for each chunk dir and prints one JSON line per dir.

The file: `label` [N, 40] float16 (board A's 20, then board B's), `mask` [N] bool, `source` [N] int64 (the
game's last record's index in the dir, -1 = no label). distill-train --final-material-head reads it; without the
flag nothing reads it.
"""
import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from hivemind.distill.opp_reply import BLOCK, LabelError, record_teams

LABELS_NAME = "final_material_labels.npz"
PER_BOARD = 20
SCALE = 8.0
OUR_PIECES, THEIR_PIECES = (0, 1, 2, 3, 4), (6, 7, 8, 9, 10)          # P, N, B, R, Q (5 and 11 are the kings)
OUR_POCKET, THEIR_POCKET = (12, 13, 14, 15, 16), (17, 18, 19, 20, 21)
POCKET_DIVISOR = 16                                                      # hivemind.constants.MAX_NUM_DROPS


def popcount(bits):
    """Set bits of each int64 bitboard."""
    as_bytes = np.ascontiguousarray(bits.astype(np.int64)).view(np.uint8)
    return np.unpackbits(as_bytes.reshape(*bits.shape, 8), axis=-1).sum(-1)


def board_counts(plane_bits, plane_values):
    """[N, 40] counts (not scaled) in each record's own frame, board A's 20 then board B's (module docstring)."""
    out = []
    for board in range(2):
        base = board * BLOCK
        ours = popcount(plane_bits[:, [base + c for c in OUR_PIECES]])
        theirs = popcount(plane_bits[:, [base + c for c in THEIR_PIECES]])
        pocket = lambda channels: np.rint(plane_values[:, [base + c for c in channels]].astype(np.float32)  # noqa
                                          * POCKET_DIVISOR)
        out += [ours, theirs, pocket(OUR_POCKET), pocket(THEIR_POCKET)]
    return np.concatenate(out, axis=1).astype(np.float32)


def swap_sides(counts):
    """The same counts from the other team's view: ours and theirs swapped on each board."""
    out = counts.copy()
    for board in range(2):
        base = board * PER_BOARD
        for a, b in ((0, 5), (10, 15)):
            out[:, base + a:base + a + 5] = counts[:, base + b:base + b + 5]
            out[:, base + b:base + b + 5] = counts[:, base + a:base + a + 5]
    return out


def last_records(games):
    """[N]: the index of the last record of each record's game (records of a game are contiguous)."""
    n = len(games)
    last = np.empty(n, np.int64)
    end = n - 1
    for r in range(n - 1, -1, -1):
        if r < n - 1 and games[r + 1] != games[r]:
            end = r
        last[r] = end
    return last


def build_labels(data_dir, records_dir=None):
    """The label arrays of one chunk dir (module docstring)."""
    from hivemind.cli.reanalyse import records_dir_of
    from hivemind.distill.data import chunk_paths, read_chunk
    data_dir = Path(data_dir)
    chunks = [read_chunk(path) for path in chunk_paths([data_dir])]
    if not chunks:
        raise LabelError(f"{data_dir}: no chunks")
    bits = np.concatenate([c["plane_bits"] for c in chunks])
    values = np.concatenate([c["plane_values"] for c in chunks])
    finished = np.concatenate([c["wdl"] for c in chunks]).sum(1) > 0
    games, teams = record_teams(records_dir or records_dir_of(data_dir), len(bits))
    source = last_records(games)
    counts = board_counts(bits, values)
    final = counts[source]
    other = teams[source] != teams
    label = np.where(other[:, None], swap_sides(final), final) / SCALE
    mask = finished & finished[source]
    source = np.where(mask, source, -1)
    return {"label": np.where(mask[:, None], label, 0).astype(np.float16), "mask": mask, "source": source}


def write_labels(data_dir, records_dir=None, force=False):
    """Writes DIR/final_material_labels.npz (atomically) unless it exists; returns a summary dict."""
    data_dir = Path(data_dir)
    target = data_dir / LABELS_NAME
    if target.is_file() and not force:
        with np.load(target) as saved:
            mask = saved["mask"]
        return {"dir": str(data_dir), "records": len(mask), "labelled": int(mask.sum()), "kept": True}
    labels = build_labels(data_dir, records_dir)
    temporary = target.with_name(target.name + ".tmp.npz")
    np.savez(temporary, **labels)
    temporary.replace(target)
    return {"dir": str(data_dir), "records": len(labels["mask"]), "labelled": int(labels["mask"].sum())}


@lru_cache(maxsize=64)
def _labels(directory, stamp):
    """(label [N, 40], mask [N], first record of each chunk name)."""
    from hivemind.distill.data import chunk_paths, chunk_positions
    with np.load(Path(directory) / LABELS_NAME) as data:
        label = np.asarray(data["label"], np.float16).reshape(-1, 2 * PER_BOARD)
        mask = np.asarray(data["mask"], bool)
    firsts, offset = {}, 0
    for chunk in chunk_paths([directory]):
        firsts[chunk.name] = offset
        offset += chunk_positions(chunk)
    if offset != len(label) or len(mask) != len(label):
        raise LabelError(f"{directory}/{LABELS_NAME}: {len(label)} records, the chunks hold {offset}")
    return label, mask, firsts


def attach(path, chunk):
    """Adds final_material [N, 40] float16 and has_final_material [N] bool to a chunk read from `path`; a chunk
    whose dir has no labels gets mask False."""
    path = Path(path)
    n = len(chunk["value"])
    labels = path.parent / LABELS_NAME
    found = None
    if labels.is_file():
        stat = labels.stat()
        found = _labels(str(path.parent), (stat.st_mtime_ns, stat.st_size))
    if found is None or path.name not in found[2]:
        chunk["final_material"] = np.zeros((n, 2 * PER_BOARD), np.float16)
        chunk["has_final_material"] = np.zeros(n, bool)
        return chunk
    label, mask, firsts = found
    first = firsts[path.name]
    chunk["final_material"] = label[first:first + n]
    chunk["has_final_material"] = mask[first:first + n]
    return chunk


def head(chunk, count):
    """The final material fields of a chunk's first `count` rows (data.head_chunk's slice)."""
    return {"final_material": chunk["final_material"][:count],
            "has_final_material": chunk["has_final_material"][:count]}


def dataset_class(base=None):
    """`base` (default DistillDataset) with the final material targets in each batch: `final_material` [B, 40]
    and `has_final_material` [B]."""
    import torch

    from hivemind.distill.data import DistillDataset

    class FinalMaterialDataset(base or DistillDataset):
        def __init__(self, chunks, device, source=0):
            super().__init__(chunks, device, source=source)
            cat = lambda key: np.concatenate([c[key] for c in chunks])  # noqa: E731
            self.final_material = torch.from_numpy(cat("final_material").astype(np.float32)).to(device)
            self.has_final_material = torch.from_numpy(cat("has_final_material").astype(bool)).to(device)

        def batch(self, index):
            out = super().batch(index)
            out["final_material"] = self.final_material[index]
            out["has_final_material"] = self.has_final_material[index]
            return out

    return FinalMaterialDataset


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m hivemind.distill.final_material", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    labels = sub.add_parser("labels", help="Write final_material_labels.npz into chunk dirs")
    labels.add_argument("dirs", nargs="+", type=Path)
    labels.add_argument("--records", type=Path, default=None,
                        help="The engine records dir (only with one DIR; default: reanalyse.records_dir_of)")
    labels.add_argument("--force", action="store_true", help="Rewrite existing label files")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.records is not None and len(args.dirs) != 1:
        parser.error("--records goes with one DIR")
    for directory in args.dirs:
        print(json.dumps(write_labels(directory, args.records, force=args.force)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
