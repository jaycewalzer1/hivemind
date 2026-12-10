"""Opponent-reply labels (strength plan rank 7, talisman docs/time_strength_runs.md section 8).

The opponent-reply head (hivemind.architectures.twin_board, variant opp_reply_head) predicts, for a record of
team T and a board X that T is on turn on, the search policy of the other team's next decision on X: the first
later record of the same game whose team is not T and whose own seat on X is on turn. That record's board-X
policy is the label, in its own (the opponent's) frame, which is the same flip of ours whatever T's colour. If
that record carries no policy (a playout-cap fast record) the board has no label; it is never replaced by a
later record. League games write only our team's records, so they get no labels.

A record's team and game come from the segment's engine records dir (hivemind.cli.reanalyse.records_dir_of):
seat_clocks.tsv (game, record, team per record, every seat-clock game) or else states.jsonl (selfplay
--record-state-output). Either must list exactly the chunk dir's records in chunk order. Whether a team's seat
on a board is on turn is the colour plane of that board's block (channel 25 of 39: 1 = our seat is on turn),
which a fast record keeps.

  python -m hivemind.distill.opp_reply labels DIR [DIR ...] [--force]
      Writes DIR/opp_reply_labels.npz for each chunk dir and prints one JSON line per dir.

The file: `count` [N, 2] uint16 (label entries per record and board, 0 = no label), `index` [E] uint16 and
`probability` [E] float16 (the entries, rows in record order, board A before B), `source` [N, 2] int64 (the
labelling record's index in the dir, -1 = none). distill-train --opp-reply-head reads it through
OppReplyDataset; without the flag nothing reads it.
"""
import argparse
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

LABELS_NAME = "opp_reply_labels.npz"
COLOUR_CHANNEL = 25            # per board block: 1 when the record team's seat on that board is on turn
BLOCK = 39                     # narrow planes per board
KEYS = ("opp_reply_count", "opp_reply_index", "opp_reply_probability")


class LabelError(RuntimeError):
    pass


def record_teams(records_dir, total):
    """(game [N], team [N]) of a segment's records, from seat_clocks.tsv or states.jsonl."""
    records_dir = Path(records_dir)
    rows = []
    seat = records_dir / "seat_clocks.tsv"
    states = records_dir / "states.jsonl"
    if seat.is_file():
        from hivemind.distill.timing import dedup_seat_rows
        with seat.open(newline="") as stream:
            for row in dedup_seat_rows(csv.DictReader(stream, delimiter="\t")):
                rows.append((int(row["game"]), int(row["record"]), int(row["team"])))
        where = seat
    elif states.is_file():
        with states.open() as stream:
            for line in stream:
                if line.strip():
                    state = json.loads(line)
                    if state.get("type") == "record":
                        rows.append((int(state["game"]), int(state["record"]), int(state["team"])))
        where = states
    else:
        raise LabelError(f"{records_dir}: no seat_clocks.tsv or states.jsonl (the records' teams are unknown)")
    if len(rows) != total:
        raise LabelError(f"{where}: {len(rows)} records, the chunks hold {total}")
    expected, last_game = 0, None
    for game, record, _ in rows:
        if game != last_game:
            expected, last_game = 0, game
        if record != expected:
            raise LabelError(f"{where}: game {game} record {record}, expected {expected}")
        expected += 1
    games = np.array([r[0] for r in rows], np.int64)
    teams = np.array([r[2] for r in rows], np.int64)
    return games, teams


def label_sources(games, teams, on_turn, has_policy):
    """source [N, 2]: for each record and board it is on turn on with a policy, the index of the next record of
    the same game from the other team on turn on that board, if that record has a policy there; else -1."""
    n = len(games)
    source = np.full((n, 2), -1, np.int64)
    following = {}            # (team, board) -> the next later record of the game on turn on that board
    for r in range(n - 1, -1, -1):
        if r == n - 1 or games[r + 1] != games[r]:
            following = {}
        for board in range(2):
            if on_turn[r, board] and has_policy[r, board]:
                nxt = following.get((1 - teams[r], board))
                if nxt is not None and has_policy[nxt, board]:
                    source[r, board] = nxt
        for board in range(2):
            if on_turn[r, board]:
                following[(teams[r], board)] = r
    return source


def build_labels(data_dir, records_dir=None):
    """The label arrays of one chunk dir (module docstring)."""
    from hivemind.cli.reanalyse import records_dir_of
    from hivemind.distill.data import chunk_paths, read_chunk
    data_dir = Path(data_dir)
    chunks = [read_chunk(path) for path in chunk_paths([data_dir])]
    if not chunks:
        raise LabelError(f"{data_dir}: no chunks")
    values = np.concatenate([c["plane_values"] for c in chunks]).astype(np.float32)
    on_turn = np.stack((values[:, COLOUR_CHANNEL], values[:, BLOCK + COLOUR_CHANNEL]), 1) > 0.5
    counts = np.concatenate([c["policy_count"] for c in chunks]).astype(np.int64)
    index = np.concatenate([c["policy_index"] for c in chunks])
    probability = np.concatenate([c["policy_probability"] for c in chunks])
    games, teams = record_teams(records_dir or records_dir_of(data_dir), len(counts))
    source = label_sources(games, teams, on_turn, counts > 0)
    starts = (np.cumsum(counts.ravel()) - counts.ravel()).reshape(-1, 2)
    label_count = np.where(source >= 0, counts[np.maximum(source, 0), [0, 1]], 0)
    pieces_i, pieces_p = [], []
    for r, board in zip(*np.nonzero(source >= 0)):
        s = source[r, board]
        lo = starts[s, board]
        pieces_i.append(index[lo:lo + counts[s, board]])
        pieces_p.append(probability[lo:lo + counts[s, board]])
    return {"count": label_count.astype(np.uint16), "source": source,
            "index": np.concatenate(pieces_i) if pieces_i else np.zeros(0, np.uint16),
            "probability": np.concatenate(pieces_p) if pieces_p else np.zeros(0, np.float16)}


def write_labels(data_dir, records_dir=None, force=False):
    """Writes DIR/opp_reply_labels.npz (atomically) unless it exists; returns a summary dict."""
    data_dir = Path(data_dir)
    target = data_dir / LABELS_NAME
    if target.is_file() and not force:
        with np.load(target) as saved:
            count = saved["count"]
        return {"dir": str(data_dir), "records": len(count), "labelled": [int((count[:, b] > 0).sum())
                                                                           for b in range(2)], "kept": True}
    labels = build_labels(data_dir, records_dir)
    temporary = target.with_name(target.name + ".tmp.npz")
    np.savez(temporary, **labels)
    temporary.replace(target)
    count = labels["count"]
    return {"dir": str(data_dir), "records": len(count), "labelled": [int((count[:, b] > 0).sum()) for b in range(2)]}


@lru_cache(maxsize=64)
def _labels(directory, stamp):
    """(count [N, 2], entry offsets [N, 2], index, probability, first record of each chunk name)."""
    from hivemind.distill.data import chunk_paths, chunk_positions
    with np.load(Path(directory) / LABELS_NAME) as data:
        count = np.asarray(data["count"], np.int64).reshape(-1, 2)
        index = np.asarray(data["index"], np.uint16)
        probability = np.asarray(data["probability"], np.float16)
    if int(count.sum()) != len(index) or len(index) != len(probability):
        raise LabelError(f"{directory}/{LABELS_NAME}: count, index and probability disagree")
    firsts, offset = {}, 0
    for chunk in chunk_paths([directory]):
        firsts[chunk.name] = offset
        offset += chunk_positions(chunk)
    if offset != len(count):
        raise LabelError(f"{directory}/{LABELS_NAME}: {len(count)} records, the chunks hold {offset}")
    starts = (np.cumsum(count.ravel()) - count.ravel()).reshape(-1, 2)
    return count, starts, index, probability, firsts


def attach(path, chunk):
    """Adds opp_reply_count [N, 2], opp_reply_index and opp_reply_probability (the chunk's rows' entries, in
    row order, board A before B) to a chunk read from `path`; a chunk whose dir has no labels gets count 0."""
    path = Path(path)
    n = len(chunk["value"])
    labels = path.parent / LABELS_NAME
    found = None
    if labels.is_file():
        stat = labels.stat()
        found = _labels(str(path.parent), (stat.st_mtime_ns, stat.st_size))
    if found is None or path.name not in found[4]:
        chunk["opp_reply_count"] = np.zeros((n, 2), np.uint16)
        chunk["opp_reply_index"] = np.zeros(0, np.uint16)
        chunk["opp_reply_probability"] = np.zeros(0, np.float16)
        return chunk
    count, starts, index, probability, firsts = found
    first = firsts[path.name]
    rows = count[first:first + n]
    lo = int(starts[first, 0]) if n else 0
    hi = lo + int(rows.sum())
    chunk["opp_reply_count"] = rows.astype(np.uint16)
    chunk["opp_reply_index"] = index[lo:hi]
    chunk["opp_reply_probability"] = probability[lo:hi]
    return chunk


def head(chunk, count):
    """The opponent-reply fields of a chunk's first `count` rows (data.head_chunk's slice)."""
    count = min(count, len(chunk["opp_reply_count"]))
    entries = int(chunk["opp_reply_count"][:count].astype(np.int64).sum())
    return {"opp_reply_count": chunk["opp_reply_count"][:count],
            "opp_reply_index": chunk["opp_reply_index"][:entries],
            "opp_reply_probability": chunk["opp_reply_probability"][:entries]}


def dataset_class(base=None):
    """`base` (default DistillDataset) with the opponent-reply targets in each batch (`opp_reply`: [(target, mask)]
    per board)."""
    import torch

    from hivemind.distill.data import POLICY_SIZE, DistillDataset

    class OppReplyDataset(base or DistillDataset):
        def __init__(self, chunks, device, source=0):
            super().__init__(chunks, device, source=source)
            cat = lambda key: np.concatenate([c[key] for c in chunks])  # noqa: E731
            counts = torch.from_numpy(cat("opp_reply_count").astype(np.int64)).to(device)
            self.opp_counts = counts
            flat = counts.flatten()
            self.opp_starts = (torch.cumsum(flat, 0) - flat).view(-1, 2)
            self.opp_index = torch.from_numpy(cat("opp_reply_index").astype(np.int16)).to(device)
            self.opp_probability = torch.from_numpy(cat("opp_reply_probability").copy()).to(device)

        def opp_targets(self, index, board):
            counts = self.opp_counts[index, board]
            starts = self.opp_starts[index, board]
            total = int(counts.sum())
            target = torch.zeros(len(index), POLICY_SIZE, device=self.device)
            if total:
                rows = torch.repeat_interleave(torch.arange(len(index), device=self.device), counts,
                                               output_size=total)
                offsets = torch.cumsum(counts, 0) - counts
                within = torch.arange(total, device=self.device) - torch.repeat_interleave(
                    offsets, counts, output_size=total)
                entries = torch.repeat_interleave(starts, counts, output_size=total) + within
                target.index_put_((rows, self.opp_index[entries].long()),
                                  self.opp_probability[entries].float(), accumulate=True)
            mass = target.sum(1, keepdim=True)
            return target / mass.clamp_min(1e-8), (counts > 0) & (mass.squeeze(1) > 0)

        def batch(self, index):
            out = super().batch(index)
            out["opp_reply"] = [self.opp_targets(index, board) for board in (0, 1)]
            return out

    return OppReplyDataset


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m hivemind.distill.opp_reply", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    labels = sub.add_parser("labels", help="Write opp_reply_labels.npz into chunk dirs")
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
