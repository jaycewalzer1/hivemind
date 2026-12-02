"""Strength plan rank 6 with a stored prior (HDST v4/v5, selfplay --record-prior; talisman docs/time_strength_runs.md
section 10) and rl-loop's engine search options (--selfplay-engine-args search options, --match-engine-args,
--record-prior)."""
import json
import math
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_time_strength import TINY, WIDE, save_checkpoint, tiny  # noqa: E402
from test_trainer_extras import SEGMENT, hook_args, run, segment  # noqa: E402,F401

from hivemind import trainer_extras  # noqa: E402
from hivemind.cli import rl_loop  # noqa: E402
from hivemind.distill import record_prior, timing, train  # noqa: E402
from hivemind.distill.data import (  # noqa: E402
    HEADER_BYTES,
    PRIOR_VERSION,
    TIMED_PRIOR_VERSION,
    TIMED_VERSION,
    DistillDataset,
    chunk_paths,
    head_chunk,
    read_chunk,
)


def with_prior(path, out, rng, has_every=2):
    """`path` (v2 or v3) rewritten as v4 or v5 with a random prior per entry; every `has_every`-th record has one."""
    raw = bytearray(Path(path).read_bytes())
    version = struct.unpack_from("<I", raw, 4)[0]
    n, entries = struct.unpack_from("<QQ", raw, 12)
    has = (np.arange(n) % has_every == 0).astype(np.uint8)
    counts = read_chunk(path)["policy_count"].astype(np.int64)
    prior = np.zeros(entries, np.float16)
    start = 0
    for r in range(n):
        for b in range(2):
            c = counts[r, b]
            if has[r] and c:
                p = rng.dirichlet(np.ones(c))
                prior[start:start + c] = p
            start += c
    struct.pack_into("<I", raw, 4, {2: PRIOR_VERSION, 3: TIMED_PRIOR_VERSION}[version])
    Path(out).write_bytes(bytes(raw) + has.tobytes() + prior.tobytes())
    return has.astype(bool), prior


def v2_bytes(n, planes=78):
    """A tiny v2 chunk: n records, board A on turn with two entries each."""
    entries = 2 * n
    body = [b"HDST", struct.pack("<II", 2, planes), struct.pack("<QQ", n, entries),
            np.zeros(n * planes, np.int64).tobytes(), np.zeros(n * planes, np.float16).tobytes(),
            np.zeros(n, np.float32).tobytes(), np.zeros(3 * n, np.float32).tobytes(),
            np.zeros(n, np.float16).tobytes(), np.zeros(n, np.uint16).tobytes(), np.zeros(n, np.int8).tobytes(),
            np.tile(np.array([2, 0], np.uint16), n).tobytes(), np.tile(np.array([0, 5], np.uint16), n).tobytes(),
            np.full(entries, 0.5, np.float16).tobytes()]
    return b"".join(body)


# --- the reader -------------------------------------------------------------------------------

def test_v4_and_v5_read_like_v2_and_v3_plus_the_prior(tmp_path):
    raw = v2_bytes(3)
    (tmp_path / "a.dst").write_bytes(raw)
    has = np.array([1, 0, 1], np.uint8)
    prior = np.array([0.25, 0.75, 0, 0, 0.5, 0.5], np.float16)
    v4 = bytearray(raw)
    struct.pack_into("<I", v4, 4, PRIOR_VERSION)
    (tmp_path / "b.dst").write_bytes(bytes(v4) + has.tobytes() + prior.tobytes())
    plain, stored = read_chunk(tmp_path / "a.dst"), read_chunk(tmp_path / "b.dst")
    assert "has_prior" not in plain and "prior_probability" not in plain
    assert all(np.array_equal(plain[k], stored[k]) for k in plain)
    assert stored["has_prior"].tolist() == [True, False, True]
    assert np.array_equal(stored["prior_probability"], prior)
    cut = head_chunk(stored, 2)
    assert cut["has_prior"].tolist() == [True, False] and np.array_equal(cut["prior_probability"], prior[:4])
    (tmp_path / "c.dst").write_bytes(bytes(v4) + has.tobytes())
    with pytest.raises(ValueError):
        read_chunk(tmp_path / "c.dst")


def test_attach_timing_turns_v4_into_v5_with_the_prior_last(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    raw = v2_bytes(2)
    v4 = bytearray(raw)
    struct.pack_into("<I", v4, 4, PRIOR_VERSION)
    tail = np.array([1, 1], np.uint8).tobytes() + np.array([0.5, 0.5, 0.125, 0.875], np.float16).tobytes()
    (data / "a.dst").write_bytes(bytes(v4) + tail)
    (data / "b.dst").write_bytes(raw)
    rows = {"team": np.zeros(4), "clocks": np.full((4, 4), 1000.0), "elapsed": np.full((4, 2), 10.0),
            "recent": np.zeros((4, 20)), "arrivals": np.ones((4, 20))}
    monkeypatch.setattr(timing, "read_seat_rows", lambda path: rows)
    monkeypatch.setattr(timing, "game_lines", lambda lines: [(4, "checkmate")])
    (tmp_path / "log").write_text("")
    assert timing.attach_timing(tmp_path / "log", tmp_path / "rows", data)["rewritten"] == 2
    a, b = read_chunk(data / "a.dst"), read_chunk(data / "b.dst")
    assert struct.unpack_from("<I", (data / "a.dst").read_bytes()[:HEADER_BYTES], 4)[0] == TIMED_PRIOR_VERSION
    assert struct.unpack_from("<I", (data / "b.dst").read_bytes()[:HEADER_BYTES], 4)[0] == TIMED_VERSION
    assert a["has_prior"].all() and a["prior_probability"].tolist() == [0.5, 0.5, 0.125, 0.875]
    assert np.array_equal(a["seat_clocks_ms"], b["seat_clocks_ms"]) and a["has_arrivals"].all()
    assert timing.attach_timing(tmp_path / "log", tmp_path / "rows", data)["rewritten"] == 0


# --- surprise weighting -----------------------------------------------------------------------

@pytest.fixture
def prior_batch(tmp_path):
    if not (SEGMENT / "train" / "seg00").is_dir():
        pytest.skip("no int-shared fixture")
    path = chunk_paths([SEGMENT / "train" / "seg00"])[0]
    has, _ = with_prior(path, tmp_path / path.name, np.random.default_rng(0))
    chunk = read_chunk(tmp_path / path.name, layout="wide")
    dataset = record_prior.dataset_class()([chunk], torch.device("cpu"), source=1)
    return dataset.batch(torch.arange(64)), has[:64]


def test_stored_prior_kl(prior_batch):
    batch, has = prior_batch
    kl, covered = train.stored_prior_kl(batch["policy"], batch["prior"])
    on_turn = batch["policy"][0][2] | batch["policy"][1][2]
    assert torch.equal(covered, torch.from_numpy(has) | ~on_turn)
    # Against a prior equal to the target itself the KL is 0.
    same = [(target, mask) for target, _, mask in batch["policy"]]
    zero, _ = train.stored_prior_kl(batch["policy"], same)
    assert torch.allclose(zero, torch.zeros_like(zero), atol=1e-4)
    # Hand-computed for one covered row and board.
    r = int(torch.nonzero(torch.from_numpy(has) & batch["policy"][0][2])[0])
    target, legal, _ = batch["policy"][0]
    prior = batch["prior"][0][0][r]
    p, q = target[r][legal[r]], prior[legal[r]] / prior[legal[r]].sum()
    expected = (p[p > 0] * (p[p > 0].log() - q[p > 0].clamp_min(1e-8).log())).sum()
    boards = [b for b in range(2) if batch["policy"][b][2][r]]
    if boards == [0]:
        assert torch.allclose(kl[r], expected, atol=1e-4)


def test_surprise_weights_use_the_stored_prior_where_there_is_one(prior_batch):
    batch, has = prior_batch
    net = tiny(1, **WIDE)
    recomputed = train.surprise_weights(batch, train.Heads(surprise=1.0, prior=net))
    heads = train.Heads(surprise=1.0, prior=net)
    heads.stored_prior = True
    mixed = train.surprise_weights(batch, heads)
    kl_net, has_policy = train.surprise_kl(batch["policy"], net(batch["planes"])[1])
    kl_stored, covered = train.stored_prior_kl(batch["policy"], batch["prior"])
    kl = torch.where(covered, kl_stored, kl_net)
    assert torch.allclose(mixed[has_policy], (kl / kl[has_policy].mean())[has_policy], atol=1e-5)
    assert not torch.allclose(mixed, recomputed)
    # A batch without stored priors weighs exactly as before.
    plain = {k: v for k, v in batch.items() if k != "prior"}
    assert torch.equal(train.surprise_weights(plain, heads), recomputed)


def test_a_trainer_run_with_stored_priors(segment, tmp_path, monkeypatch):  # noqa: F811
    rng = np.random.default_rng(1)
    for name in ("seg00", "seg01"):
        for path in chunk_paths([segment / "train" / name]):
            with_prior(path, path, rng)
    init = save_checkpoint(tmp_path / "init.pt", tiny(**WIDE), {**TINY, **WIDE})
    data, val = segment / "train" / "seg00", segment / "train" / "seg01"
    stored, history = run(train, tmp_path, monkeypatch, "stored", init, data, val, "--surprise-weight", "0.5",
                          "--surprise-stored-prior")
    recomputed, _ = run(train, tmp_path, monkeypatch, "recomputed", init, data, val, "--surprise-weight", "0.5")
    assert all(torch.isfinite(v).all() for v in stored["model"].values())
    assert all(math.isfinite(v) for v in history[-1].values() if isinstance(v, float))
    assert not torch.equal(stored["model"]["stem.body.0.weight"], recomputed["model"]["stem.body.0.weight"])
    with pytest.raises(SystemExit):
        run(train, tmp_path, monkeypatch, "refused", init, data, val, "--surprise-stored-prior")


def test_a_run_without_the_flag_ignores_stored_priors(segment, tmp_path, monkeypatch):  # noqa: F811
    """v4 chunks train exactly like the v2/v3 chunks they extend when --surprise-stored-prior is off."""
    init = save_checkpoint(tmp_path / "init.pt", tiny(**WIDE), {**TINY, **WIDE})
    data, val = segment / "train" / "seg00", segment / "train" / "seg01"
    plain, plain_history = run(train, tmp_path, monkeypatch, "plain", init, data, val)
    copy = tmp_path / "copy"
    shutil.copytree(segment, copy)
    rng = np.random.default_rng(2)
    for path in chunk_paths([copy / "train" / "seg00", copy / "train" / "seg01"]):
        with_prior(path, path, rng)
    stored, stored_history = run(train, tmp_path, monkeypatch, "v4", init, copy / "train" / "seg00",
                                 copy / "train" / "seg01")
    assert all(torch.equal(plain["model"][k], stored["model"][k]) for k in plain["model"])
    drop = lambda h: [{k: v for k, v in e.items() if k != "seconds"} for e in h]  # noqa: E731
    assert drop(plain_history) == drop(stored_history)


def test_the_dataset_without_stored_priors():
    chunk = read_chunk_like(3)
    dataset = record_prior.dataset_class()([chunk], torch.device("cpu"), source=1)
    batch = dataset.batch(torch.arange(3))
    assert not batch["prior"][0][1].any() and not batch["prior"][1][1].any()
    base = DistillDataset([read_chunk_like(3)], torch.device("cpu"), source=1).batch(torch.arange(3))
    assert all(torch.equal(batch[k], base[k]) for k in base if k != "policy")


def read_chunk_like(n):
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "x.dst"
        path.write_bytes(v2_bytes(n))
        return read_chunk(path)


# --- rl-loop: search options, match options, --record-prior -----------------------------------

def test_help_flags_expand_braces_and_match_whole_flags():
    text = ("    --cpuct-init <x> --enhanced-checks-first-visit <bool>\n"
            "    --{contender,baseline}-{mate-probe,frozen-race,\n      gumbel-root-search} <bool>\n"
            "    --{contender,baseline}-root-gumbel-{pool-size,replenishment} <n>\n")
    flags = trainer_extras.help_flags(text)
    assert {"--cpuct-init", "--enhanced-checks-first-visit", "--contender-gumbel-root-search",
            "--baseline-frozen-race", "--baseline-root-gumbel-replenishment"} <= flags
    assert "--enhanced-checks" not in flags
    assert trainer_extras.engine_lacks(text, ["--enhanced-checks", "0.1", "--cpuct-init", "2"]) == ["--enhanced-checks"]


def test_hooks_for_search_options_match_args_and_record_prior():
    args = hook_args("--selfplay-engine-args", "--cpuct-init 2.5 --variance-scaled-cpuct true --enhanced-checks 0.1",
                     "--match-engine-args", "--contender-gumbel-root-search true --baseline-cpuct-base 19652",
                     "--record-prior", "--surprise-weight", "0.5")
    assert trainer_extras.selfplay_args(args) == ["--cpuct-init", "2.5", "--variance-scaled-cpuct", "true",
                                                  "--enhanced-checks", "0.1", "--record-prior", "true"]
    assert trainer_extras.match_args(args) == ["--contender-gumbel-root-search", "true", "--baseline-cpuct-base",
                                               "19652"]
    assert trainer_extras.trainer_args(args) == ["--surprise-weight", "0.5", "--surprise-stored-prior"]
    alone = hook_args("--record-prior")
    assert trainer_extras.selfplay_args(alone) == ["--record-prior", "true"] and trainer_extras.trainer_args(alone) == []
    assert trainer_extras.match_args(hook_args()) == []


@pytest.mark.parametrize("argv", [
    ["--match-engine-args", "--contender-model x"], ["--match-engine-args", "--cpuct-init 2"],
    ["--match-engine-args", "--contender-cpuct-base"], ["--selfplay-engine-args", "--gumbel-root-search true"],
    ["--selfplay-engine-args", "--cpuct-init --fpu-reduction"],
])
def test_refusals(argv):
    with pytest.raises(SystemExit):
        hook_args(*argv)


def test_record_prior_refusals():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-heads", default="all")
    parser.add_argument("--search-balance", action="store_true")
    parser.add_argument("--think-labels", action="store_true")
    trainer_extras.add_arguments(parser)
    for argv in (["--search-balance", "--record-prior"], ["--think-labels", "--record-prior"]):
        with pytest.raises(SystemExit):
            trainer_extras.validate(parser.parse_args(argv), parser)


HELP = ("--deep-fraction F\n--fast-nodes B\n--record-prior <bool>\n--cpuct-init <x> --enhanced-checks <x>\n"
        "--{contender,baseline}-{gumbel-root-search,cpuct-base} <x>\n")


def test_rl_loop_wires_record_prior_search_options_and_match_args(tmp_path, monkeypatch):
    from test_rl_loop_search_balance import World
    on = World(tmp_path / "on", rl_loop, monkeypatch, selfplay_engine_args="--cpuct-init 2.5 --enhanced-checks 0.1",
               match_engine_args="--contender-gumbel-root-search true", record_prior=True, surprise_weight=0.5)
    real = on.run
    monkeypatch.setattr(rl_loop.subprocess, "run", lambda command, *a, **k: (
        SimpleHelp(HELP) if isinstance(command, list) and str(command[-1]) == "--help" else real(command, *a, **k)))
    on.loop().run(1, 1)
    sp = [c for c in on.commands if isinstance(c, list) and len(c) > 1 and c[1] == "selfplay"]
    val = [c for c in sp if "/val" in " ".join(c)]
    games = [c for c in sp if c not in val]
    assert games and all(c[-6:] == ["--cpuct-init", "2.5", "--enhanced-checks", "0.1", "--record-prior", "true"]
                         for c in games)
    assert val and all("--record-prior" not in c and "--cpuct-init" not in c for c in val)
    marker = json.loads((on.runs / "rl-it1" / "stages" / "seg00.done").read_text())
    assert marker["selfplay_engine_args"][-2:] == ["--record-prior", "true"]
    command = next(c for c in on.commands if "distill-train" in c)
    assert command[-3:] == ["--surprise-weight", "0.5", "--surprise-stored-prior"]
    matches = [c for c in on.commands if isinstance(c, list) and len(c) > 1 and c[1] == "tournament"]
    assert matches and all(c[-2:] == ["--contender-gumbel-root-search", "true"] for c in matches)
    done = [json.loads(p.read_text()) for p in (on.runs / "rl-it1" / "stages").glob("match_*.done")]
    assert done and all(d["match_engine_args"] == ["--contender-gumbel-root-search", "true"] for d in done)


def test_rl_loop_refuses_options_the_engines_lack(tmp_path, monkeypatch):
    from test_rl_loop_search_balance import World
    from hivemind.cli.rl_loop import StageFailed
    for options in ({"selfplay_engine_args": "--enhanced-checks-first-visit true"}, {"record_prior": True},
                    {"match_engine_args": "--contender-gumbel-root-search true"}):
        world = World(tmp_path / str(len(list(tmp_path.iterdir()))), rl_loop, monkeypatch, **options)
        with pytest.raises((StageFailed, SystemExit)):
            world.loop().run(1, 1)


class SimpleHelp:
    def __init__(self, text):
        self.returncode, self.stdout, self.stderr = 0, text, ""
