"""Strength plan extras (talisman docs/time_strength_runs.md section 8): the opponent-reply head and its labels,
surprise weighting, rl-loop's --search-q-blend / --surprise-weight / --opp-reply-head / --train-seed.

Parity against the code before these flags is checked against the fork at BASE (git show), skipped without git.
"""
import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_time_strength import FIXTURE, TINY, WIDE, base_module, planes, save_checkpoint, tiny  # noqa: E402

from hivemind import trainer_extras  # noqa: E402
from hivemind.architectures.twin_board import load_twin_board_checkpoint  # noqa: E402
from hivemind.cli import rl_loop  # noqa: E402
from hivemind.distill import opp_reply, train  # noqa: E402
from hivemind.distill.data import DistillDataset, chunk_paths, head_chunk, read_chunk  # noqa: E402

# The fork just before these flags (talisman wave2-hivemind 1c0cfde, the parent of the commit that added them).
BASE = os.environ.get("TRAINER_EXTRAS_PARITY_REF", "1c0cfde")
SEGMENT = FIXTURE / "runs" / "rl-it1" / "search"


def base(relative, name, tmp_path_factory):
    import test_time_strength
    old = test_time_strength.BASE
    test_time_strength.BASE = BASE
    try:
        return base_module(relative, name, tmp_path_factory)
    finally:
        test_time_strength.BASE = old


@pytest.fixture(scope="module")
def base_twin(tmp_path_factory):
    return base("src/hivemind/architectures/twin_board.py", "extras_base_twin", tmp_path_factory)


@pytest.fixture(scope="module")
def base_train(tmp_path_factory):
    return base("src/hivemind/distill/train.py", "extras_base_train", tmp_path_factory)


@pytest.fixture(scope="module")
def base_loop(tmp_path_factory):
    return base("src/hivemind/cli/rl_loop.py", "extras_base_loop", tmp_path_factory)


@pytest.fixture
def segment(tmp_path):
    """A copy of the int-shared fixture's segments (chunks and engine records dirs), so labels written next to
    the chunks never touch the shared fixture."""
    if not (SEGMENT / "train" / "seg00").is_dir():
        pytest.skip(f"no int-shared fixture at {FIXTURE}")
    root = tmp_path / "search"
    for name in ("seg00", "seg01"):
        shutil.copytree(SEGMENT / "train" / name, root / "train" / name)
        (root / "train_run" / name).mkdir(parents=True)
        shutil.copy(SEGMENT / "train_run" / name / "seat_clocks.tsv", root / "train_run" / name)
    return root


# --- the head ---------------------------------------------------------------------------------

@pytest.mark.parametrize("variant", [{}, WIDE, {**WIDE, "wait_head": True, "think_gain": True}])
def test_the_head_changes_no_output_and_is_training_only(variant):
    plain, headed = tiny(**variant), tiny(**variant, opp_reply_head=True)
    x = planes(plain)
    with torch.no_grad():
        a, b = plain(x), headed(x)
        outputs, (opp_a, opp_b) = headed.forward_with_opp_reply(x)
    flat = lambda o: [o[0], *o[1], *o[2:]]  # noqa: E731
    assert len(flat(a)) == len(flat(b)) and all(torch.equal(p, q) for p, q in zip(flat(a), flat(b)))
    assert all(torch.equal(p, q) for p, q in zip(flat(a), flat(outputs)))
    assert opp_a.shape == opp_b.shape == (5, 4672)
    # Every other parameter initialises as without the head.
    state = plain.state_dict()
    assert all(torch.equal(state[k], v) for k, v in headed.state_dict().items() if not k.startswith("opp_reply"))
    with pytest.raises(ValueError):
        plain.forward_with_opp_reply(x)


def test_the_head_is_swap_equivariant():
    model = tiny(**WIDE, opp_reply_head=True)
    x = planes(model)
    half = model.planes_per_board
    swapped = torch.cat((x[:, half:], x[:, :half]), dim=1)
    with torch.no_grad():
        _, (a, b) = model.forward_with_opp_reply(x)
        _, (sa, sb) = model.forward_with_opp_reply(swapped)
    assert torch.allclose(a, sb, atol=1e-5) and torch.allclose(b, sa, atol=1e-5)


def test_headless_networks_compute_as_before(base_twin):
    for variant in ({}, WIDE):
        torch.manual_seed(3)
        old = base_twin.get_twin_board_model("twin-s", **TINY, **variant).eval()
        new = tiny(3, **variant)
        x = planes(new)
        with torch.no_grad():
            assert all(torch.equal(p, q) for p, q in zip([old(x)[0], *old(x)[1]], [new(x)[0], *new(x)[1]]))
        assert old.state_dict().keys() == new.state_dict().keys()


def test_the_loader_adds_keeps_and_drops_the_head(tmp_path):
    path = save_checkpoint(tmp_path / "plain.pt", tiny(**WIDE), {**TINY, **WIDE})
    headed, _, variant = load_twin_board_checkpoint(path, opp_reply_head=True)
    assert variant["opp_reply_head"] is True and headed.opp_reply_head is not None
    again = save_checkpoint(tmp_path / "headed.pt", headed, variant)
    assert load_twin_board_checkpoint(again)[0].opp_reply_head is not None
    dropped, _, dropped_variant = load_twin_board_checkpoint(again, opp_reply_head=False)
    assert dropped.opp_reply_head is None and "opp_reply_head" not in dropped_variant
    assert "opp_reply_head" not in load_twin_board_checkpoint(path)[2]


def test_the_export_drops_the_head(tmp_path):
    pytest.importorskip("onnxsim")
    model = tiny(**WIDE, opp_reply_head=True)
    save_checkpoint(tmp_path / "headed.pt", model, {**TINY, **WIDE, "opp_reply_head": True})
    plain = load_twin_board_checkpoint(tmp_path / "headed.pt", opp_reply_head=False)[0]
    save_checkpoint(tmp_path / "plain.pt", plain, {**TINY, **WIDE})
    train.export(tmp_path, "twin-s", checkpoint_name="headed.pt", path=tmp_path / "headed.onnx")
    train.export(tmp_path, "twin-s", checkpoint_name="plain.pt", path=tmp_path / "plain.onnx")
    assert (tmp_path / "headed.onnx").read_bytes() == (tmp_path / "plain.onnx").read_bytes()


# --- labels -----------------------------------------------------------------------------------

def test_label_sources_take_the_other_teams_next_decision_on_that_board():
    # One game: records of teams 0, 1, 0, 1, 1; on turn [A, B] per record; then a second game.
    games = np.array([1, 1, 1, 1, 1, 2, 2])
    teams = np.array([0, 1, 0, 1, 1, 0, 1])
    on_turn = np.array([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 0], [1, 0]], bool)
    has = on_turn.copy()
    has[3, 0] = False        # team 1's board-A decision at record 3 is a fast record (no policy)
    source = opp_reply.label_sources(games, teams, on_turn, has)
    # Record 0 (team 0, A): team 1's next A decision is record 3, which has no policy: no label, not record 6.
    assert source[0].tolist() == [-1, -1]
    assert source[1].tolist() == [-1, 2]       # team 1 on B: team 0's next B decision is record 2
    assert source[2].tolist() == [-1, 4]       # A: record 3 again has no policy; B: record 4
    assert source[3].tolist() == [-1, -1]      # not labelled itself (no policy) and no later team-0 record
    assert source[5].tolist() == [6, -1]       # the second game, never across games
    assert source[6].tolist() == [-1, -1]


def test_labels_on_the_fixture(segment):
    directory = segment / "train" / "seg00"
    summary = opp_reply.write_labels(directory)
    assert summary["records"] > 0 and min(summary["labelled"]) > 0
    with np.load(directory / opp_reply.LABELS_NAME) as saved:
        source, count = saved["source"], saved["count"]
    games, teams = opp_reply.record_teams(segment / "train_run" / "seg00", len(source))
    chunks = [read_chunk(p) for p in chunk_paths([directory])]
    policy = np.concatenate([c["policy_count"] for c in chunks])
    for r, b in zip(*np.nonzero(source >= 0)):
        s = source[r, b]
        assert s > r and games[s] == games[r] and teams[s] != teams[r] and count[r, b] == policy[s, b]
    assert opp_reply.write_labels(directory)["kept"]
    # The dataset's targets are the labelling record's search policy.
    path = chunk_paths([directory])[0]
    chunk = opp_reply.attach(path, read_chunk(path, layout="wide"))
    dataset = opp_reply.dataset_class()([chunk], torch.device("cpu"), source=1)
    plain = DistillDataset([read_chunk(path, layout="wide")], torch.device("cpu"), source=1)
    rows = torch.arange(len(dataset))
    batch = dataset.batch(rows)
    targets = plain.batch(rows)["policy"]
    for board in range(2):
        target, mask = batch["opp_reply"][board]
        labelled = torch.from_numpy(source[:len(dataset), board] >= 0)
        assert torch.equal(mask, labelled)
        for r in torch.nonzero(mask).flatten()[:20].tolist():
            assert torch.allclose(target[r], targets[board][0][source[r, board]], atol=1e-6)
    # Rows of a dir without labels get none; the probe slice keeps rows and entries together.
    bare = opp_reply.attach(segment / "train" / "seg01" / "x.dst", {"value": np.zeros(4)})
    assert bare["opp_reply_count"].shape == (4, 2) and not bare["opp_reply_count"].any()
    cut = {**head_chunk(chunk, 7), **opp_reply.head(chunk, 7)}
    small = opp_reply.dataset_class()([cut], torch.device("cpu"), source=1).batch(torch.arange(7))
    assert all(torch.equal(small["opp_reply"][b][0], batch["opp_reply"][b][0][:7]) for b in range(2))


def test_labels_need_the_records_teams(segment):
    (segment / "train_run" / "seg00" / "seat_clocks.tsv").unlink()
    with pytest.raises(opp_reply.LabelError):
        opp_reply.write_labels(segment / "train" / "seg00")


def test_the_opp_reply_term_masks_unlabelled_boards():
    logits = (torch.randn(3, 4672), torch.randn(3, 4672))
    target = torch.zeros(3, 4672)
    target[:, 5] = 1
    mask_a, mask_b = torch.tensor([True, False, True]), torch.tensor([False, False, True])
    loss, count = train.opp_reply_loss(logits, ((target, mask_a), (target, mask_b)))
    assert count.tolist() == [1, 0, 2] and loss[1] == 0
    expected = -torch.log_softmax(logits[0][0], 0)[5]
    assert torch.allclose(loss[0], expected)


# --- surprise weighting -----------------------------------------------------------------------

@pytest.fixture
def search_batch():
    if not (SEGMENT / "train" / "seg00").is_dir():
        pytest.skip(f"no int-shared fixture at {FIXTURE}")
    chunk = chunk_paths([SEGMENT / "train" / "seg00"])[0]
    dataset = DistillDataset([read_chunk(chunk, layout="wide")], torch.device("cpu"), source=1)
    return dataset.batch(torch.arange(64))


def test_surprise_weights(search_batch):
    prior = tiny(1, **WIDE)
    batch = dict(search_batch)
    # Two raw rows and a fast record (no policy) keep weight 1.
    batch["source"] = batch["source"].clone()
    batch["source"][:2] = 0
    batch["policy"] = [(t, legal.clone(), m.clone()) for t, legal, m in batch["policy"]]
    for _, legal, mask in batch["policy"]:
        mask[2] = False
        legal[2] = True
    heads = train.Heads(surprise=0.5, prior=prior)
    weights = train.surprise_weights(batch, heads)
    assert torch.isfinite(weights).all() and (weights >= 0.5 - 1e-6).all()
    assert torch.equal(weights[:3], torch.ones(3))
    assert torch.allclose(weights[3:].mean(), torch.tensor(1.0), atol=1e-5)
    full = train.surprise_weights(batch, train.Heads(surprise=1.0, prior=prior))
    kl, _ = train.surprise_kl(batch["policy"], prior(batch["planes"])[1])
    assert torch.allclose(full[3:], kl[3:] / kl[3:].mean(), atol=1e-5)
    assert torch.allclose(weights[3:], 0.5 + 0.5 * full[3:], atol=1e-5)


def test_surprise_changes_the_loss_but_not_the_terms_reported(search_batch):
    model = tiny(**WIDE).train()
    weights = {"raw": {"policy_a": 1.0}, "search": {"policy_a": 1.0, "policy_b": 1.0, "wdl": 1.0, "moves_left": 0.1}}
    plain_total, plain_terms, _ = train.losses(model, search_batch, weights)
    heads = train.Heads(surprise=1.0, prior=tiny(1, **WIDE))
    total, terms, _ = train.losses(model, search_batch, weights, heads=heads)
    assert torch.isfinite(total) and not torch.equal(total, plain_total)
    assert all(torch.equal(terms[k], plain_terms[k]) for k in plain_terms)


# --- whole trainer runs -----------------------------------------------------------------------

def run(module, tmp_path, monkeypatch, name, init, data, val, *flags, steps=2):
    monkeypatch.setattr(module, "export", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", [
        "distill-train", "--init", str(init), "--search-data", str(data), "--search-val", str(val),
        "--search-fraction", "1", "--batch-size", "32", "--steps", str(steps), "--eval-every", str(steps),
        "--eval-batch-size", "64", "--train-probe", "64", "--no-compile", "--lr", "0.01", "--trunk-lr", "0.005",
        "--search-value-weight", "0", "--seed", "5", *flags, "--out", str(tmp_path / name)])
    module.main()
    saved = torch.load(tmp_path / name / "last.pt", map_location="cpu", weights_only=True)
    return saved, json.loads((tmp_path / name / "history.json").read_text())


def drop_seconds(history):
    return [{k: v for k, v in h.items() if k != "seconds"} for h in history]


def test_a_default_run_is_bit_identical_to_before(base_train, segment, tmp_path, monkeypatch):
    init = save_checkpoint(tmp_path / "init.pt", tiny(**WIDE), {**TINY, **WIDE})
    data, val = segment / "train" / "seg00", segment / "train" / "seg01"
    old, old_history = run(base_train, tmp_path, monkeypatch, "old", init, data, val)
    new, new_history = run(train, tmp_path, monkeypatch, "new", init, data, val)
    assert new["variant"] == old["variant"] and new["model"].keys() == old["model"].keys()
    assert all(torch.equal(new["model"][k], old["model"][k]) for k in old["model"])
    assert drop_seconds(new_history) == drop_seconds(old_history)
    assert not (data / opp_reply.LABELS_NAME).exists()


def test_the_opp_reply_head_trains_and_leaves_the_rest_as_a_plain_run_would_not(segment, tmp_path, monkeypatch):
    init = save_checkpoint(tmp_path / "init.pt", tiny(**WIDE), {**TINY, **WIDE})
    data, val = segment / "train" / "seg00", segment / "train" / "seg01"
    saved, history = run(train, tmp_path, monkeypatch, "opp", init, data, val, "--opp-reply-head")
    assert saved["variant"]["opp_reply_head"] is True
    assert (data / opp_reply.LABELS_NAME).is_file() and (val / opp_reply.LABELS_NAME).is_file()
    assert all(torch.isfinite(v).all() for v in saved["model"].values())
    fresh = tiny(**WIDE, opp_reply_head=True).state_dict()
    assert not torch.equal(saved["model"]["opp_reply_head.body.3.weight"], fresh["opp_reply_head.body.3.weight"])
    last = history[-1]
    assert math.isfinite(last["search_opp_reply"]) and last["search_opp_reply"] > 0
    assert "opp_reply" not in history[-1] or math.isfinite(history[-1]["opp_reply"])


def test_strength_mode_with_surprise_and_the_opp_reply_head(segment, tmp_path, monkeypatch):
    model = tiny(**WIDE, wait_head=True)
    init = save_checkpoint(tmp_path / "init.pt", model, {**TINY, **WIDE, "wait_head": True})
    data, val = segment / "train" / "seg00", segment / "train" / "seg01"
    saved, history = run(train, tmp_path, monkeypatch, "both", init, data, val, "--train-heads", "strength",
                         "--opp-reply-head", "--opp-reply-weight", "0.3", "--surprise-weight", "0.5")
    before = torch.load(init, map_location="cpu", weights_only=True)["model"]
    assert all(torch.equal(saved["model"][k], before[k]) for k in before if k.startswith("wait_head."))
    assert not torch.equal(saved["model"]["stem.body.0.weight"], before["stem.body.0.weight"])
    assert all(torch.isfinite(v).all() for v in saved["model"].values())
    assert all(math.isfinite(v) for v in history[-1].values() if isinstance(v, float))
    plain, _ = run(train, tmp_path, monkeypatch, "plain", init, data, val, "--train-heads", "strength")
    assert not torch.equal(saved["model"]["stem.body.0.weight"], plain["model"]["stem.body.0.weight"])


@pytest.mark.parametrize("flags", [["--opp-reply-weight", "0.2"], ["--surprise-weight", "1.5"],
                                   ["--surprise-prior", "x.pt"],
                                   ["--train-heads", "time", "--wait-head", "--opp-reply-head"],
                                   ["--train-heads", "time", "--wait-head", "--surprise-weight", "0.5"]])
def test_trainer_refusals(segment, tmp_path, monkeypatch, flags):
    init = save_checkpoint(tmp_path / "init.pt", tiny(**WIDE), {**TINY, **WIDE})
    with pytest.raises(SystemExit):
        run(train, tmp_path, monkeypatch, "refused", init, segment / "train" / "seg00", segment / "train" / "seg01",
            *flags)


# --- rl-loop ----------------------------------------------------------------------------------

def hook_args(*argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-heads", default="all")
    trainer_extras.add_arguments(parser)
    args = parser.parse_args(list(argv))
    trainer_extras.validate(args, parser)
    return args


def test_hooks_off_and_on():
    assert trainer_extras.trainer_args(hook_args()) == [] and not trainer_extras.active(hook_args())
    assert trainer_extras.trainer_args(argparse.Namespace()) == []
    assert trainer_extras.train_seed(hook_args(), 4) == 4
    args = hook_args("--search-q-blend", "0.15", "--surprise-weight", "0.5", "--opp-reply-head",
                     "--opp-reply-weight", "0.2", "--train-seed", "77")
    assert trainer_extras.trainer_args(args) == ["--search-q-blend", "0.15", "--surprise-weight", "0.5",
                                                 "--opp-reply-head", "--opp-reply-weight", "0.2"]
    assert trainer_extras.train_seed(args, 4) == 77 and trainer_extras.active(hook_args("--train-seed", "1"))


@pytest.mark.parametrize("argv", [["--search-q-blend", "2"], ["--surprise-weight", "-1"], ["--opp-reply-weight", "1"],
                                  ["--train-heads", "time", "--opp-reply-head"],
                                  ["--train-heads", "time", "--surprise-weight", "0.1"]])
def test_hook_validation(argv):
    with pytest.raises(SystemExit):
        hook_args(*argv)


def test_rl_loop_off_is_as_before_and_on_passes_the_trainer_flags(tmp_path, monkeypatch, base_loop):
    from test_rl_loop_search_balance import World, snapshot

    old = World(tmp_path / "old", base_loop, monkeypatch)
    old.loop().run(1, 1)
    new = World(tmp_path / "new", rl_loop, monkeypatch, search_q_blend=0.0, surprise_weight=0.0,
                opp_reply_head=False, train_seed=None)
    new.loop().run(1, 1)
    assert new.commands == old.commands and snapshot(new) == snapshot(old)
    on = World(tmp_path / "on", rl_loop, monkeypatch, search_q_blend=0.15, opp_reply_head=True, train_seed=9)
    on.loop().run(1, 1)
    command = next(c for c in on.commands if "distill-train" in c)
    assert command[-3:] == ["--search-q-blend", "0.15", "--opp-reply-head"]
    assert command[command.index("--seed") + 1] == "9"
    marker = json.loads((on.runs / "rl-it1" / "stages" / "train.done").read_text())
    assert marker["extras_trainer_args"] == ["--search-q-blend", "0.15", "--opp-reply-head"]
    assert marker["train_seed"] == 9


# --- audit 2026-11-29: ranks 2, 9 and 10 reachable from rl-loop -----------------------------------------------

def test_hooks_for_human_data_and_selfplay_engine_args(tmp_path):
    human = tmp_path / "human"
    human.mkdir()
    args = hook_args("--human-data", str(human), "--human-weight", "0.5", "--human-fraction", "0.25",
                     "--selfplay-engine-args", "--forced-playouts-k 2 --policy-target-pruning true")
    assert trainer_extras.trainer_args(args) == ["--human-data", str(human.resolve()), "--human-weight", "0.5",
                                                 "--human-fraction", "0.25"]
    assert trainer_extras.selfplay_args(args) == ["--forced-playouts-k", "2", "--policy-target-pruning", "true"]
    assert trainer_extras.selfplay_args(hook_args()) == [] and trainer_extras.selfplay_args(argparse.Namespace()) == []
    assert trainer_extras.selfplay_args(hook_args("--selfplay-engine-args", "--deep-fraction 0.25 --fast-nodes 100")) \
        == ["--deep-fraction", "0.25", "--fast-nodes", "100"]


@pytest.mark.parametrize("argv", [
    ["--human-weight", "0.5"], ["--human-data", "nowhere"], ["--human-data", "nowhere", "--human-weight", "1"],
    ["--human-fraction", "0.1"],
    ["--selfplay-engine-args", "--model x"], ["--selfplay-engine-args", "--forced-playouts-k"],
    ["--selfplay-engine-args", "--fast-nodes 1 --fast-nodes 2"], ["--selfplay-engine-args", "--pace-k-min 80"],
])
def test_hook_validation_ranks_2_9_10(argv):
    with pytest.raises(SystemExit):
        hook_args(*argv)


def test_selfplay_engine_args_refusals(tmp_path):
    human = tmp_path / "h"
    human.mkdir()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-heads", default="all")
    parser.add_argument("--search-balance", action="store_true")
    parser.add_argument("--think-labels", action="store_true")
    trainer_extras.add_arguments(parser)
    for argv in (["--search-balance", "--selfplay-engine-args", "--forced-playouts-k 2"],
                 ["--think-labels", "--selfplay-engine-args", "--forced-playouts-k 2"],
                 ["--train-heads", "time", "--human-data", str(human), "--human-weight", "1"]):
        with pytest.raises(SystemExit):
            trainer_extras.validate(parser.parse_args(argv), parser)


def test_rl_loop_passes_selfplay_engine_args_and_human_data(tmp_path, monkeypatch):
    from test_rl_loop_search_balance import World
    from hivemind.cli.rl_loop import StageFailed

    human = tmp_path / "human"
    human.mkdir()
    on = World(tmp_path / "on", rl_loop, monkeypatch, selfplay_engine_args="--deep-fraction 0.25 --fast-nodes 100",
               human_data=[human], human_weight=0.5)
    on.loop().run(1, 1)
    sp = [c for c in on.commands if isinstance(c, list) and len(c) > 1 and c[1] == "selfplay"]
    val = [c for c in sp if "/val" in " ".join(c)]
    assert val and all("--deep-fraction" not in c for c in val)
    games = [c for c in sp if c not in val]
    assert games and all(c[-4:] == ["--deep-fraction", "0.25", "--fast-nodes", "100"] for c in games)
    marker = json.loads((on.runs / "rl-it1" / "stages" / "seg00.done").read_text())
    assert marker["selfplay_engine_args"] == ["--deep-fraction", "0.25", "--fast-nodes", "100"]
    assert "selfplay_engine_args" not in json.loads((on.runs / "rl-it1" / "stages" / "val.done").read_text())
    command = next(c for c in on.commands if "distill-train" in c)
    assert command[-4:] == ["--human-data", str(human), "--human-weight", "0.5"]
    # a flag the engine does not list is a stage failure, not a silent run without it
    off = World(tmp_path / "off", rl_loop, monkeypatch, selfplay_engine_args="--forced-playouts-k 2")
    with pytest.raises((StageFailed, SystemExit)):
        off.loop().run(1, 1)
