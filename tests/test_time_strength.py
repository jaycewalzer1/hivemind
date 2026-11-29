"""Time / strength runs (talisman docs/time_strength_runs.md): the wait head, the think_gain head's timing inputs,
--train-heads {all, strength, time}, the KL anchor, the ONNX "wait" output and rl-loop's flags.

Parity against the code before these flags is checked against the fork at BASE (git show), skipped without git.
Chunk tests use the int-shared fixture (runs/wave2/int-shared of the talisman repo, or $HIVEMIND_INT_SHARED)
read-only and skip without it; anything written goes to tmp_path.
"""
import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from hivemind import time_strength
from hivemind.architectures.twin_board import (
    extra_outputs,
    get_twin_board_model,
    load_twin_board_checkpoint,
    timing_values,
    widen_to_wide_planes,
)
from hivemind.cli import rl_loop
from hivemind.constants import NUM_CLOCKED_CHANNELS_PER_BOARD, NUM_WIDE_CHANNELS_PER_BOARD
from hivemind.distill import train
from hivemind.distill.data import DistillDataset, read_chunk

FORK = Path(__file__).resolve().parents[1]
# The fork before the time / strength flags (talisman wave2-hivemind 57f90d7).
BASE = os.environ.get("TIME_STRENGTH_PARITY_REF", "57f90d7")
FIXTURE = Path(os.environ.get("HIVEMIND_INT_SHARED", FORK.parents[1] / "runs" / "wave2" / "int-shared"))
SEARCH = FIXTURE / "runs" / "rl-it1" / "search"
TINY = {"channels": 16, "blocks": 2, "attention_dim": 0, "se_every": 0}
WIDE = {"planes_per_board": NUM_WIDE_CHANNELS_PER_BOARD, "arrivals": True}


def tiny(seed=0, **variant):
    torch.manual_seed(seed)
    return get_twin_board_model("twin-s", **TINY, **variant).eval()


def planes(model, count=5, seed=0):
    return torch.rand(count, 2 * model.planes_per_board, 8, 8, generator=torch.Generator().manual_seed(seed))


def save_checkpoint(path, model, variant):
    torch.save({"model": model.state_dict(), "size": "twin-s", "variant": variant}, path)
    return path


def fixture_chunks():
    paths = sorted(SEARCH.glob("train/seg*/*.dst"))
    if not paths:
        pytest.skip(f"no int-shared fixture at {FIXTURE}")
    return paths


def base_module(relative, name, tmp_path_factory):
    try:
        source = subprocess.run(["git", "show", f"{BASE}:{relative}"], cwd=FORK, capture_output=True, text=True,
                                check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"the fork's git {BASE} is not available")
    path = tmp_path_factory.mktemp(name) / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def base_twin(tmp_path_factory):
    return base_module("src/hivemind/architectures/twin_board.py", "base_twin_board", tmp_path_factory)


@pytest.fixture(scope="module")
def base_train(tmp_path_factory):
    return base_module("src/hivemind/distill/train.py", "base_distill_train", tmp_path_factory)


@pytest.fixture(scope="module")
def base_loop(tmp_path_factory):
    return base_module("src/hivemind/cli/rl_loop.py", "base_rl_loop", tmp_path_factory)


def same_outputs(a, b):
    return all(torch.equal(x, y) for x, y in zip(flatten(a), flatten(b))) and len(flatten(a)) == len(flatten(b))


def flatten(outputs):
    value, (pi_a, pi_b), *rest = outputs
    return [value, pi_a, pi_b, *rest]


# --- the heads: a fresh head is no change ----------------------------------------------------

@pytest.mark.parametrize("variant", [{}, WIDE, {**WIDE, "think_gain": True}])
def test_a_fresh_wait_head_changes_no_other_output(variant):
    plain = tiny(**variant)
    headed = tiny(seed=1, **variant, wait_head=True)
    missing, unexpected = headed.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(key.startswith("wait_head.") for key in missing)
    x = planes(plain)
    with torch.no_grad():
        ours, reference = headed(x), plain(x)
    extras = extra_outputs(headed, ours)
    assert torch.equal(extras.pop("wait"), torch.zeros(len(x), 2))
    assert same_outputs(reference[:5], ours[:5])
    assert extras.keys() == extra_outputs(plain, reference).keys()
    assert all(torch.equal(extras[k], extra_outputs(plain, reference)[k]) for k in extras)
    # think_gain stays the last output (think.py and the trainer read outputs[-1]).
    if variant.get("think_gain"):
        assert torch.equal(ours[-1], reference[-1])


def test_output_order_arrivals_wait_think_gain():
    model = tiny(**WIDE, think_gain=True, wait_head=True)
    outputs = model(planes(model))
    assert len(outputs) == 8
    assert [tuple(t.shape) for t in outputs[5:]] == [(5, 20), (5, 2), (5, 2)]
    assert list(extra_outputs(model, outputs)) == ["arrivals", "wait", "think_gain"]


def test_the_wait_head_is_swap_equivariant_and_reads_the_timing_planes():
    narrow = tiny()
    state = widen_to_wide_planes(narrow.state_dict())
    model = tiny(seed=2, **WIDE, wait_head=True)
    model.load_state_dict(state, strict=False)
    with torch.no_grad():
        torch.nn.init.normal_(model.wait_head.body[-1].weight)
    x = planes(model)
    with torch.no_grad():
        offsets = model(x)[5 + 1]
        swapped = model(torch.cat(x.split(model.planes_per_board, dim=1)[::-1], dim=1))[6]
    assert torch.allclose(offsets, swapped.flip(1), atol=1e-5)
    # The new planes have zero stem weights, so only the heads that read them directly see a change there.
    y = x.clone()
    for block in range(2):
        start = block * NUM_WIDE_CHANNELS_PER_BOARD + NUM_CLOCKED_CHANNELS_PER_BOARD
        y[:, start:(block + 1) * NUM_WIDE_CHANNELS_PER_BOARD] = torch.rand(len(x), 26, 1, 1)
    with torch.no_grad():
        before, after = model(x), model(y)
    assert same_outputs(before[:5], after[:5])
    assert not torch.allclose(before[6], after[6])


def test_timing_values_are_the_constant_planes_after_the_board_planes():
    model = tiny(**WIDE)
    x = planes(model)
    stacked = torch.cat(x.split(model.planes_per_board, dim=1), dim=0)
    values = timing_values(stacked)
    assert values.shape == (10, NUM_WIDE_CHANNELS_PER_BOARD - 37)
    assert torch.allclose(values[0], x[0, 37:65].mean(dim=(1, 2)))


def test_the_think_head_with_timing_is_no_change_and_reads_the_timing():
    v1 = tiny(**WIDE, think_gain=True)
    with torch.no_grad():
        torch.nn.init.normal_(v1.think_gain_head.body[-1].weight)
    variant = {**TINY, **WIDE, "think_gain": True}
    loaded, _, loaded_variant = load_twin_board_checkpoint(
        {"model": v1.state_dict(), "size": "twin-s", "variant": variant}, think_gain_timing=True)
    loaded.eval()
    assert loaded_variant["think_gain_timing"] is True and loaded.think_gain_head.timing == 28
    x = planes(v1)
    with torch.no_grad():
        assert same_outputs(v1(x), loaded(x))
        torch.nn.init.normal_(loaded.think_gain_head.body[0].weight)
        y = x.clone()
        y[:, 40:65] += 1.0
        assert not torch.allclose(loaded(x)[-1], loaded(y)[-1])
    # Keeping the timing inputs is the default; dropping them is refused.
    state = {"model": loaded.state_dict(), "size": "twin-s", "variant": loaded_variant}
    assert load_twin_board_checkpoint(state)[2]["think_gain_timing"] is True
    with pytest.raises(ValueError):
        load_twin_board_checkpoint(state, think_gain_timing=False)


def test_the_loader_adds_keeps_and_drops_the_wait_head(tmp_path):
    plain = tiny(**WIDE)
    path = save_checkpoint(tmp_path / "plain.pt", plain, {**TINY, **WIDE})
    model, _, variant = load_twin_board_checkpoint(path)
    assert model.wait_head is None and "wait_head" not in variant and "think_gain_timing" not in variant
    model, _, variant = load_twin_board_checkpoint(path, wait_head=True)
    assert model.wait_head is not None and variant["wait_head"] is True
    headed = save_checkpoint(tmp_path / "headed.pt", model, variant)
    assert load_twin_board_checkpoint(headed)[0].wait_head is not None
    dropped, _, variant = load_twin_board_checkpoint(headed, wait_head=False)
    assert dropped.wait_head is None and "wait_head" not in variant


def test_headless_networks_compute_and_load_as_before(base_twin):
    for variant in ({}, WIDE, {**WIDE, "think_gain": True}, {"think_gain": True}):
        torch.manual_seed(3)
        old = base_twin.get_twin_board_model("twin-s", **TINY, **variant).eval()
        torch.manual_seed(3)
        new = get_twin_board_model("twin-s", **TINY, **variant).eval()
        assert list(old.state_dict()) == list(new.state_dict())
        assert all(torch.equal(a, b) for a, b in zip(old.state_dict().values(), new.state_dict().values()))
        x = planes(new)
        with torch.no_grad():
            assert same_outputs(old(x), new(x))
        checkpoint = {"model": old.state_dict(), "size": "twin-s", "variant": {**TINY, **variant}}
        assert base_twin.load_twin_board_checkpoint(checkpoint)[2] == load_twin_board_checkpoint(checkpoint)[2]


# --- ONNX --------------------------------------------------------------------------------------

def test_export_without_the_heads_is_byte_identical_to_before(base_twin, base_train, tmp_path, monkeypatch):
    pytest.importorskip("onnxsim")
    for name, variant in (("narrow", {}), ("wide", WIDE), ("think", {**WIDE, "think_gain": True})):
        source = save_checkpoint(tmp_path / f"{name}.pt", tiny(**variant), {**TINY, **variant})
        train.export(tmp_path, "twin-s", checkpoint_name=source.name, path=tmp_path / f"{name}-new.onnx",
                     fp32_path=tmp_path / f"{name}-new-fp32.onnx")
        # The exporter and the network both as they were.
        monkeypatch.setattr(base_train, "load_twin_board_checkpoint", base_twin.load_twin_board_checkpoint)
        base_train.export(tmp_path, "twin-s", checkpoint_name=source.name, path=tmp_path / f"{name}-old.onnx",
                          fp32_path=tmp_path / f"{name}-old-fp32.onnx")
        for suffix in ("", "-fp32"):
            assert (tmp_path / f"{name}-new{suffix}.onnx").read_bytes() == \
                (tmp_path / f"{name}-old{suffix}.onnx").read_bytes()


def test_add_heads_exports_a_zero_wait_output(tmp_path):
    pytest.importorskip("onnxsim")
    ort = pytest.importorskip("onnxruntime")
    variant = {**TINY, **WIDE, "think_gain": True}
    source = save_checkpoint(tmp_path / "tiny.pt", tiny(**WIDE, think_gain=True), variant)
    record = time_strength.add_heads(source, tmp_path / "out", wait=True, think_timing=True, positions=6)
    assert record["variant"]["wait_head"] is True and record["variant"]["think_gain_timing"] is True
    assert record["parity"]["onnx"]["wait_max_abs"] == 0 and record["parity"]["onnx"]["wait_shape"] == [6, 2]
    session = ort.InferenceSession(str(tmp_path / "out" / "tiny-heads.onnx"), providers=["CPUExecutionProvider"])
    assert [o.name for o in session.get_outputs()] == ["value", "pi_a", "pi_b", "wdl_out", "moves_left", "arrivals",
                                                       "wait", "think_gain"]


# --- the losses ------------------------------------------------------------------------------

def synthetic_policy(rows=6, seed=0):
    generator = torch.Generator().manual_seed(seed)
    legal = torch.rand(rows, 4672,
                       generator=generator) < 0.01
    legal[:, 0] = True
    legal[:, 100] = True
    target = torch.rand(legal.shape, generator=generator) * legal
    target = target / target.sum(1, keepdim=True)
    mask = torch.ones(rows, dtype=torch.bool)
    mask[-1] = False
    legal[-1] = True
    return target, legal, mask


def test_pass_logit_is_the_softmax_pass_probability():
    target, legal, mask = synthetic_policy()
    logits = torch.randn(legal.shape, generator=torch.Generator().manual_seed(1))
    z, valid = train.pass_logit(logits, legal, mask)
    probabilities = F.softmax(logits.masked_fill(~legal, float("-inf")), dim=1)[:, 0]
    assert valid[:-1].all() and not valid[-1]
    assert torch.allclose(torch.sigmoid(z[valid]), probabilities[valid], atol=1e-6)
    # Adding w to the pass logit is adding w to z.
    shifted = logits.clone()
    shifted[:, 0] += 0.7
    assert torch.allclose(torch.sigmoid(z[valid] + 0.7),
                          F.softmax(shifted.masked_fill(~legal, float("-inf")), dim=1)[valid, 0], atol=1e-6)


def test_the_wait_label_is_the_pass_share_and_the_term_trains_only_the_offset():
    policies = [synthetic_policy(seed=s) for s in (0, 1)]
    logits = [torch.randn(policies[0][1].shape, requires_grad=True) for _ in range(2)]
    offsets = torch.zeros(6, 2, requires_grad=True)
    loss, count = train.wait_loss(offsets, logits, policies)
    assert count.tolist() == [2, 2, 2, 2, 2, 0]
    z, _ = train.pass_logit(logits[0], *policies[0][1:])
    label = policies[0][0][:, 0]
    expected = F.binary_cross_entropy_with_logits(z[0], label[0])
    assert torch.allclose(train.wait_loss(offsets, logits, policies)[0][0],
                          (expected + F.binary_cross_entropy_with_logits(
                              train.pass_logit(logits[1], *policies[1][1:])[0][0], policies[1][0][0, 0])) / 2)
    loss.sum().backward()
    assert all(l.grad is None for l in logits) and offsets.grad.abs().sum() > 0
    assert torch.equal(offsets.grad[-1], torch.zeros(2))


def test_strength_mode_policy_loss_ignores_the_pass():
    target, legal, mask = synthetic_policy()
    t2, l2, m2 = train.non_pass_targets(target, legal, mask)
    assert (t2[:, 0] == 0).all() and not l2[:-1, 0].any() and torch.allclose(t2[m2].sum(1), torch.ones(int(m2.sum())))
    # Moving mass between the pass and the moves (in proportion) changes nothing.
    moved = target.clone()
    moved[:, 0] = moved[:, 0] * 3 + 0.2
    moved = moved / moved.sum(1, keepdim=True)
    t3, l3, m3 = train.non_pass_targets(moved, legal, mask)
    assert torch.equal(l2, l3) and torch.equal(m2, m3) and torch.allclose(t2, t3, atol=1e-6)
    # All visits on the pass: the row is out.
    only = target.clone()
    only[0] = 0
    only[0, 0] = 1
    assert not train.non_pass_targets(only, legal, mask)[2][0]


@pytest.fixture
def search_batch():
    chunks = fixture_chunks()
    dataset = DistillDataset([read_chunk(chunks[0], layout="wide")], torch.device("cpu"), source=1)
    return dataset.batch(torch.arange(min(64, len(dataset))))


WEIGHTS = {"search": {"policy_a": 1.0, "policy_b": 1.0, "wdl": 1.0, "value": 0.0, "moves_left": 0.1,
                      "arrivals": 0.05}, "raw": {"policy_a": 1.0}}


def test_strength_mode_gives_the_pass_logit_no_gradient(search_batch):
    model = tiny(**WIDE).train()
    kept = {}

    def keep(module, inputs, output):
        output.retain_grad()
        kept["out"] = output

    model.policy_head.register_forward_hook(keep)
    total, terms, _ = train.losses(model, search_batch, train.head_weights(WEIGHTS, "strength", 1.0),
                                   heads=train.Heads("strength"))
    total.backward()
    assert kept["out"].grad[:, 0].abs().max() == 0
    assert kept["out"].grad[:, 1:].abs().max() > 0
    # Scaling the pass share of every target leaves the policy terms as they are.
    moved = dict(search_batch)
    moved["policy"] = []
    for target, legal, mask in search_batch["policy"]:
        target = target.clone()
        target[:, 0] = target[:, 0] * 5 + 0.1 * legal[:, 0]
        moved["policy"].append((target / target.sum(1, keepdim=True), legal, mask))
    _, moved_terms, _ = train.losses(model, moved, WEIGHTS, heads=train.Heads("strength"))
    for name in ("policy_a", "policy_b"):
        assert torch.allclose(terms[name], moved_terms[name], atol=1e-5)
    _, all_terms, _ = train.losses(model, moved, WEIGHTS)
    assert not torch.allclose(all_terms["policy_a"], moved_terms["policy_a"])


def test_heads_none_and_the_default_heads_are_todays_loss(base_train, search_batch):
    results = []
    for losses, kwargs in ((base_train.losses, {}), (train.losses, {}), (train.losses, {"heads": train.Heads()})):
        model = tiny(**WIDE).train()
        total, terms, _ = losses(model, search_batch, WEIGHTS, **kwargs)
        total.backward()
        results.append((total.detach(), terms, [p.grad for p in model.parameters()]))
    for total, terms, grads in results[1:]:
        assert torch.equal(total, results[0][0]) and terms.keys() == results[0][1].keys()
        assert all((a is None and b is None) or torch.equal(a, b) for a, b in zip(grads, results[0][2]))


def test_the_kl_anchor_is_zero_against_itself_and_masks_like_the_policy(search_batch):
    model = tiny(**WIDE).train()
    anchor = tiny(**WIDE).eval()
    heads = train.Heads(anchor=anchor)
    per_row, _ = train._loss_rows(model.eval(), search_batch, heads=heads)
    loss, count = per_row["kl_anchor"]
    assert loss.abs().max() < 1e-5
    assert torch.equal(count, search_batch["policy"][0][2].float() + search_batch["policy"][1][2].float())
    other = tiny(seed=4, **WIDE).eval()
    per_row, _ = train._loss_rows(model.train(), search_batch, heads=train.Heads(anchor=other))
    assert per_row["kl_anchor"][0][count > 0].min() > 0
    # Its gradient is finite (illegal entries are -inf in both policies).
    per_row["kl_anchor"][0].sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.zero_grad()
    for strength in (True,):
        policies = [train.non_pass_targets(*policy) for policy in search_batch["policy"]]
        logits = model(search_batch["planes"])[1]
        anchor_logits = other(search_batch["planes"])[1]
        loss, _ = train.kl_anchor_loss(logits, anchor_logits, policies)
        loss.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.eval()
    # A narrow anchor (it13) on the wide inputs' narrow planes, against its widened copy.
    narrow = tiny()
    widened = tiny(**WIDE)
    widened.load_state_dict(widen_to_wide_planes(narrow.state_dict()), strict=False)
    per_row, _ = train._loss_rows(widened.eval(), search_batch,
                                  heads=train.Heads(anchor=narrow, anchor_narrow=True))
    assert per_row["kl_anchor"][0].abs().max() < 1e-5


def test_head_weights():
    weights = train.head_weights({"raw": {"policy_a": 1.0, "think_gain": 0.1},
                                  "search": {"policy_a": 1.0, "value": 1.0, "think_gain": 0.1}}, "time", 0.5)
    assert weights["search"] == {"policy_a": 0.0, "value": 0.0, "think_gain": 0.1, "wait": 0.5}
    assert weights["raw"]["wait"] == 0.0
    weights = train.head_weights({"search": {"policy_a": 1.0, "think_gain": 0.1}}, "strength", 0.5)
    assert weights["search"] == {"policy_a": 1.0, "think_gain": 0.0, "wait": 0.0}


def test_time_mode_freezes_everything_but_the_time_heads():
    model = tiny(**WIDE, think_gain=True, wait_head=True)
    train.freeze_for(model, "time")
    trains = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trains and all(name.startswith(("wait_head.", "think_gain_head.")) for name in trains)
    assert not model.stem.training and not model.policy_head.training and model.wait_head.training
    groups = train.parameter_groups(model, 1e-3, 1e-4)
    assert [g["name"] for g in groups] == ["heads"]
    assert sum(len(g["params"]) for g in train.parameter_groups(model, 1e-3)) == len(trains)
    strength = tiny(**WIDE, think_gain=True, wait_head=True)
    train.freeze_for(strength, "strength")
    assert not any(p.requires_grad for n, p in strength.named_parameters() if n.startswith(("wait_head.",
                                                                                              "think_gain_head.")))
    assert strength.stem.body[0].weight.requires_grad and strength.stem.training


# --- whole trainer runs ----------------------------------------------------------------------

def run_trainer(module, tmp_path, monkeypatch, name, init, *flags, steps=2):
    chunks = fixture_chunks()
    monkeypatch.setattr(module, "export", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", [
        "distill-train", "--init", str(init), "--search-data", str(chunks[0]), "--search-val", str(chunks[-1]),
        "--search-fraction", "1", "--batch-size", "32", "--steps", str(steps), "--eval-every", str(steps),
        "--eval-batch-size", "64", "--train-probe", "0", "--no-compile", "--lr", "0.01", "--trunk-lr", "0.005",
        "--search-value-weight", "0", "--seed", "5", *flags, "--out", str(tmp_path / name)])
    module.main()
    saved = torch.load(tmp_path / name / "last.pt", map_location="cpu", weights_only=True)
    return saved, json.loads((tmp_path / name / "history.json").read_text())


def test_time_mode_leaves_the_trunk_bit_identical(tmp_path, monkeypatch):
    init = save_checkpoint(tmp_path / "init.pt", tiny(**WIDE), {**TINY, **WIDE})
    saved, history = run_trainer(train, tmp_path, monkeypatch, "time", init, "--train-heads", "time",
                                 "--wait-head", steps=3)
    before = torch.load(init, map_location="cpu", weights_only=True)["model"]
    assert saved["variant"]["wait_head"] is True
    for key, value in before.items():  # weights and BatchNorm statistics alike
        assert torch.equal(saved["model"][key], value), key
    assert saved["model"]["wait_head.body.2.weight"].abs().sum() > 0
    assert all(torch.isfinite(value).all() for value in saved["model"].values())
    assert "search_wait" in history[-1] and math.isfinite(history[-1]["search_wait"])


def test_strength_mode_trains_the_trunk_and_not_the_time_heads(tmp_path, monkeypatch):
    model = tiny(**WIDE, think_gain=True, wait_head=True)
    variant = {**TINY, **WIDE, "think_gain": True, "wait_head": True}
    init = save_checkpoint(tmp_path / "init.pt", model, variant)
    saved, history = run_trainer(train, tmp_path, monkeypatch, "strength", init, "--train-heads", "strength",
                                 "--kl-anchor-weight", "0.1", "--kl-anchor-model", str(init))
    before = torch.load(init, map_location="cpu", weights_only=True)["model"]
    for key in before:
        if key.startswith(("wait_head.", "think_gain_head.")):
            assert torch.equal(saved["model"][key], before[key]), key
    assert not torch.equal(saved["model"]["stem.body.0.weight"], before["stem.body.0.weight"])
    assert all(torch.isfinite(value).all() for value in saved["model"].values())
    assert "search_kl_anchor" in history[-1] and "search_wait" not in history[-1]
    assert all(math.isfinite(v) for v in history[-1].values() if isinstance(v, float))


def test_a_default_run_is_bit_identical_to_before(base_train, tmp_path, monkeypatch):
    init = save_checkpoint(tmp_path / "init.pt", tiny(**WIDE), {**TINY, **WIDE})
    old, old_history = run_trainer(base_train, tmp_path, monkeypatch, "old", init)
    for name, flags in (("new", []), ("all", ["--train-heads", "all"])):
        new, new_history = run_trainer(train, tmp_path, monkeypatch, name, init, *flags)
        assert new["variant"] == old["variant"] and new["model"].keys() == old["model"].keys()
        assert all(torch.equal(new["model"][k], old["model"][k]) for k in old["model"])
        drop = lambda history: [{k: v for k, v in h.items() if k != "seconds"} for h in history]  # noqa: E731
        assert drop(new_history) == drop(old_history)


def test_time_mode_without_a_time_head_is_refused(tmp_path, monkeypatch):
    init = save_checkpoint(tmp_path / "init.pt", tiny(**WIDE), {**TINY, **WIDE})
    with pytest.raises(SystemExit):
        run_trainer(train, tmp_path, monkeypatch, "refused", init, "--train-heads", "time")


# --- rl-loop ---------------------------------------------------------------------------------

def hook_args(*argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--think-labels", action="store_true")
    parser.add_argument("--think-policy", action="store_true")
    time_strength.add_arguments(parser)
    args = parser.parse_args(list(argv))
    time_strength.validate(args, parser)
    return args


def test_hooks_are_off_by_default():
    assert time_strength.trainer_args(hook_args()) == []
    assert time_strength.trainer_args(argparse.Namespace()) == [] and not time_strength.active(argparse.Namespace())


def test_hooks_when_on(tmp_path):
    anchor = tmp_path / "it13.pt"
    anchor.write_bytes(b"x")
    assert time_strength.trainer_args(hook_args("--train-heads", "time", "--wait-head", "--wait-weight", "0.5")) == \
        ["--train-heads", "time", "--wait-head", "--wait-weight", "0.5"]
    assert time_strength.trainer_args(hook_args("--train-heads", "time", "--think-labels", "--think-timing")) == \
        ["--train-heads", "time", "--think-timing"]
    assert time_strength.trainer_args(hook_args("--train-heads", "strength", "--kl-anchor-weight", "0.2",
                                                "--kl-anchor-model", str(anchor))) == \
        ["--train-heads", "strength", "--kl-anchor-weight", "0.2", "--kl-anchor-model", str(anchor.resolve())]


@pytest.mark.parametrize("argv", [["--train-heads", "time"], ["--train-heads", "strength", "--think-labels"],
                                  ["--train-heads", "strength", "--think-policy"], ["--wait-weight", "1"],
                                  ["--kl-anchor-model", "x.pt"], ["--kl-anchor-weight", "-1"],
                                  ["--kl-anchor-weight", "0.1", "--kl-anchor-model", "/no/such.pt"],
                                  ["--train-heads", "time", "--wait-head", "--kl-anchor-weight", "0.1"],
                                  ["--think-timing"]])
def test_hook_validation(argv):
    with pytest.raises(SystemExit):
        hook_args(*argv)


def test_rl_loop_refuses_time_without_a_head(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["rl-loop", "--train-heads", "time"])
    with pytest.raises(SystemExit) as raised:
        rl_loop.main()
    assert raised.value.code == 2 and "--wait-head or --think-labels" in capsys.readouterr().err


def test_rl_loop_off_is_as_before_and_on_passes_the_trainer_flags(tmp_path, monkeypatch, base_loop):
    sys.path.insert(0, str(Path(__file__).parent))
    from test_rl_loop_search_balance import World, snapshot

    old = World(tmp_path / "old", base_loop, monkeypatch)
    old.loop().run(1, 1)
    new = World(tmp_path / "new", rl_loop, monkeypatch, train_heads="all", wait_head=False, kl_anchor_weight=0.0)
    new.loop().run(1, 1)
    assert new.commands == old.commands and snapshot(new) == snapshot(old)
    on = World(tmp_path / "on", rl_loop, monkeypatch, train_heads="time", wait_head=True)
    on.loop().run(1, 1)
    command = next(c for c in on.commands if "distill-train" in c)
    assert command[-3:] == ["--train-heads", "time", "--wait-head"]
    marker = json.loads((on.runs / "rl-it1" / "stages" / "train.done").read_text())
    assert marker["heads_trainer_args"] == ["--train-heads", "time", "--wait-head"]


# --- audit 2026-11-29: the pass-vs-move split under --train-heads strength, mass weighting --------------------

def pass_share(model, batch):
    """Mean P(pass) over the boards where the pass and a move are legal, per board."""
    out = []
    with torch.no_grad():
        logits = model(batch["planes"])[1]
    for board_logits, (_, legal, mask) in zip(logits, batch["policy"]):
        z, valid = train.pass_logit(board_logits, legal, mask)
        out.append(float(torch.sigmoid(z[valid]).mean()))
    return out


def test_the_pass_anchor_is_zero_at_the_reference_and_pulls_the_pass_logit(search_batch):
    model = tiny(**WIDE).train()
    heads = train.Heads("strength")
    heads.pass_ref = tiny(**WIDE).eval()
    per_row, _ = train._loss_rows(model.eval(), search_batch, heads=heads)
    loss, count = per_row["pass_anchor"]
    assert loss.abs().max() < 1e-5 and count.sum() > 0
    # against another reference the term is positive and gives the pass logit a gradient (plain strength gives none)
    heads.pass_ref = tiny(seed=4, **WIDE).eval()
    kept = {}
    def keep(module, inputs, output):
        output.retain_grad()
        kept["out"] = output

    model.policy_head.register_forward_hook(keep)
    model.train()
    weights = train.head_weights(WEIGHTS, "strength", 1.0)
    for table in weights.values():
        table["pass_anchor"] = 1.0
    total, terms, _ = train.losses(model, search_batch, weights, heads=heads)
    assert terms["pass_anchor"] > 0
    total.backward()
    assert kept["out"].grad[:, 0].abs().max() > 0
    # a narrow reference reads the narrow planes of the wide inputs (it13 against its widened copy: zero)
    narrow = tiny()
    widened = tiny(**WIDE)
    widened.load_state_dict(widen_to_wide_planes(narrow.state_dict()), strict=False)
    heads = train.Heads("strength")
    heads.pass_ref, heads.pass_ref_narrow = narrow, True
    per_row, _ = train._loss_rows(widened.eval(), search_batch, heads=heads)
    assert per_row["pass_anchor"][0].abs().max() < 1e-5


def test_strength_training_drifts_the_pass_split_and_the_pass_anchor_holds_it(tmp_path, monkeypatch, search_batch):
    """The audit's measurement in small: non-pass CE alone moves P(pass) (the pass is plane 0 of the shared policy
    conv); with --pass-anchor-weight it stays near the generator's."""
    init = save_checkpoint(tmp_path / "init.pt", tiny(**WIDE), {**TINY, **WIDE})
    before = pass_share(tiny(**WIDE), search_batch)
    drift = {}
    for name, flags in (("free", []), ("held", ["--pass-anchor-weight", "10"])):
        saved, history = run_trainer(train, tmp_path, monkeypatch, name, init, "--train-heads", "strength",
                                     "--lr", "0.05", "--trunk-lr", "0.05", *flags, steps=12)
        model = tiny(**WIDE)
        model.load_state_dict(saved["model"])
        drift[name] = max(abs(a - b) for a, b in zip(pass_share(model.eval(), search_batch), before))
        if flags:
            assert "search_pass_anchor" in history[-1] and math.isfinite(history[-1]["search_pass_anchor"])
    assert drift["held"] < 0.5 * drift["free"], drift


def test_non_pass_mass_weighting():
    target, legal, mask = synthetic_policy()
    target = target.clone()
    target[0] = 0
    target[0, 0], target[0, 100] = 0.99, 0.01  # 99% of the visits on the pass
    batch_policy = [(target, legal, mask), synthetic_policy(seed=1)]
    model_logits = [torch.randn(legal.shape), torch.randn(legal.shape)]

    class Fake(torch.nn.Module):
        arrivals_head = None
        think_gain_head = None

        def forward(self, planes):
            rows = planes.shape[0]
            return (torch.zeros(rows, 1), model_logits, None, torch.zeros(rows, 3), torch.zeros(rows, 1))

    batch = {"planes": torch.zeros(6, 1), "policy": batch_policy, "wdl": torch.zeros(6, 3),
             "value": torch.zeros(6), "moves_left": torch.zeros(6)}
    plain, _ = train._loss_rows(Fake(), batch, heads=train.Heads("strength"))
    heads = train.Heads("strength")
    heads.mass_weight = True
    weighted, _ = train._loss_rows(Fake(), batch, heads=heads)
    assert torch.equal(plain["policy_a"][0], weighted["policy_a"][0])  # the per-row losses are the same
    expected = plain["policy_a"][1] * (1 - target[:, 0])
    assert torch.allclose(weighted["policy_a"][1], expected) and weighted["policy_a"][1][0] == pytest.approx(0.01)


@pytest.mark.parametrize("flags, message", [
    (["--pass-anchor-weight", "1"], "go with --train-heads strength"),
    (["--non-pass-mass-weight"], "go with --train-heads strength"),
    (["--train-heads", "strength", "--pass-anchor-model", "x.pt"], "needs --pass-anchor-weight"),
    (["--train-heads", "strength", "--pass-anchor-weight", "-1"], "must be >= 0"),
])
def test_pass_anchor_refusals(tmp_path, monkeypatch, capsys, flags, message):
    init = save_checkpoint(tmp_path / "init.pt", tiny(**WIDE), {**TINY, **WIDE})
    with pytest.raises(SystemExit):
        run_trainer(train, tmp_path, monkeypatch, "x", init, *flags)
    assert message in capsys.readouterr().err


def test_rl_loop_hooks_pass_the_pass_anchor(tmp_path):
    parser = argparse.ArgumentParser()
    time_strength.add_arguments(parser)
    parser.add_argument("--think-labels", action="store_true")
    ref = tmp_path / "ref.pt"
    ref.write_bytes(b"x")
    args = parser.parse_args(["--train-heads", "strength", "--pass-anchor-weight", "2", "--pass-anchor-model",
                              str(ref), "--non-pass-mass-weight"])
    time_strength.validate(args, parser)
    assert time_strength.trainer_args(args) == ["--train-heads", "strength", "--pass-anchor-weight", "2.0",
                                                "--pass-anchor-model", str(ref.resolve()), "--non-pass-mass-weight"]
    off = parser.parse_args([])
    time_strength.validate(off, parser)
    assert time_strength.trainer_args(off) == []
    for argv in (["--pass-anchor-weight", "1"], ["--non-pass-mass-weight"], ["--train-heads", "time",
                                                                              "--non-pass-mass-weight"]):
        with pytest.raises(SystemExit):
            time_strength.validate(parser.parse_args(argv), parser)
