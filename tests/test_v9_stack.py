"""Unit tests for the v9 stack: Net2Wider/Net2Deeper twin-m-v9 embedding and gradient flow,
optimistic policy head & loss, dual-regime league planning, dual gate2 promotion rule,
--think-forward-extras, and reanalyse search-flag forwarding."""

import argparse
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from hivemind import gate2, league, trainer_extras, v9_arch, wave2
from hivemind.architectures.twin_board import get_twin_board_model
from hivemind.cli import reanalyse as reanalyse_cli
from hivemind.distill.train import _OptimisticExportWrapper, optimistic_policy_loss


def test_embed_s_to_v9_preserves_outputs_and_has_nonzero_gradients(tmp_path):
    torch.manual_seed(7)
    narrow = get_twin_board_model("twin-s").eval()
    ckpt_path = tmp_path / "narrow.pt"
    torch.save({"model": narrow.state_dict(), "size": "twin-s", "variant": {}}, ckpt_path)

    _, v9_s, var_s = v9_arch.embed_s_to_v9(ckpt_path, seed=11, optimistic_policy_head=True, size="twin-s")
    v9_s.eval()
    assert var_s["blocks"] == 8 and var_s["mid_attention"] is True and var_s["value_diff"] is True

    _, v9, variant = v9_arch.embed_s_to_v9(ckpt_path, seed=11, optimistic_policy_head=True, size="twin-m")
    v9.eval()
    params = sum(p.numel() for p in v9.parameters())
    assert 2_000_000 <= params <= 4_000_000, f"unexpected param count {params}"
    assert variant["blocks"] == 9
    assert variant["mid_attention"] is True
    assert variant["value_diff"] is True
    assert variant["optimistic_policy_head"] is True

    planes = v9_arch.parity_inputs(8, seed=13)
    narrow_x = v9_arch.narrow_inputs(planes)
    wide_x = planes
    if isinstance(narrow_x, np.ndarray):
        narrow_x = torch.from_numpy(narrow_x)
    if isinstance(wide_x, np.ndarray):
        wide_x = torch.from_numpy(wide_x)
    with torch.no_grad():
        ref = v9_arch._torch_eval_outputs(narrow, narrow_x)
        ours_s = v9_arch._torch_eval_outputs(v9_s, wide_x)
        ours = v9_arch._torch_eval_outputs(v9, wide_x)
        _, aux = v9.forward_with_aux(wide_x, optimistic_policy=True)
    for key in v9_arch.OUTPUTS:
        diff_s = float(np.abs(ref[key] - ours_s[key]).max())
        diff = float(np.abs(ref[key] - ours[key]).max())
        assert diff_s <= 1e-5, f"twin-s-v9 output {key} differed by {diff_s}"
        assert diff <= 1e-5, f"twin-m-v9 output {key} differed by {diff}"
    assert float(np.abs(ours["arrivals"]).max()) == 0.0
    assert float(np.abs(ours["wait"]).max()) == 0.0
    assert aux["optimistic_policy"][0].shape == torch.Size(ref["pi_a"].shape)
    assert aux["optimistic_policy"][1].shape == torch.Size(ref["pi_b"].shape)

    # Step 1 backward: reading weights from wider channels 128..191, block 8, mid_attention, value_diff, and opt head
    # all receive immediate non-zero gradients; after 1 SGD step, stem[128:] receives non-zero gradients on Step 2!
    v9.train()
    opt = torch.optim.SGD(v9.parameters(), lr=1e-2)
    opt.zero_grad()
    outputs, aux = v9.forward_with_aux(wide_x, optimistic_policy=True)
    val, (pi_a, pi_b), _, wdl, _ = outputs[:5]
    opt_a, opt_b = aux["optimistic_policy"]
    loss = (val.square().mean() + pi_a.square().mean() + pi_b.square().mean()
            + wdl.square().mean() + opt_a.square().mean() + opt_b.square().mean())
    loss.backward()

    assert float(v9.stem.body[0].weight.grad[:128, 39:].abs().max()) > 0.0
    assert float(v9.blocks[0].body[0].weight.grad[:256, 128:].abs().max()) > 0.0
    assert float(v9.blocks[8].body[7].weight.grad[:128].abs().max()) > 0.0
    assert float(v9.mid_attention.to_channels[1].weight.grad[:128].abs().max()) > 0.0
    assert float(v9.value_head.body[0].weight.grad[:, 128:].abs().max()) > 0.0
    assert float(next(v9.optimistic_policy_head.parameters()).grad.abs().max()) > 0.0

    opt.step()
    opt.zero_grad()
    outputs2, aux2 = v9.forward_with_aux(wide_x, optimistic_policy=True)
    val2, (pi_a2, pi_b2), _, wdl2, _ = outputs2[:5]
    opt_a2, opt_b2 = aux2["optimistic_policy"]
    loss2 = (val2.square().mean() + pi_a2.square().mean() + pi_b2.square().mean()
             + wdl2.square().mean() + opt_a2.square().mean() + opt_b2.square().mean())
    loss2.backward()
    assert float(v9.stem.body[0].weight.grad[128:, :].abs().max()) > 0.0
    assert float(v9.blocks[8].body[0].weight.grad.abs().max()) > 0.0

    # Verify exact published clock-it13 variant (value_diff=True, attention_dim=0, se_every=0) + ONNX init_v9 parity
    it13_var = {
        "mid_attention": False, "value_diff": True, "blocks": None, "channels": None,
        "attention_dim": 0, "attention_style": "full", "block": "bottleneck",
        "se_every": 0, "planes_per_board": 39,
    }
    noattn = get_twin_board_model("twin-s", **it13_var).eval()
    noattn_ckpt = tmp_path / "it13_noattn.pt"
    torch.save({"model": noattn.state_dict(), "size": "twin-s", "variant": it13_var}, noattn_ckpt)
    rec = v9_arch.init_v9(noattn_ckpt, tmp_path / "distill", tmp_path / "models",
                          name="twin-s-v9", positions=8, seed=3, size="twin-s")
    assert rec["variant"]["attention_style"] == "lite"
    assert rec["variant"]["mid_attention"] is True
    assert rec["variant"]["se_every"] == 0
    assert max(rec["parity"]["torch"][k] for k in v9_arch.OUTPUTS) <= 1e-5

    # Verify _OptimisticExportWrapper blends cleanly
    v9.eval()
    wrapped = _OptimisticExportWrapper(v9, 0.25)
    with torch.no_grad():
        blended = wrapped(wide_x)
        raw_out, raw_aux = v9.forward_with_aux(wide_x, optimistic_policy=True)
    expected_a = 0.75 * raw_out[1][0] + 0.25 * raw_aux["optimistic_policy"][0]
    assert float((blended[1][0] - expected_a).abs().max()) <= 1e-6


def test_optimistic_policy_loss_upweights_positive_value_surprise():
    B, P = 4, 16
    logits_a = torch.zeros(B, P)
    logits_b = torch.zeros(B, P)
    target = torch.full((B, P), 1.0 / P)
    legal = torch.ones((B, P), dtype=torch.bool)
    mask = torch.ones(B, dtype=torch.bool)
    policies = [(target, legal, mask), (target, legal, mask)]
    # Mixed batch: rows 0..1 have +1.3 positive surprise, rows 2..3 have -1.3 negative surprise
    pred_v = torch.tensor([[-0.5], [-0.5], [0.5], [0.5]])
    true_v = torch.tensor([0.8, 0.8, -0.8, -0.8])
    _, weights = optimistic_policy_loss((logits_a, logits_b), policies, pred_v, true_v)
    assert float(weights[:2].mean()) > 10.0 * float(weights[2:].mean())


def _write_net_dir(root: Path, pairs_equal: list[float], pairs_free: list[float]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "done").write_text("ok\n")
    for arm, scores in (("equal", pairs_equal), ("free", pairs_free)):
        adir = root / arm
        adir.mkdir(parents=True, exist_ok=True)
        (adir / "done").write_text("ok\n")
        mean = sum(scores) / len(scores)
        (adir / "summary.json").write_text(
            f'{{"arm": "{arm}", "games": {2 * len(scores)}, "pairs": {len(scores)}, "score": {mean}, "errors": 0}}\n'
        )
        lines = ["part\tpair_index\topening_id\tcontender_team\tscore_pair\tgame_ids"]
        for i, s in enumerate(scores):
            lines.append(f"1\t{i}\top{i}\tT1,T2\t{s}\tg{2*i},g{2*i+1}")
        (adir / "pairs.tsv").write_text("\n".join(lines) + "\n")
    return root


def test_dual_gate_blocks_equal_arm_cheese_and_promotes_balanced_gain(tmp_path):
    n = 200
    inc = _write_net_dir(tmp_path / "inc", [0.5] * n, [0.5] * n)
    # Candidate cheeses clock (+0.10 on free) while regressing -0.025 on equal -> MUST NOT PROMOTE!
    cheese = _write_net_dir(
        tmp_path / "cheese",
        [0.0] * 5 + [0.5] * (n - 5),          # mean 0.4875 -> d_equal = -0.0125 (< -0.01 floor!)
        [1.0] * 40 + [0.5] * (n - 40),        # mean 0.60   -> d_free  = +0.10
    )
    dec_cheese = gate2.decide(cheese, inc, rule="dual", promote_z=1.0)
    assert dec_cheese["promoted"] is False
    assert "equal below floor" in dec_cheese["reason"]

    # Candidate holds equal steady (0.00) and gains +0.05 on free -> PROMOTES!
    strong = _write_net_dir(
        tmp_path / "strong",
        [0.5] * n,
        [1.0] * 20 + [0.5] * (n - 20),        # d_free = +0.05, d_mean = +0.025
    )
    dec_strong = gate2.decide(strong, inc, rule="dual", promote_z=1.0)
    assert dec_strong["promoted"] is True
    assert "dual mean d" in dec_strong["reason"]


def test_league_dual_pace_share_and_fixed_stock_v3(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    gen = tmp_path / "gen.onnx"
    gen.write_bytes(b"gen")
    fixed = tmp_path / "gen-it0.onnx"
    fixed.write_bytes(b"it13")

    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=10_000)
    league.add_arguments(parser)
    args = parser.parse_args([
        "--pace", "--pace-k-range", "80:300", "--pace-equal-share", "0.4",
        "--league", "--league-shares", "0.5,0.25,0.25", "--league-fixed-stock-v3",
    ])
    league.validate(args, parser)
    plan = league.plan(args, runs, 1, gen, fixed, 500)
    segs = list(plan["segments"].values())
    assert len(segs) == 20

    self_segs = [s for s in segs if s["theta"] == "self"]
    eq_self = [s for s in self_segs if s["league"].get("equal_pace")]
    assert len(eq_self) == 4  # 40% of 10 self segments
    for s in eq_self:
        assert s["engine_args"][:4] == ["--pace-k-min", "110", "--pace-k-max", "110"]

    fixed_segs = [s for s in segs if s["theta"].startswith("fixed:")]
    assert len(fixed_segs) == 10
    for s in fixed_segs:
        assert "--opponent-stock-v3" in s["engine_args"]
        assert s["league"]["stock_v3"] is True
        if s["theta"] == "fixed:k110":
            assert s["league"].get("equal_pace") is True
            assert s["engine_args"][:4] == ["--pace-k-min", "110", "--pace-k-max", "110"]


def test_think_forward_extras_and_reanalyse_forwarding():
    p = argparse.ArgumentParser()
    p.add_argument("--think-labels", action="store_true")
    p.add_argument("--search-balance", action="store_true")
    p.add_argument("--distributed", action="store_true")
    trainer_extras.add_arguments(p)

    # Without --think-forward-extras, --think-labels + --selfplay-engine-args is still refused (backward contract).
    with pytest.raises(SystemExit):
        a = p.parse_args(["--think-labels", "--selfplay-engine-args", "--forced-playouts-k 2"])
        trainer_extras.validate(a, p)

    # With --think-forward-extras, both --selfplay-engine-args and --record-prior are permitted!
    a = p.parse_args([
        "--think-labels", "--think-forward-extras", "--record-prior",
        "--selfplay-engine-args", "--deep-fraction 0.15 --deep-multiplier 4 --forced-playouts-k 2 "
                                  "--variance-scaled-cpuct true --enhanced-checks 0.1",
    ])
    trainer_extras.validate(a, p)
    sp_args = trainer_extras.selfplay_args(a)
    assert "--record-prior" in sp_args
    assert "--forced-playouts-k" in sp_args

    # Reanalyse forwards the search flags (forced playouts, cPUCT, enhanced checks) while skipping playout-cap flags.
    marker = {
        "wave2": wave2.from_args(argparse.Namespace(wave2=True, real_joint_rules=True)).as_dict(),
        "selfplay_engine_args": sp_args,
    }
    ra = reanalyse_cli.wave2_engine_args(marker)
    assert "--real-joint-tree" in ra
    assert "--forced-playouts-k" in ra
    assert "--variance-scaled-cpuct" in ra
    assert "--enhanced-checks" in ra
    assert "--deep-fraction" not in ra
    assert "--record-prior" not in ra
