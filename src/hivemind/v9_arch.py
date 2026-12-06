"""v9 architecture upgrade: function-preserving Net2Wider + Net2Deeper initialization
from twin-s-clock-it13 (0.97M) into twin-m-v9 (2.3M, 192 ch, 9 blocks, two cross-board
attentions via mid_attention=True, value_diff=True [A+B, |A-B|], wide 130 planes,
arrivals_head, wait_head, and think_gain_head with timing).

At step 0 (zero GPU-hours spent), twin-m-v9 matches twin-s-clock-it13 on all five core
outputs (value, pi_a, pi_b, wdl_out, moves_left) to floating-point precision (< 1e-5 in
PyTorch FP32, < 1e-4 in ONNX FP32) while keeping active, symmetry-broken features in the
new channels (128..191) so gradients propagate from the very first optimizer step.
"""

import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from hivemind.architectures.twin_board import get_twin_board_model, load_twin_board_checkpoint
from hivemind.constants import NUM_WIDE_CHANNELS, NUM_WIDE_CHANNELS_PER_BOARD
from hivemind.think import INITIAL_LOGIT
from hivemind.wide import OUTPUTS, _convert_fp32, narrow_inputs, parity_inputs

V9_NAME = "twin-s-v9"
V9_SIZE = "twin-s"
V9_BLOCKS = {"twin-s": 8, "twin-m": 9}
V9_BASE_VARIANT = {
    "attention_dim": 64,
    "mid_attention": True,
    "value_diff": True,
    "attention_style": "lite",
    "planes_per_board": NUM_WIDE_CHANNELS_PER_BOARD,
    "arrivals": True,
    "wait_head": True,
    "think_gain": True,
    "think_gain_timing": True,
}
V9_VARIANT = {"blocks": V9_BLOCKS[V9_SIZE], **V9_BASE_VARIANT}
TORCH_TOLERANCE = 1e-5
ONNX_TOLERANCE = 1e-4
LOGIT_TOLERANCE = 1e-3


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy_bn(dst_bn, src_bn):
    n = src_bn.num_features
    dst_bn.weight.data[:n].copy_(src_bn.weight.data)
    dst_bn.bias.data[:n].copy_(src_bn.bias.data)
    dst_bn.running_mean[:n].copy_(src_bn.running_mean)
    dst_bn.running_var[:n].copy_(src_bn.running_var)
    dst_bn.num_batches_tracked.copy_(src_bn.num_batches_tracked)


@torch.no_grad()
def embed_s_to_v9(source_checkpoint, seed=0, optimistic_policy_head=False, size=V9_SIZE):
    """Build a v9 TwinBoardNet (`twin-s` fast TensorRT default or `twin-m` wider/deeper)
    whose step-0 outputs match `source_checkpoint` (twin-s-clock-it13) while activating
    dual cross-board attention (`mid_attention`), `|A - B|` value features (`value_diff`),
    wide 130 planes, arrivals, wait, think_gain(timing), and optional optimistic policy."""
    if size not in V9_BLOCKS:
        raise ValueError(f"embed_s_to_v9 supports size in {tuple(V9_BLOCKS)}, got {size!r}")
    torch.manual_seed(seed)
    src, src_size, src_variant = load_twin_board_checkpoint(
        source_checkpoint, wide=True, think_gain=False, wait_head=False,
        opp_reply_head=False, final_material_head=False, optimistic_policy_head=False)
    if src_size != "twin-s":
        raise ValueError(f"embed_s_to_v9 expects a twin-s source checkpoint, got {src_size!r}")
    variant = {
        "blocks": V9_BLOCKS[size],
        "se_every": src_variant.get("se_every", 4),
        "block": src_variant.get("block", "bottleneck"),
        **V9_BASE_VARIANT,
    }
    if src.attention is not None:
        variant["attention_dim"] = src.attention.to_tokens[0].out_channels
        variant["attention_style"] = "full" if hasattr(src.attention, "query_norm") else "lite"
    if optimistic_policy_head:
        variant["optimistic_policy_head"] = True
    torch.manual_seed(seed + 17)
    dst = get_twin_board_model(size, **variant)

    c_s = src.stem.body[0].out_channels
    op_s = src.blocks[0].body[0].out_channels

    # 1. Stem: channels 0..c_s-1 match src; channels c_s..191 keep Kaiming weights so
    #    their activations are diverse and non-zero from step 1.
    dst.stem.body[0].weight[:c_s].copy_(src.stem.body[0].weight)
    _copy_bn(dst.stem.body[1], src.stem.body[1])

    # 2. Trunk blocks 0..7 match twin-s blocks 0..7 on channels 0..c_s-1; block 8 starts
    #    as exact identity (zero final BN gamma/beta, Kaiming inner convs).
    for idx in range(len(src.blocks)):
        sb, db = src.blocks[idx], dst.blocks[idx]
        if sb.se_type:
            sc, dc = sb.se.body[0], db.se.body[0]
            dc.weight[:c_s, :c_s, :].copy_(sc.weight)
            dc.weight[:c_s, c_s:, :].zero_()
            dc.bias[:c_s].copy_(sc.bias)
        # 1x1 expand
        db.body[0].weight[:op_s, :c_s].copy_(sb.body[0].weight)
        db.body[0].weight[:op_s, c_s:].zero_()
        _copy_bn(db.body[1], sb.body[1])
        # kxk depthwise
        db.body[3].weight[:op_s].copy_(sb.body[3].weight)
        _copy_bn(db.body[4], sb.body[4])
        # 1x1 project
        db.body[6].weight[:c_s, :op_s].copy_(sb.body[6].weight)
        db.body[6].weight[:c_s, op_s:].zero_()
        _copy_bn(db.body[7], sb.body[7])

    for extra_idx in range(len(src.blocks), len(dst.blocks)):
        dst.blocks[extra_idx].body[7].weight.zero_()
        dst.blocks[extra_idx].body[7].bias.zero_()

    # 3. Cross-board pooled exchanges ("2" and "5"; "8" already starts at zero).
    c_d = dst.stem.body[0].out_channels
    for key in src.exchanges:
        se, de = src.exchanges[key], dst.exchanges[key]
        # Input is [own (c_d), other (c_d)]; src had [own (c_s), other (c_s)].
        de.message[0].weight.zero_()
        de.message[0].weight[:, :c_s].copy_(se.message[0].weight[:, :c_s])
        de.message[0].weight[:, c_d:c_d + c_s].copy_(se.message[0].weight[:, c_s:2 * c_s])
        de.message[0].bias.copy_(se.message[0].bias)
        # Output is [scale (c_d), shift (c_d)]; src had [scale (c_s), shift (c_s)].
        de.message[2].weight.zero_()
        de.message[2].bias.zero_()
        de.message[2].weight[:c_s].copy_(se.message[2].weight[:c_s])
        de.message[2].weight[c_d:c_d + c_s].copy_(se.message[2].weight[c_s:2 * c_s])
        de.message[2].bias[:c_s].copy_(se.message[2].bias[:c_s])
        de.message[2].bias[c_d:c_d + c_s].copy_(se.message[2].bias[c_s:2 * c_s])

    # 4. Final cross-board attention (when src is twin-s-noattn like clock-it13, da already
    #    starts at exact identity via zero to_channels BN gamma/beta, just like mid_attention).
    sa, da = src.attention, dst.attention
    if sa is not None and da is not None and type(sa) is type(da) and (
            da.to_tokens[0].out_channels == sa.to_tokens[0].out_channels):
        da.to_tokens[0].weight[:, :c_s].copy_(sa.to_tokens[0].weight)
        da.to_tokens[0].weight[:, c_s:].zero_()
        _copy_bn(da.to_tokens[1], sa.to_tokens[1])
        da.position.copy_(sa.position)
        if hasattr(da, "query_norm"):
            da.query_norm.load_state_dict(sa.query_norm.state_dict())
            da.memory_norm.load_state_dict(sa.memory_norm.state_dict())
            da.mlp_norm.load_state_dict(sa.mlp_norm.state_dict())
            da.mlp.load_state_dict(sa.mlp.state_dict())
        da.attention.load_state_dict(sa.attention.state_dict())
        da.to_channels[0].weight[:c_s].copy_(sa.to_channels[0].weight)
        _copy_bn(da.to_channels[1], sa.to_channels[1])
        da.to_channels[1].weight[c_s:].zero_()
        da.to_channels[1].bias[c_s:].zero_()

    # 5. Policy head (and optional optimistic policy head seeded from it13's policy).
    c_p = src.policy_head.body[0].out_channels
    for head in (dst.policy_head, *(
            (dst.optimistic_policy_head,) if dst.optimistic_policy_head is not None else ())):
        head.body[0].weight[:c_p, :c_s].copy_(src.policy_head.body[0].weight)
        head.body[0].weight[:c_p, c_s:].zero_()
        _copy_bn(head.body[1], src.policy_head.body[1])
        head.body[3].weight[:, :c_p].copy_(src.policy_head.body[3].weight)
        head.body[3].weight[:, c_p:].zero_()

    # 6. Value head: input is [A+B (c_d), |A-B| (c_d)]. Copy A+B (and |A-B| when src has value_diff).
    dst.value_head.body[0].weight.zero_()
    if src.value_diff:
        dst.value_head.body[0].weight[:, :c_s].copy_(src.value_head.body[0].weight[:, :c_s])
        dst.value_head.body[0].weight[:, c_d:c_d + c_s].copy_(src.value_head.body[0].weight[:, c_s:2 * c_s])
    else:
        dst.value_head.body[0].weight[:, :c_s].copy_(src.value_head.body[0].weight)
    _copy_bn(dst.value_head.body[1], src.value_head.body[1])
    dst.value_head.body_wdl.load_state_dict(src.value_head.body_wdl.state_dict())
    dst.value_head.body_plys.load_state_dict(src.value_head.body_plys.state_dict())
    dst.value_head.body_final.load_state_dict(src.value_head.body_final.state_dict())

    return src, dst, variant


def _torch_eval_outputs(model, planes):
    from hivemind.architectures.twin_board import extra_outputs

    model.eval()
    with torch.no_grad():
        outputs = model(planes)
    value, (pi_a, pi_b), _, wdl, plys = outputs[:5]
    named = {**dict(zip(OUTPUTS, (value, pi_a, pi_b, wdl, plys))), **extra_outputs(model, outputs)}
    return {name: tensor.numpy() for name, tensor in named.items()}


def _onnx_eval_outputs(path, planes):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    names = [output.name for output in session.get_outputs()]
    return dict(zip(names, session.run(None, {"data": planes.numpy()})))


def init_v9(checkpoint, out_dir, models_dir, name=None, positions=128, seed=0,
            optimistic_policy_head=True, size=V9_SIZE):
    """Create the v9 wide TwinBoardNet checkpoint and ONNX models from `checkpoint`
    (twin-s-clock-it13.pt), verify step-0 parity against narrow it13, and write metadata."""
    from hivemind.distill.train import export

    if name is None:
        name = f"{size}-v9"
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    checkpoint, out_dir, models_dir = Path(checkpoint), Path(out_dir), Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    narrow, _, narrow_variant = load_twin_board_checkpoint(checkpoint, wide=False)
    _, v9_model, v9_variant = embed_s_to_v9(checkpoint, seed=seed,
                                            optimistic_policy_head=optimistic_policy_head,
                                            size=size)
    narrow.eval()
    v9_model.eval()
    if v9_model.planes_per_board * 2 != NUM_WIDE_CHANNELS:
        raise RuntimeError("v9 network does not read the wide layout")

    pt_path = out_dir / f"{name}.pt"
    onnx_path = models_dir / f"{name}.onnx"
    fp32_path = models_dir / f"{name}-fp32.onnx"
    torch.save({
        "model": v9_model.state_dict(),
        "size": size,
        "variant": v9_variant,
        "embedded_from": {"path": str(checkpoint), "sha256": sha256(checkpoint)},
    }, pt_path)

    planes = parity_inputs(positions, seed)
    ref_torch = _torch_eval_outputs(narrow, narrow_inputs(planes))
    ours_torch = _torch_eval_outputs(v9_model, planes)
    torch_report = {
        key: float(np.abs(ref_torch[key] - ours_torch[key]).max()) for key in OUTPUTS
    }
    torch_report["arrivals_max_abs"] = float(np.abs(ours_torch["arrivals"]).max())
    torch_report["wait_max_abs"] = float(np.abs(ours_torch["wait"]).max())
    torch_report["think_gain_logit_error"] = float(np.abs(ours_torch["think_gain"] - INITIAL_LOGIT).max())

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        export(out_dir, size, checkpoint_name=pt_path.name, path=onnx_path,
               fp32_path=tmp / "v9-exact.onnx", optimistic_blend=0.0)
        _convert_fp32(onnx_path, fp32_path)
        torch.save({"model": narrow.state_dict(), "size": "twin-s", "variant": narrow_variant},
                   tmp / "it13.pt")
        export(tmp, "twin-s", checkpoint_name="it13.pt", path=tmp / "it13.onnx",
               fp32_path=tmp / "it13-fp32.onnx")
        ref_onnx = _onnx_eval_outputs(tmp / "it13-fp32.onnx", narrow_inputs(planes))
        ours_onnx = _onnx_eval_outputs(tmp / "v9-exact.onnx", planes)

    onnx_report = {
        key: float(np.abs(ref_onnx[key] - ours_onnx[key]).max()) for key in OUTPUTS
    }
    onnx_report["arrivals_max_abs"] = float(np.abs(ours_onnx["arrivals"]).max())
    onnx_report["wait_max_abs"] = float(np.abs(ours_onnx["wait"]).max())
    onnx_report["think_gain_logit_error"] = float(np.abs(ours_onnx["think_gain"] - INITIAL_LOGIT).max())

    params = sum(p.numel() for p in v9_model.parameters())
    record = {
        "network": name,
        "size": size,
        "variant": v9_variant,
        "parameters": int(params),
        "embedded_from": {"path": str(checkpoint), "sha256": sha256(checkpoint)},
        "positions": positions,
        "seed": seed,
        "parity": {"torch": torch_report, "onnx_fp32": onnx_report},
        "files": {path.name: sha256(path) for path in (pt_path, onnx_path, fp32_path)},
    }
    (models_dir / f"{name}.json").write_text(json.dumps(record, indent=1) + "\n")

    worst_torch = max(torch_report[k] for k in OUTPUTS)
    worst_onnx = max(onnx_report[k] for k in OUTPUTS)
    if not (worst_torch <= TORCH_TOLERANCE
            and worst_onnx <= ONNX_TOLERANCE
            and torch_report["arrivals_max_abs"] == 0.0
            and torch_report["wait_max_abs"] == 0.0
            and torch_report["think_gain_logit_error"] <= 1e-6
            and onnx_report["think_gain_logit_error"] <= LOGIT_TOLERANCE):
        raise RuntimeError(f"v9 embedded network failed parity check: {record['parity']}")
    return record
