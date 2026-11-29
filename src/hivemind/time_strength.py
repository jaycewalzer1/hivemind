"""Time / strength runs (talisman docs/time_strength_runs.md): rl-loop's flags for the trainer modes, the wait
head and the KL anchor, and a tool that adds the new heads to a checkpoint.

  strength1: --train-heads strength (trunk, policy, value train; policy loss over non-pass actions only).
  time1:     --train-heads time --wait-head [--think-labels --think-timing] (only the wait and think_gain heads
             train; the trunk is frozen).

rl-loop hooks (all off by default; the trainer command is unchanged without them): add_arguments, validate,
trainer_args. Standard library only at import, like hivemind.exploit.

  python -m hivemind.time_strength add-heads --checkpoint X.pt --out DIR [--wait] [--think] [--think-timing]
      X with fresh heads: DIR/<X>-heads.pt and DIR/<X>-heads.onnx (exported like distill-train's networks),
      checked against X: every other output equal (PyTorch exactly, ONNX within fp16 rounding), wait = 0
      everywhere, think_gain = -ln 2 everywhere. Writes DIR/<X>-heads.json and prints it as one line.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

TRAIN_HEADS = ("all", "strength", "time")
DEFAULT_WAIT_WEIGHT = 1.0


def add_arguments(parser):
    group = parser.add_argument_group("time / strength runs (talisman docs/time_strength_runs.md)")
    group.add_argument("--train-heads", choices=TRAIN_HEADS, default="all",
                       help="distill-train --train-heads: all (default, as before), strength (trunk, policy, "
                            "value; policy loss over non-pass actions), time (only the wait and think_gain heads)")
    group.add_argument("--wait-head", action="store_true",
                       help="Train with a wait head: the trainer adds a fresh one (offsets 0, no change) to the "
                            "iteration's starting checkpoint when it has none")
    group.add_argument("--wait-weight", type=float, default=None,
                       help=f"Trainer weight of the wait term (default {DEFAULT_WAIT_WEIGHT}; needs --wait-head)")
    group.add_argument("--think-timing", action="store_true",
                       help="The think_gain head reads the timing planes too (distill-train --think-timing; "
                            "needs --think-labels)")
    group.add_argument("--kl-anchor-weight", type=float, default=0.0,
                       help="distill-train --kl-anchor-weight: W * KL(pi_theta || pi_it13) per batch (strength "
                            "plan rank 3). 0 (default): off")
    group.add_argument("--kl-anchor-model", type=Path, default=None,
                       help="The anchor's training checkpoint (default: the lineage's it13, "
                            "hivemind.network.DESTINATIONS['clock-it13-checkpoint'])")
    group.add_argument("--pass-anchor-weight", type=float, default=0.0, metavar="W",
                       help="distill-train --pass-anchor-weight (needs --train-heads strength): hold each board's "
                            "pass-vs-move split at --pass-anchor-model's (default: the iteration's starting "
                            "checkpoint). 0 (default): off")
    group.add_argument("--pass-anchor-model", type=Path, default=None,
                       help="distill-train --pass-anchor-model (needs --pass-anchor-weight > 0)")
    group.add_argument("--non-pass-mass-weight", action="store_true",
                       help="distill-train --non-pass-mass-weight (needs --train-heads strength): policy rows "
                            "weighted by their target's non-pass share")


def default_anchor():
    from hivemind.network import DESTINATIONS
    return DESTINATIONS["clock-it13-checkpoint"]


def validate(args, parser):
    mode = getattr(args, "train_heads", "all")
    wait = getattr(args, "wait_head", False)
    think_labels = getattr(args, "think_labels", False)
    weight = getattr(args, "kl_anchor_weight", 0.0)
    if getattr(args, "wait_weight", None) is not None:
        if not wait:
            parser.error("--wait-weight needs --wait-head")
        if args.wait_weight < 0:
            parser.error("--wait-weight must be >= 0")
    if getattr(args, "think_timing", False) and not think_labels:
        parser.error("--think-timing needs --think-labels (the think_gain head trains only on its labels)")
    if mode == "time" and not (wait or think_labels):
        parser.error("--train-heads time trains only the wait and think_gain heads: give --wait-head or "
                     "--think-labels")
    if mode == "strength" and (think_labels or getattr(args, "think_policy", False)):
        parser.error("--train-heads strength freezes the think_gain head and plays with the think policy off: "
                     "not with --think-labels or --think-policy")
    if weight < 0:
        parser.error("--kl-anchor-weight must be >= 0")
    if getattr(args, "kl_anchor_model", None) is not None and not weight:
        parser.error("--kl-anchor-model needs --kl-anchor-weight > 0")
    if weight and mode == "time":
        parser.error("--kl-anchor-weight trains the policy: not with --train-heads time")
    pass_weight = getattr(args, "pass_anchor_weight", 0.0)
    if pass_weight < 0:
        parser.error("--pass-anchor-weight must be >= 0")
    if getattr(args, "pass_anchor_model", None) is not None:
        if not pass_weight:
            parser.error("--pass-anchor-model needs --pass-anchor-weight > 0")
        args.pass_anchor_model = Path(args.pass_anchor_model).expanduser().resolve()
        if not args.pass_anchor_model.is_file():
            parser.error(f"--pass-anchor-model: no checkpoint at {args.pass_anchor_model}")
    if (pass_weight or getattr(args, "non_pass_mass_weight", False)) and mode != "strength":
        parser.error("--pass-anchor-weight and --non-pass-mass-weight go with --train-heads strength")
    if weight:
        anchor = Path(args.kl_anchor_model or default_anchor()).expanduser().resolve()
        if not anchor.is_file():
            parser.error(f"--kl-anchor-weight: no anchor checkpoint at {anchor} (give --kl-anchor-model)")
        args.kl_anchor_model = anchor


def active(args):
    return bool(trainer_args(args))


def trainer_args(args):
    """distill-train args, [] when every flag is at its default."""
    extra = []
    mode = getattr(args, "train_heads", "all")
    if mode != "all":
        extra += ["--train-heads", mode]
    if getattr(args, "wait_head", False):
        extra += ["--wait-head"]
        if getattr(args, "wait_weight", None) is not None:
            extra += ["--wait-weight", str(args.wait_weight)]
    if getattr(args, "think_timing", False):
        extra += ["--think-timing"]
    weight = getattr(args, "kl_anchor_weight", 0.0)
    if weight:
        extra += ["--kl-anchor-weight", str(weight)]
        model = getattr(args, "kl_anchor_model", None)
        if model is not None:
            extra += ["--kl-anchor-model", str(model)]
    pass_weight = getattr(args, "pass_anchor_weight", 0.0)
    if pass_weight:
        extra += ["--pass-anchor-weight", str(pass_weight)]
        if getattr(args, "pass_anchor_model", None) is not None:
            extra += ["--pass-anchor-model", str(args.pass_anchor_model)]
    if getattr(args, "non_pass_mass_weight", False):
        extra += ["--non-pass-mass-weight"]
    return extra


# ---------------------------------------------------------------- add-heads

PARITY_OUTPUTS = ("value", "pi_a", "pi_b", "wdl_out", "moves_left")
ONNX_TOLERANCE = 1e-4
LOGIT_TOLERANCE = 1e-3


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _torch_outputs(model, planes):
    import torch

    from hivemind.architectures.twin_board import extra_outputs
    with torch.no_grad():
        outputs = model(planes)
    value, (pi_a, pi_b), _, wdl, plys = outputs[:5]
    named = {**dict(zip(PARITY_OUTPUTS, (value, pi_a, pi_b, wdl, plys))), **extra_outputs(model, outputs)}
    return {name: tensor.numpy() for name, tensor in named.items()}


def _onnx_outputs(path, planes):
    import onnxruntime as ort
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = [output.name for output in session.get_outputs()]
    return dict(zip(names, session.run(None, {"data": planes.numpy()})))


def _max_differences(reference, ours):
    import numpy as np
    report = {}
    for name in reference:
        if name in ("think_gain", "wait") or name not in ours:
            continue
        a, b = reference[name].astype(np.float64), ours[name].astype(np.float64)
        finite = np.isfinite(a)
        report[name] = (float(np.abs(a[finite] - b[finite]).max(initial=0.0))
                        if np.array_equal(finite, np.isfinite(b)) else math.inf)
    return report


def add_heads(checkpoint, out, wait=True, think=False, think_timing=False, positions=64, seed=0):
    """A copy of a twin-board checkpoint with fresh heads (module docstring), exported and parity checked.
    Returns the record (also written next to the ONNX); raises when parity fails."""
    import tempfile

    import numpy as np
    import torch

    from hivemind.architectures.twin_board import load_twin_board_checkpoint
    from hivemind.constants import NUM_WIDE_CHANNELS_PER_BOARD
    from hivemind.distill.train import export
    from hivemind.think import INITIAL_LOGIT
    from hivemind.wide import narrow_inputs, parity_inputs

    checkpoint, out = Path(checkpoint), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source = torch.load(checkpoint, map_location="cpu")
    plain, size, plain_variant = load_twin_board_checkpoint(source)
    torch.manual_seed(seed)  # the new heads' hidden layers
    options = {"wait_head": True} if wait else {}
    if think:
        options["think_gain"] = True
    if think_timing:
        options["think_gain_timing"] = True
    headed, _, headed_variant = load_twin_board_checkpoint(source, **options)
    plain.eval()
    headed.eval()
    stem = f"{checkpoint.stem}-heads"
    pt, onnx_path = out / f"{stem}.pt", out / f"{stem}.onnx"
    torch.save({"model": headed.state_dict(), "size": size, "variant": headed_variant,
                "headed_from": {"path": str(checkpoint), "sha256": sha256(checkpoint)}}, pt)
    planes = parity_inputs(positions, seed)
    if headed.planes_per_board != NUM_WIDE_CHANNELS_PER_BOARD:
        planes = narrow_inputs(planes)

    def check(outputs):
        part = {}
        if "wait" in outputs:
            part["wait_max_abs"] = float(np.abs(outputs["wait"]).max())
            part["wait_shape"] = list(outputs["wait"].shape)
        if "think_gain" in outputs:
            part["think_gain_logit_error"] = float(np.abs(outputs["think_gain"] - INITIAL_LOGIT).max())
        return part

    reference, ours = _torch_outputs(plain, planes), _torch_outputs(headed, planes)
    report = {"torch": {**_max_differences(reference, ours), **check(ours)}}
    if "think_gain" in reference:
        report["torch"]["think_gain"] = float(np.abs(reference["think_gain"] - ours["think_gain"]).max())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        export(out, size, checkpoint_name=pt.name, path=onnx_path)
        torch.save({"model": plain.state_dict(), "size": size, "variant": plain_variant}, tmp / "plain.pt")
        export(tmp, size, checkpoint_name="plain.pt", path=tmp / "plain.onnx")
        reference, ours = _onnx_outputs(tmp / "plain.onnx", planes), _onnx_outputs(onnx_path, planes)
        names = [o for o in ours]
    report["onnx"] = {**_max_differences(reference, ours), **check(ours), "outputs": names}
    record = {"network": stem, "headed_from": {"path": str(checkpoint), "sha256": sha256(checkpoint)},
              "size": size, "variant": headed_variant, "positions": positions, "seed": seed,
              "parity": report, "files": {path.name: sha256(path) for path in (pt, onnx_path)}}
    (out / f"{stem}.json").write_text(json.dumps(record, indent=1) + "\n")
    torch_part, onnx_part = report["torch"], report["onnx"]
    worst_torch = max(v for k, v in torch_part.items() if k in PARITY_OUTPUTS or k in ("arrivals", "think_gain"))
    worst_onnx = max(v for k, v in onnx_part.items() if k in PARITY_OUTPUTS or k == "arrivals")
    ok = worst_torch <= 0.0 and worst_onnx <= ONNX_TOLERANCE
    if wait:
        ok = ok and torch_part["wait_max_abs"] == 0 and onnx_part.get("wait_max_abs") == 0 \
            and onnx_part["wait_shape"] == [positions, 2]
    if "think_gain_logit_error" in torch_part and "think_gain" not in torch_part:
        ok = ok and torch_part["think_gain_logit_error"] <= 1e-6 \
            and onnx_part.get("think_gain_logit_error", math.inf) <= LOGIT_TOLERANCE
    if not ok:
        raise RuntimeError(f"headed network fails parity: {report}")
    return record


def parser():
    top = argparse.ArgumentParser(prog="python -m hivemind.time_strength", description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = top.add_subparsers(dest="command", required=True)
    a = sub.add_parser("add-heads", help="A checkpoint with fresh wait / think_gain heads, exported and checked")
    a.add_argument("--checkpoint", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--wait", action="store_true", help="Add a wait head")
    a.add_argument("--think", action="store_true", help="Add a think_gain head (if missing)")
    a.add_argument("--think-timing", action="store_true", help="The think_gain head reads the timing planes")
    a.add_argument("--positions", type=int, default=64)
    a.add_argument("--seed", type=int, default=0)
    return top


def main(argv=None):
    args = parser().parse_args(sys.argv[1:] if argv is None else argv)
    if not (args.wait or args.think or args.think_timing):
        raise SystemExit("add-heads: give --wait, --think or --think-timing")
    record = add_heads(args.checkpoint, args.out, wait=args.wait, think=args.think, think_timing=args.think_timing,
                       positions=args.positions, seed=args.seed)
    print(json.dumps({"network": record["network"], "files": record["files"], "parity": record["parity"]}),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
