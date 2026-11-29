"""Strength plan extras for rl-loop (talisman docs/strength_plan_2026-11-28.md ranks 5, 6, 7 and the seed-only null
arm; contracts in talisman docs/time_strength_runs.md section 8). All off by default: without them the trainer
command, the train marker and every file are as before.

  --search-q-blend LAMBDA   rank 5: distill-train --search-q-blend (WDL target of policy-carrying search rows =
                            (1 - LAMBDA) outcome + LAMBDA root-Q WDL). Refused when the search balance plan
                            passes its own --search-q-blend in the same iteration.
  --surprise-weight S       rank 6: distill-train --surprise-weight (policy surprise weighting, prior = the
                            iteration's starting checkpoint, i.e. the generator).
  --opp-reply-head          rank 7: distill-train --opp-reply-head [--opp-reply-weight W] (training-only head;
                            the exported network is unchanged).
  --train-seed S            null arm: distill-train --seed S instead of the iteration number, so a retrain that
                            differs only in seed is one flag.
  --human-data DIR..        rank 10: distill-train --human-data DIR.. --human-weight W [--human-fraction F]
                            (BPGN chunks, hivemind.data.bpgn, as a supervised mix-in; their pass is out of the loss).
  --selfplay-engine-args S  ranks 2 and 9 in any run (league, pace included): engine selfplay flags added to every
                            self-play segment but validation, from an allowlist (SELFPLAY_ALLOWED: the playout cap's
                            --deep-*/--fast-*/--cap-seed-salt, rank 9's --forced-playouts-*/--policy-target-pruning);
                            refused with --search-balance (its plan sets the cap) and --think-labels (the labels'
                            reanalyse would replay the games without them). Recorded in each segment's marker.

rl-loop hooks: add_arguments, validate, trainer_args, active, train_seed. Standard library only, like
hivemind.time_strength.
"""
import shlex
from pathlib import Path

# Engine selfplay flags --selfplay-engine-args may pass (each takes one value).
SELFPLAY_ALLOWED = ("--deep-fraction", "--deep-multiplier", "--fast-nodes", "--fast-policy-mask", "--fast-dirichlet",
                    "--deep-dirichlet", "--cap-seed-salt", "--forced-playouts-k", "--forced-playouts-edges",
                    "--policy-target-pruning")


def add_arguments(parser):
    group = parser.add_argument_group("strength plan extras (talisman docs/time_strength_runs.md section 8)")
    group.add_argument("--search-q-blend", type=float, default=0.0, metavar="LAMBDA",
                       help="distill-train --search-q-blend (strength plan rank 5). 0 (default): off")
    group.add_argument("--surprise-weight", type=float, default=0.0, metavar="S",
                       help="distill-train --surprise-weight (rank 6): search rows with a policy weighted by "
                            "(1 - S) + S * KL(target || generator prior) / batch mean. 0 (default): off")
    group.add_argument("--opp-reply-head", action="store_true",
                       help="distill-train --opp-reply-head (rank 7): train a training-only opponent-reply head "
                            "(loss weight 0.15 unless --opp-reply-weight); the exported network is unchanged")
    group.add_argument("--opp-reply-weight", type=float, default=None,
                       help="distill-train --opp-reply-weight (needs --opp-reply-head)")
    group.add_argument("--human-data", nargs="+", type=Path, default=[],
                       help="distill-train --human-data (rank 10): BPGN chunk files or directories mixed into "
                            "every batch; needs --human-weight > 0")
    group.add_argument("--human-weight", type=float, default=0.0,
                       help="distill-train --human-weight (needs --human-data)")
    group.add_argument("--human-fraction", type=float, default=None,
                       help="distill-train --human-fraction (default the trainer's 0.125; needs --human-data)")
    group.add_argument("--selfplay-engine-args", default="", metavar="ARGS",
                       help="Engine selfplay flags for every non-validation segment (ranks 2 and 9), e.g. "
                            "'--forced-playouts-k 2 --policy-target-pruning true'; only "
                            + ", ".join(SELFPLAY_ALLOWED))
    group.add_argument("--train-seed", type=int, default=None,
                       help="The trainer's --seed (default: the iteration number, as before); a seed-only null "
                            "arm is the same run with another value")


def validate(args, parser):
    blend = getattr(args, "search_q_blend", 0.0)
    surprise = getattr(args, "surprise_weight", 0.0)
    opp = getattr(args, "opp_reply_head", False)
    if not 0 <= blend <= 1:
        parser.error("--search-q-blend must be in [0, 1]")
    if not 0 <= surprise <= 1:
        parser.error("--surprise-weight must be in [0, 1]")
    weight = getattr(args, "opp_reply_weight", None)
    if weight is not None and (not opp or weight < 0):
        parser.error("--opp-reply-weight needs --opp-reply-head and must be >= 0")
    if (opp or surprise) and getattr(args, "train_heads", "all") == "time":
        parser.error("--opp-reply-head and --surprise-weight train the trunk and policy: not with --train-heads time")
    raw = getattr(args, "selfplay_engine_args", "") or ""
    if raw:
        try:
            words = shlex.split(raw)
        except ValueError as error:
            parser.error(f"--selfplay-engine-args: {error}")
        if len(words) % 2:
            parser.error("--selfplay-engine-args: every flag takes one value")
        bad = [w for w in words[::2] if w not in SELFPLAY_ALLOWED]
        if bad:
            parser.error(f"--selfplay-engine-args: {', '.join(bad)} not allowed (only {', '.join(SELFPLAY_ALLOWED)})")
        if len(set(words[::2])) != len(words[::2]):
            parser.error("--selfplay-engine-args: a flag given twice")
        if getattr(args, "search_balance", False):
            parser.error("--selfplay-engine-args: not with --search-balance (its plan sets the playout cap)")
        if getattr(args, "think_labels", False):
            parser.error("--selfplay-engine-args: not with --think-labels (the labels' reanalyse would replay the "
                         "games without them)")
    human = getattr(args, "human_data", []) or []
    if bool(human) != (getattr(args, "human_weight", 0.0) > 0):
        parser.error("--human-data and --human-weight > 0 go together")
    if getattr(args, "human_fraction", None) is not None and (not human or not 0 < args.human_fraction <= 1):
        parser.error("--human-fraction needs --human-data and must be in (0, 1]")
    if human:
        if getattr(args, "train_heads", "all") == "time":
            parser.error("--human-data trains the policy: not with --train-heads time")
        args.human_data = [Path(p).expanduser().resolve() for p in human]
        missing = [str(p) for p in args.human_data if not p.exists()]
        if missing:
            parser.error(f"--human-data: not found: {', '.join(missing)}")


def trainer_args(args):
    """distill-train args, [] when every flag is at its default (--train-seed is not one: see train_seed)."""
    extra = []
    blend = getattr(args, "search_q_blend", 0.0)
    if blend:
        extra += ["--search-q-blend", str(blend)]
    surprise = getattr(args, "surprise_weight", 0.0)
    if surprise:
        extra += ["--surprise-weight", str(surprise)]
    if getattr(args, "opp_reply_head", False):
        extra += ["--opp-reply-head"]
        weight = getattr(args, "opp_reply_weight", None)
        if weight is not None:
            extra += ["--opp-reply-weight", str(weight)]
    human = getattr(args, "human_data", []) or []
    if human:
        extra += ["--human-data", *[str(p) for p in human], "--human-weight", str(args.human_weight)]
        if getattr(args, "human_fraction", None) is not None:
            extra += ["--human-fraction", str(args.human_fraction)]
    return extra


def selfplay_args(args):
    """--selfplay-engine-args as a list ([] off)."""
    raw = getattr(args, "selfplay_engine_args", "") or ""
    return shlex.split(raw) if raw else []


def train_seed(args, iteration):
    """The trainer's --seed: --train-seed when given, else the iteration number (today's)."""
    seed = getattr(args, "train_seed", None)
    return iteration if seed is None else seed


def active(args):
    return bool(trainer_args(args)) or getattr(args, "train_seed", None) is not None
