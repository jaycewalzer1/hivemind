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

rl-loop hooks: add_arguments, validate, trainer_args, active, train_seed. Standard library only, like
hivemind.time_strength.
"""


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
    return extra


def train_seed(args, iteration):
    """The trainer's --seed: --train-seed when given, else the iteration number (today's)."""
    seed = getattr(args, "train_seed", None)
    return iteration if seed is None else seed


def active(args):
    return bool(trainer_args(args)) or getattr(args, "train_seed", None) is not None
