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
  --final-material-head     rank 7's other half: distill-train --final-material-head [--final-material-weight W]
                            (training-only end-of-game material/pocket head; the exported network is unchanged).
  --match-engine-args S     rank 4 etc. in the candidate's matches: tournament --contender-/--baseline-<search option>
                            (TOURNAMENT_OPTIONS), checked against the match engine's --help, recorded in the marker.
  --record-prior            rank 6 with a stored prior: selfplay --record-prior true (non-validation segments);
                            with --surprise-weight the trainer gets --surprise-stored-prior.
  --train-seed S            null arm: distill-train --seed S instead of the iteration number, so a retrain that
                            differs only in seed is one flag.
  --human-data DIR..        rank 10: distill-train --human-data DIR.. --human-weight W [--human-fraction F]
                            (BPGN chunks, hivemind.data.bpgn, as a supervised mix-in; their pass is out of the loss).
  --selfplay-engine-args S  ranks 2 and 9 in any run (league, pace included): engine selfplay flags added to every
                            self-play segment but validation, from an allowlist (SELFPLAY_ALLOWED: the playout cap's
                            --deep-*/--fast-*/--cap-seed-salt, rank 9's --forced-playouts-*/--policy-target-pruning);
                            refused with --search-balance (its plan sets the cap) and --think-labels (the labels'
                            reanalyse would replay the games without them). Recorded in each segment's marker.
                            Also the engine's search options (SEARCH_OPTIONS: cpuct, FPU, policy temperature,
                            variance-scaled cpuct, enhanced checks, root epsilon-greedy).

rl-loop hooks: add_arguments, validate, trainer_args, active, train_seed. Standard library only, like
hivemind.time_strength.
"""
import itertools
import re
import shlex
from pathlib import Path

# Engine search options (strength plan ranks 4, 11, 12; the engine's tools/search_knobs.h, SearchKnobScope::SELFPLAY):
# selfplay (and reanalyse) take them as --<name> <value>, plain numbers or true/false, unset = as before.
SEARCH_OPTIONS = ("--cpuct-init", "--cpuct-base", "--fpu-reduction", "--dynamic-fpu", "--policy-temperature",
                  "--variance-scaled-cpuct", "--variance-cpuct-scale", "--enhanced-checks",
                  "--enhanced-checks-first-visit", "--root-epsilon-greedy")
# Engine selfplay flags --selfplay-engine-args may pass (each takes one value).
SELFPLAY_ALLOWED = ("--deep-fraction", "--deep-multiplier", "--fast-nodes", "--fast-policy-mask", "--fast-dirichlet",
                    "--deep-dirichlet", "--cap-seed-salt", "--forced-playouts-k", "--forced-playouts-edges",
                    "--policy-target-pruning") + SEARCH_OPTIONS
# The tournament's per-side search options (SearchKnobScope::TOURNAMENT plus the tournament's own cpuct-init,
# fpu-reduction and policy-temperature): --match-engine-args passes --contender-<name> / --baseline-<name>.
TOURNAMENT_OPTIONS = ("cpuct-init", "fpu-reduction", "policy-temperature", "cpuct-base", "dynamic-fpu",
                      "variance-scaled-cpuct", "variance-cpuct-scale", "enhanced-checks", "enhanced-checks-first-visit",
                      "root-epsilon-greedy", "wait-head", "forced-playouts-k", "forced-playouts-edges", "draw-contempt",
                      "mate-probe", "frozen-race", "conditional-mate-probe", "certify-selected-move",
                      "internal-mate-probe", "gumbel-root-search", "root-gumbel-pool-size",
                      "root-gumbel-initial-candidates", "root-gumbel-replenishment", "root-gumbel-value-scale",
                      "root-gumbel-max-round-visits", "smart-pruning-permille")
MATCH_ALLOWED = tuple(f"--{side}-{name}" for side in ("contender", "baseline") for name in TOURNAMENT_OPTIONS)


def help_flags(text):
    """Every flag an engine --help lists, brace forms expanded (`--{contender,baseline}-{a,b}` -> four flags, a
    brace list may run over lines). Matched whole, so --enhanced-checks is not taken from
    --enhanced-checks-first-visit."""
    text = re.sub(r",\s*\n\s*", ",", text)
    flags = set()
    for token in re.findall(r"--(?:[A-Za-z0-9_-]|\{[A-Za-z0-9_,-]+\})+", text):
        parts = re.split(r"(\{[^}]*\})", token)
        choices = [p[1:-1].split(",") if p.startswith("{") else [p] for p in parts if p]
        flags.update("".join(c) for c in itertools.product(*choices))
    return flags


def engine_lacks(help_text, flags):
    """The flags (every other word of an args list) the engine's --help does not list."""
    listed = help_flags(help_text)
    return [flag for flag in flags[::2] if flag not in listed]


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
    group.add_argument("--final-material-head", action="store_true",
                       help="distill-train --final-material-head (rank 7's other half): train a training-only "
                            "end-of-game material/pocket head (loss weight 0.1 unless --final-material-weight); the "
                            "exported network is unchanged")
    group.add_argument("--final-material-weight", type=float, default=None,
                       help="distill-train --final-material-weight (needs --final-material-head)")
    group.add_argument("--optimistic-policy-head", action="store_true",
                       help="distill-train --optimistic-policy-head (v9 KataGo optimistic policy)")
    group.add_argument("--optimistic-policy-weight", type=float, default=None,
                       help="distill-train --optimistic-policy-weight (needs --optimistic-policy-head)")
    group.add_argument("--optimistic-blend", type=float, default=0.0,
                       help="distill-train --optimistic-blend (0 = off; >0 blends optimistic policy into pi_a/pi_b at export)")
    group.add_argument("--think-forward-extras", action="store_true",
                       help="Allow --selfplay-engine-args and --record-prior with --think-labels, forwarding "
                            "reanalyse-compatible selfplay search flags to hivemind.think labels")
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
    group.add_argument("--match-engine-args", default="", metavar="ARGS",
                       help="Engine tournament flags for the candidate's matches (vs it0 / the generator, the "
                            "sequential gate; not the search balance mini-gate), e.g. '--contender-cpuct-base 19652 "
                            "--contender-gumbel-root-search true'; only --contender-/--baseline- with one of "
                            + ", ".join(TOURNAMENT_OPTIONS) + ". Checked against the match engine's --help")
    group.add_argument("--record-prior", action="store_true",
                       help="Self-play --record-prior true on every non-validation segment (HDST records keep the "
                            "root's network prior); with --surprise-weight the trainer weights by it "
                            "(distill-train --surprise-stored-prior) and recomputes only for records without one")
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
    material = getattr(args, "final_material_head", False)
    material_weight = getattr(args, "final_material_weight", None)
    if material_weight is not None and (not material or material_weight < 0):
        parser.error("--final-material-weight needs --final-material-head and must be >= 0")
    if material and getattr(args, "train_heads", "all") == "time":
        parser.error("--final-material-head trains the trunk: not with --train-heads time")
    opt_head = getattr(args, "optimistic_policy_head", False)
    opt_weight = getattr(args, "optimistic_policy_weight", None)
    opt_blend = getattr(args, "optimistic_blend", 0.0)
    if opt_weight is not None and (not opt_head or opt_weight < 0):
        parser.error("--optimistic-policy-weight needs --optimistic-policy-head and must be >= 0")
    if not 0.0 <= opt_blend <= 1.0:
        parser.error("--optimistic-blend must be in [0, 1]")
    if opt_blend > 0 and not opt_head:
        parser.error("--optimistic-blend > 0 needs --optimistic-policy-head")
    if opt_head and getattr(args, "train_heads", "all") == "time":
        parser.error("--optimistic-policy-head trains the trunk: not with --train-heads time")
    forward_think = getattr(args, "think_forward_extras", False)
    raw = getattr(args, "selfplay_engine_args", "") or ""
    if raw:
        _check_words(parser, "--selfplay-engine-args", raw, SELFPLAY_ALLOWED)
        if getattr(args, "search_balance", False):
            parser.error("--selfplay-engine-args: not with --search-balance (its plan sets the playout cap)")
        if getattr(args, "think_labels", False) and not forward_think:
            parser.error("--selfplay-engine-args: not with --think-labels (the labels' reanalyse would replay the "
                         "games without them)")
    match = getattr(args, "match_engine_args", "") or ""
    if match:
        _check_words(parser, "--match-engine-args", match, MATCH_ALLOWED)
    if getattr(args, "record_prior", False):
        if getattr(args, "search_balance", False):
            parser.error("--record-prior: not with --search-balance (its plan sets the self-play flags)")
        if getattr(args, "think_labels", False) and not forward_think:
            parser.error("--record-prior: not with --think-labels (the labels' reanalyse would rewrite the records "
                         "without the prior)")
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


def _check_words(parser, name, raw, allowed):
    try:
        words = shlex.split(raw)
    except ValueError as error:
        parser.error(f"{name}: {error}")
    if len(words) % 2:
        parser.error(f"{name}: every flag takes one value")
    bad = [w for w in words[::2] if w not in allowed]
    if bad:
        parser.error(f"{name}: {', '.join(bad)} not allowed (only {', '.join(allowed)})")
    if len(set(words[::2])) != len(words[::2]):
        parser.error(f"{name}: a flag given twice")
    values = [v for v in words[1::2] if v.startswith("--")]
    if values:
        parser.error(f"{name}: {values[0]} is a value? every flag takes one value")
    return words


def trainer_args(args):
    """distill-train args, [] when every flag is at its default (--train-seed is not one: see train_seed)."""
    extra = []
    blend = getattr(args, "search_q_blend", 0.0)
    if blend:
        extra += ["--search-q-blend", str(blend)]
    surprise = getattr(args, "surprise_weight", 0.0)
    if surprise:
        extra += ["--surprise-weight", str(surprise)]
        if getattr(args, "record_prior", False):
            extra += ["--surprise-stored-prior"]
    if getattr(args, "opp_reply_head", False):
        extra += ["--opp-reply-head"]
        weight = getattr(args, "opp_reply_weight", None)
        if weight is not None:
            extra += ["--opp-reply-weight", str(weight)]
    if getattr(args, "final_material_head", False):
        extra += ["--final-material-head"]
        weight = getattr(args, "final_material_weight", None)
        if weight is not None:
            extra += ["--final-material-weight", str(weight)]
    if getattr(args, "optimistic_policy_head", False):
        extra += ["--optimistic-policy-head"]
        weight = getattr(args, "optimistic_policy_weight", None)
        if weight is not None:
            extra += ["--optimistic-policy-weight", str(weight)]
        blend = getattr(args, "optimistic_blend", 0.0)
        if blend > 0.0:
            extra += ["--optimistic-blend", str(blend)]
    human = getattr(args, "human_data", []) or []
    if human:
        extra += ["--human-data", *[str(p) for p in human], "--human-weight", str(args.human_weight)]
        if getattr(args, "human_fraction", None) is not None:
            extra += ["--human-fraction", str(args.human_fraction)]
    return extra


def selfplay_args(args):
    """--selfplay-engine-args as a list, then --record-prior's flag ([] off)."""
    raw = getattr(args, "selfplay_engine_args", "") or ""
    out = shlex.split(raw) if raw else []
    if getattr(args, "record_prior", False):
        out += ["--record-prior", "true"]
    return out


def match_args(args):
    """--match-engine-args as a list ([] off)."""
    raw = getattr(args, "match_engine_args", "") or ""
    return shlex.split(raw) if raw else []


def train_seed(args, iteration):
    """The trainer's --seed: --train-seed when given, else the iteration number (today's)."""
    seed = getattr(args, "train_seed", None)
    return iteration if seed is None else seed


def active(args):
    return bool(trainer_args(args)) or getattr(args, "train_seed", None) is not None
