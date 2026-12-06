"""The real-clock two-score gate (talisman docs/custom_engine_spec_v7_league.md section 3).

rl-loop --gate2 promotes a candidate only if neither of two real-clock scores drops against the incumbent's. Both
networks play two arms of arena games against stock upstream-it13 on PACE (talisman cluster/gate2_match.sh, one net
dir RUN_ROOT/gate2/nets/<sha16>/ per network): `equal` (our wave 2 contender at clock_k 110, no think head) and
`free` (clock_k 160 with the think head). Every network plays the same openings in the same colours, pair by pair, so
the two networks are compared paired: per arm, over the colour-swapped pairs both finished, d = mean(x - y) of the
candidate's and the incumbent's pair scores, SE = sd(x - y) / sqrt(n).

  drop(arm)      d < -margin and d + 1.645 SE < 0 (one-sided 95%: clearly worse by more than noise-level margin)
  complete(arm)  at least min_pairs shared pairs
  promote        both arms complete, neither drops, and d_equal + d_free >= 0           (rule sum, the default)

The sum lets the free arm (time management) carry a candidate whose equal-pace score fell (league1 it2: equal d
-0.015 SE 0.031, free d +0.019 SE 0.009, sum +0.004: promoted). Two opt-in rules (rl-loop --gate2-rule, decide
--rule) decide on the equal arm and let the free arm only block; a third, time_first (talisman
docs/time_strength_runs.md, the time-only run), decides on the free arm and lets the equal arm only block; see decide.

Standard library only. Command line:
  python -m hivemind.gate2 wave2-json [rl-loop wave 2 flags]   the contender's engine options (wave2.json)
  python -m hivemind.gate2 decide CAND_DIR INC_DIR [--rule R]   the decision as JSON"""

import argparse
import json
import math
from pathlib import Path
import sys

ARMS = ("equal", "free")
DROP_MARGIN = 0.02
MIN_PAIRS = 150
Z_ONE_SIDED = 1.645
# The promotion rules (decide); sum is spec v7's and the default.
RULES = ("sum", "equal_first", "sprt", "time_first", "dual")
DUAL_ARM_FLOOR = 0.01
EQUAL_ARM, FREE_ARM = "equal", "free"
DEFAULT_MIN_GAIN = 0.0
DEFAULT_PROMOTE_Z = 0.0
SPRT_ELO0 = 0.0
SPRT_ELO1 = 10.0
SPRT_ALPHA = 0.05
SPRT_BETA = 0.05
# fishtest's regularization (LLRcalc.regularize): every outcome of the support counts at least this much, so the
# constrained maximum-likelihood distributions exist whatever was observed.
SPRT_EPS = 1e-3
# The paired outcome z = (1 + x - y) / 2 of a pair played by both networks: pair scores x, y are multiples of 1/4, so z
# is a multiple of 1/8 in [0, 1] (nine outcomes; fishtest's pentanomial is the five multiples of 1/4).
PAIRED_SUPPORT = tuple(i / 8 for i in range(9))


def read_pairs(net_dir, arm):
    """{(part, pair_index): pair score} of one arm of a net dir, from its merged <arm>/pairs.tsv (columns part,
    pair_index, opening_id, contender_team, score_pair, game_ids); {} before the arm is merged. A pair score is the
    mean of the pair's two game scores: 0, 0.5 or 1 (0.25, 0.75 with a draw)."""
    path = Path(net_dir) / arm / "pairs.tsv"
    if not path.is_file():
        return {}
    pairs = {}
    lines = path.read_text().splitlines()
    header = lines[0].split("\t") if lines else []
    for line in lines[1:]:
        if not line.strip():
            continue
        row = dict(zip(header, line.split("\t")))
        pairs[(int(row["part"]), int(row["pair_index"]))] = float(row["score_pair"])
    return pairs


def compare(cand, inc, margin=DROP_MARGIN, min_pairs=MIN_PAIRS):
    """One arm: the candidate's pair scores `cand` against the incumbent's `inc`, over the pairs both have."""
    shared = sorted(set(cand) & set(inc))
    n = len(shared)
    diffs = [cand[k] - inc[k] for k in shared]
    d = sum(diffs) / n if n else None
    se = (math.sqrt(sum((x - d) ** 2 for x in diffs) / (n - 1) / n) if n >= 2 else None)
    drop = d is not None and d < -margin and (se is None or d + Z_ONE_SIDED * se < 0)
    return {"pairs": n, "d": d, "se": se, "drop": drop, "complete": n >= min_pairs}


def summary(net_dir, arms=ARMS):
    """{"sha16", arm: the arm's merged summary.json (or None)} of a net dir."""
    net_dir = Path(net_dir)
    out = {"sha16": net_dir.name}
    try:
        config = json.loads((net_dir / "config.json").read_text())
        out["label"] = config.get("label")
        out["sha16"] = str(config.get("sha256") or net_dir.name)[:16]
    except (OSError, ValueError):
        pass
    for arm in arms:
        try:
            out[arm] = json.loads((net_dir / arm / "summary.json").read_text())
        except (OSError, ValueError):
            out[arm] = None
    return out


def _fmt(x, spec="+.3f"):
    return "n/a" if x is None else format(x, spec)


# ---------------------------------------------------------------- the SPRT (rule sprt)

def logistic(elo):
    """The expected score of an Elo difference: 1 / (1 + 10^(-elo / 400))."""
    return 1 / (1 + 10 ** (-elo / 400))


def mle(pdf, s):
    """The maximum-likelihood distribution on pdf's support with expectation s, given the empirical distribution
    `pdf` [(value, probability)] (fishtest LLRcalc.MLE_expected): p_i / (1 + x (a_i - s)), x the root of
    sum p_i (a_i - s) / (1 + x (a_i - s)) = 0. That sum falls strictly in x between the poles -1 / (max a - s) and
    1 / (s - min a), so bisection finds the root to machine precision. Needs min a < s < max a and every p_i > 0."""
    lo_a = min(a for a, _ in pdf)
    hi_a = max(a for a, _ in pdf)
    if not lo_a < s < hi_a:
        raise ValueError(f"expectation {s} is not inside the support [{lo_a}, {hi_a}]")
    lo, hi = -1 / (hi_a - s), 1 / (s - lo_a)

    def f(x):
        return sum(p * (a - s) / (1 + x * (a - s)) for a, p in pdf)
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            break
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    x = (lo + hi) / 2
    return [(a, p / (1 + x * (a - s))) for a, p in pdf]


def llr_pdf(pdf, n, s0, s1):
    """The generalized log-likelihood ratio of expectation s1 against s0 for n observations with the empirical
    distribution `pdf`: n sum_i p_i log(p1_i / p0_i), p0 and p1 the mle distributions (fishtest LLRcalc.LLR_jumps
    summed; no approximation)."""
    p0, p1 = mle(pdf, s0), mle(pdf, s1)
    return n * sum(p * math.log(q1 / q0) for (_, p), (_, q0), (_, q1) in zip(pdf, p0, p1))


def llr(counts, elo0, elo1, support=PAIRED_SUPPORT, eps=SPRT_EPS):
    """The LLR of H1 (score logistic(elo1)) against H0 (logistic(elo0)) for `counts` {outcome: count} on `support`,
    each count raised to at least `eps` (fishtest regularize) and n their regularized sum (as fishtest)."""
    unknown = set(counts) - set(support)
    if unknown:
        raise ValueError(f"outcomes {sorted(unknown)} are not on the support {support}")
    regular = [max(counts.get(a, 0), eps) for a in support]
    n = sum(regular)
    return llr_pdf([(a, c / n) for a, c in zip(support, regular)], n, logistic(elo0), logistic(elo1))


def sprt_bounds(alpha=SPRT_ALPHA, beta=SPRT_BETA):
    """Wald's bounds: (log(beta / (1 - alpha)), log((1 - beta) / alpha))."""
    return math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)


def off_grid(diffs):
    """The pair differences that are not multiples of 1/4 (a pair score off 0, 0.25, ..., 1: not two finished games)."""
    return [d for d in diffs if abs(d * 4 - round(d * 4)) > 1e-9]


def paired_counts(diffs):
    """{z: count} of the paired outcomes z = (1 + d) / 2 of pair differences d (multiples of 1/4: z on 1/8 steps).
    Raises ValueError for a difference off that grid (off_grid) rather than move it to a neighbouring outcome."""
    bad = off_grid(diffs)
    if bad:
        raise ValueError(f"pair differences {sorted(set(bad))[:5]} are not multiples of 1/4")
    out = {}
    for d in diffs:
        z = round((1 + d) / 2 * 8) / 8
        out[z] = out.get(z, 0) + 1
    return out


def sprt(diffs, elo0=SPRT_ELO0, elo1=SPRT_ELO1, alpha=SPRT_ALPHA, beta=SPRT_BETA):
    """The SPRT on paired differences (candidate minus incumbent pair score): {"llr", "lower", "upper", "decision"
    (accept: H1, reject: H0, continue), "elo0", "elo1", "alpha", "beta", "pairs", "counts"}. The elos are of the
    paired outcome z, E z = 0.5 + d / 2: H1 elo1 10 is d = 2 logistic(10) - 1 = +0.029. Differences off the 1/4 grid
    are not tested: decision "invalid", llr 0, and "off_grid" their number (never a promotion)."""
    lower, upper = sprt_bounds(alpha, beta)
    bad = off_grid(diffs)
    if bad:
        return {"llr": 0.0, "lower": round(lower, 6), "upper": round(upper, 6), "decision": "invalid",
                "elo0": elo0, "elo1": elo1, "alpha": alpha, "beta": beta, "pairs": len(diffs), "counts": {},
                "off_grid": len(bad)}
    counts = paired_counts(diffs)
    value = llr(counts, elo0, elo1) if diffs else 0.0
    decision = "accept" if value >= upper else "reject" if value <= lower else "continue"
    return {"llr": round(value, 6), "lower": round(lower, 6), "upper": round(upper, 6), "decision": decision,
            "elo0": elo0, "elo1": elo1, "alpha": alpha, "beta": beta, "pairs": len(diffs),
            "counts": {format(z, ".3f"): c for z, c in sorted(counts.items())}}


# ---------------------------------------------------------------- the decision

def sides(cand_dir, inc_dir, arm):
    """Who has what of one arm: {"candidate_pairs", "incumbent_pairs", "missing" (networks whose arm is merged with
    0 pairs: all games errors or every part given up, final; gate2_match.sh never plays it again), "unmerged"
    (networks without the arm's pairs.tsv yet)}."""
    out = {"missing": [], "unmerged": []}
    for role, net_dir in (("candidate", cand_dir), ("incumbent", inc_dir)):
        pairs = read_pairs(net_dir, arm)
        out[f"{role}_pairs"] = len(pairs)
        if not (Path(net_dir) / arm / "pairs.tsv").is_file():
            out["unmerged"].append(role)
        elif not pairs:
            out["missing"].append(role)
    return out


def _decide_sum(result, arms, min_pairs):
    incomplete = [arm for arm in arms if not result[arm]["complete"]]
    drops = [arm for arm in arms if result[arm]["drop"]]
    each = ", ".join(f"{arm} d {_fmt(r['d'])} SE {_fmt(r['se'], '.3f')} over {r['pairs']} pairs"
                     for arm, r in result.items())
    if incomplete:
        promoted = False
        reason = ("incomplete: " + ", ".join(f"{arm} {result[arm]['pairs']} of {min_pairs} pairs"
                                             for arm in incomplete))
    elif drops:
        promoted = False
        reason = f"drop in {' and '.join(drops)}: {each}"
    else:
        total = sum(result[arm]["d"] for arm in arms)
        promoted = total >= 0
        reason = (f"{'promoted' if promoted else 'sum below 0'}: d sum {total:+.3f}; {each}")
    return promoted, reason


def _no_pairs(arm, r):
    """Why an arm with a network short of pairs cannot be compared, or None."""
    if r["missing"]:
        return (f"missing: {' and '.join(r['missing'])} {arm} merged with 0 pairs (final: gate2_match.sh does not "
                f"play a merged arm again; move <net>/{arm} aside to replay it)")
    if r["unmerged"]:
        return f"incomplete: {' and '.join(r['unmerged'])} {arm} not merged"
    return None


def _free_blocks(result, min_pairs=MIN_PAIRS):
    """The free arm under equal_first and sprt: (blocking reason or None, note or None). It can only block: when it
    drops, when it is not merged, or when the candidate cannot show its time policy: its own free arm has fewer
    than min_pairs pairs, or fewer than min_pairs of them are shared with an incumbent that has min_pairs. The
    incumbent's alone being short (NEW-2: a cached incumbent arm merged with 0 pairs made every later candidate
    "incomplete") is reported and does not block, since this arm never carries."""
    r = result.get(FREE_ARM)
    if r is None:
        return None, None
    if r["unmerged"]:
        return _no_pairs(FREE_ARM, r), None
    if "candidate" in r["missing"]:
        return _no_pairs(FREE_ARM, r), None
    if r["missing"]:
        return None, "free not compared (incumbent merged with 0 pairs; the free arm only blocks)"
    if r["drop"]:
        return "drop in free", None
    if not r["complete"]:
        if r["candidate_pairs"] < min_pairs:
            return f"incomplete: candidate free {r['candidate_pairs']} of {min_pairs} pairs", None
        if r["incumbent_pairs"] >= min_pairs:
            return f"incomplete: free {r['pairs']} of {min_pairs} pairs shared", None
        return None, (f"free short (incumbent {r['incumbent_pairs']} of {min_pairs} pairs, {r['pairs']} shared; "
                      "no drop; the free arm only blocks)")
    return None, None


def _time_first(result, min_pairs, min_gain, promote_z):
    """time_first's (detail, reason it does not promote or None, head of the reason): the free arm must gain, the
    equal arm must be complete and not drop."""
    free, equal = result[FREE_ARM], result[EQUAL_ARM]
    d, se = free["d"], free["se"]
    d_low = None if d is None else (d if not promote_z else (None if se is None else d - promote_z * se))
    detail = {"name": "time_first", "min_gain": min_gain, "promote_z": promote_z,
              "free_d_low": None if d_low is None else round(d_low, 6),
              "free_gain": d_low is not None and d_low >= min_gain,
              "equal_d": None if equal["d"] is None else round(equal["d"], 6),
              "equal_se": None if equal["se"] is None else round(equal["se"], 6),
              "equal_drop": bool(equal["drop"])}
    why = _no_pairs(FREE_ARM, free)
    if why is None and not free["complete"]:
        why = f"incomplete: free {free['pairs']} of {min_pairs} pairs"
    if why is None and free["drop"]:
        why = "drop in free"
    if why is None and not detail["free_gain"]:
        why = f"no free gain (d - {promote_z:g} SE {_fmt(d_low)} below {min_gain:g})"
    blocked = _no_pairs(EQUAL_ARM, equal)
    if blocked is None and not equal["complete"]:
        blocked = f"incomplete: equal {equal['pairs']} of {min_pairs} pairs"
    if blocked is None and equal["drop"]:
        blocked = "drop in equal"
    detail["equal"] = blocked or "no drop"
    if why is None:
        why = blocked
    head = (f"free d - {promote_z:g} SE {_fmt(d_low)} (>= {min_gain:g}); equal d {_fmt(equal['d'])} SE "
            f"{_fmt(equal['se'], '.3f')} {'DROP' if equal['drop'] else 'no drop'}")
    return detail, why, head


def _dual(result, min_pairs, min_gain, promote_z):
    """v9 dual rule: trains and gates both forced equal pace (`equal`) and real
    bughouse (`free`). Both arms must be complete and neither may drop or dip
    below -DUAL_ARM_FLOOR (-0.01, ~3.5 Elo, blocking time-only cheese when
    equal-pace move strength regresses), and the joint mean gain
    0.5 * (d_equal + d_free) - promote_z * SE_mean must reach min_gain."""
    equal, free = result[EQUAL_ARM], result[FREE_ARM]
    eq_d, fr_d = equal["d"], free["d"]
    eq_se, fr_se = equal["se"], free["se"]
    mean_d = None if eq_d is None or fr_d is None else 0.5 * (eq_d + fr_d)
    mean_se = (None if eq_se is None or fr_se is None
               else 0.5 * math.hypot(eq_se, fr_se))
    d_low = (None if mean_d is None
             else (mean_d if not promote_z
                   else (None if mean_se is None else mean_d - promote_z * mean_se)))
    detail = {
        "name": "dual",
        "min_gain": min_gain,
        "promote_z": promote_z,
        "arm_floor": -DUAL_ARM_FLOOR,
        "mean_d": None if mean_d is None else round(mean_d, 6),
        "mean_se": None if mean_se is None else round(mean_se, 6),
        "joint_d_low": None if d_low is None else round(d_low, 6),
        "joint_gain": d_low is not None and d_low >= min_gain,
        "equal_d": None if eq_d is None else round(eq_d, 6),
        "free_d": None if fr_d is None else round(fr_d, 6),
        "equal_drop": bool(equal["drop"]),
        "free_drop": bool(free["drop"]),
    }
    why = _no_pairs(EQUAL_ARM, equal) or _no_pairs(FREE_ARM, free)
    if why is None and not equal["complete"]:
        why = f"incomplete: equal {equal['pairs']} of {min_pairs} pairs"
    if why is None and not free["complete"]:
        why = f"incomplete: free {free['pairs']} of {min_pairs} pairs"
    if why is None and equal["drop"]:
        why = "drop in equal"
    if why is None and free["drop"]:
        why = "drop in free"
    if why is None and eq_d is not None and eq_d < -DUAL_ARM_FLOOR:
        why = f"equal below floor ({_fmt(eq_d)} < {-DUAL_ARM_FLOOR:+.3f})"
    if why is None and fr_d is not None and fr_d < -DUAL_ARM_FLOOR:
        why = f"free below floor ({_fmt(fr_d)} < {-DUAL_ARM_FLOOR:+.3f})"
    if why is None and not detail["joint_gain"]:
        why = f"no dual gain (mean d - {promote_z:g} SE {_fmt(d_low)} below {min_gain:g})"
    head = (f"dual mean d - {promote_z:g} SE {_fmt(d_low)} (>= {min_gain:g}); "
            f"equal {_fmt(eq_d)} (floor {-DUAL_ARM_FLOOR:+.3f}), free {_fmt(fr_d)}")
    return detail, why, head


def decide(cand_dir, inc_dir, margin=DROP_MARGIN, min_pairs=MIN_PAIRS, arms=ARMS, rule="sum",
           min_gain=DEFAULT_MIN_GAIN, promote_z=DEFAULT_PROMOTE_Z, elo0=SPRT_ELO0, elo1=SPRT_ELO1,
           alpha=SPRT_ALPHA, beta=SPRT_BETA):
    """The gate's decision for the candidate's net dir against the incumbent's:
    {"candidate", "incumbent" (summaries), "arms": {arm: {"pairs", "d", "se", "drop", "complete"}}, "promoted",
    "reason", "margin", "min_pairs"}, and for a rule other than sum also "rule" (its name, settings and numbers),
    with each arm's entry extended by sides() (the pairs each network has; "missing", "unmerged").

    sum (default, spec v7 3.2, bit for bit as before): both arms complete, neither drops, d_equal + d_free >= 0.
      An arm with fewer than min_pairs shared pairs is "incomplete", whichever network lacks them.

    equal_first: equal pace decides, time management may only block.
      equal   merged with pairs on both sides, complete, no drop (the v7 test: d < -margin and d + 1.645 SE < 0),
              and a gain: d - z SE >= min_gain (z = promote_z; the defaults 0 and 0 read d >= 0). The drop test
              alone would let d = -0.019 through; the gain test is what refuses league1 it2 (equal d -0.015).
      free    blocks if it drops (any number of shared pairs), is not merged, or the candidate's own free arm has
              fewer than min_pairs pairs (or fewer than min_pairs shared with a full incumbent arm); never adds to
              the equal arm's d.

    sprt: Wald's sequential test on the equal arm's paired results, the GSPRT of fishtest (Stockfish) with exact
      constrained maximum-likelihood LLR (llr): each pair both networks finished is one observation
      z = (1 + x - y) / 2 on nine outcomes (multiples of 1/8; fishtest's pentanomial is this over one engine's pairs),
      H0 E z = logistic(elo0), H1 E z = logistic(elo1), bounds log(beta / (1 - alpha)) and log((1 - beta) / alpha).
      accept (LLR >= upper) promotes unless the free arm blocks (as equal_first); reject and continue do not: the
      gate plays a fixed number of games, so a test still undecided at the end is not a promotion. min_pairs does
      not apply to the equal arm here (the test's error rates hold at any stopping point), only to the free arm's
      block; margin is reported only. Pair differences off the 1/4 grid are refused (sprt: "invalid").

    time_first: the time policy decides, equal pace may only block (the time-only run: trunk, policy and value
      frozen, so its equal arm should not move).
      free    merged with pairs on both sides, complete (min_pairs shared), no drop, and a gain: d - z SE >= min_gain
              (the same knobs as equal_first; defaults 0 and 0: d >= 0).
      equal   merged with pairs on both sides, complete (min_pairs shared) and no drop (the v7 test); never adds
              to the free arm's d.

    Under equal_first and sprt an arm whose network has no pairs is named, never scored: the equal arm then cannot
    promote ("missing: incumbent equal merged with 0 pairs ..."), the free arm as in equal_first (NEW-2). Under
    time_first either arm with no pairs on either side is named and cannot promote."""
    if rule not in RULES:
        raise ValueError(f"unknown gate rule {rule!r} (one of {', '.join(RULES)})")
    result = {arm: compare(read_pairs(cand_dir, arm), read_pairs(inc_dir, arm), margin, min_pairs) for arm in arms}
    out = {"candidate": summary(cand_dir, arms), "incumbent": summary(inc_dir, arms), "arms": result}
    if rule == "sum":
        promoted, reason = _decide_sum(result, arms, min_pairs)
        return {**out, "promoted": promoted, "reason": reason, "margin": margin, "min_pairs": min_pairs}
    if EQUAL_ARM not in arms:
        raise ValueError(f"gate rule {rule} decides on the {EQUAL_ARM} arm: it must be one of the arms")
    if rule in ("time_first", "dual") and FREE_ARM not in arms:
        raise ValueError(f"gate rule {rule} decides on the {FREE_ARM} arm: it must be one of the arms")
    for arm in arms:
        result[arm].update(sides(cand_dir, inc_dir, arm))
    equal = result[EQUAL_ARM]
    each = ", ".join(f"{arm} d {_fmt(r['d'])} SE {_fmt(r['se'], '.3f')} over {r['pairs']} pairs"
                     + (f" (no pairs: {' and '.join(r['missing'])})" if r["missing"] else "")
                     for arm, r in result.items())
    blocked, note = (None, None) if rule in ("time_first", "dual") else _free_blocks(result, min_pairs)
    if rule == "time_first":
        detail, why, head = _time_first(result, min_pairs, min_gain, promote_z)
    elif rule == "dual":
        detail, why, head = _dual(result, min_pairs, min_gain, promote_z)
    elif rule == "equal_first":
        d, se = equal["d"], equal["se"]
        d_low = None if d is None else (d if not promote_z else (None if se is None else d - promote_z * se))
        detail = {"name": rule, "min_gain": min_gain, "promote_z": promote_z,
                  "equal_d_low": None if d_low is None else round(d_low, 6),
                  "equal_gain": d_low is not None and d_low >= min_gain}
        why = _no_pairs(EQUAL_ARM, equal)
        if why is None and not equal["complete"]:
            why = f"incomplete: equal {equal['pairs']} of {min_pairs} pairs"
        if why is None and equal["drop"]:
            why = "drop in equal"
        if why is None and not detail["equal_gain"]:
            why = f"no equal gain (d - {promote_z:g} SE {_fmt(d_low)} below {min_gain:g})"
        head = f"equal d - {promote_z:g} SE {_fmt(d_low)} (>= {min_gain:g})"
    else:
        cand, inc = read_pairs(cand_dir, EQUAL_ARM), read_pairs(inc_dir, EQUAL_ARM)
        diffs = [cand[k] - inc[k] for k in sorted(set(cand) & set(inc))]
        test = sprt(diffs, elo0, elo1, alpha, beta)
        detail = {"name": rule, **test}
        why = _no_pairs(EQUAL_ARM, equal)
        if why is None and not diffs:
            why = "incomplete: equal 0 shared pairs"
        if why is None and test["decision"] == "invalid":
            why = f"refused: {test['off_grid']} equal pair differences off the 1/4 grid (not two finished games)"
        if why is None and test["decision"] != "accept":
            why = (f"SPRT {test['decision']}" + (" (undecided at the gate's last game)"
                                                if test["decision"] == "continue" else " (H0)"))
        head = (f"equal SPRT [{elo0:g}, {elo1:g}] LLR {test['llr']:+.3f} in ({test['lower']:+.3f}, "
                f"{test['upper']:+.3f}): {test['decision']}")
    if why is None and blocked:
        why = blocked
    promoted = why is None
    if rule not in ("time_first", "dual"):
        detail["free"] = blocked or note or ("compared" if FREE_ARM in result else "not played")
    reason = f"{why or 'promoted'} [{rule}]: {head}; {each}" + (f"; {note}" if note and promoted else "")
    return {**out, "promoted": promoted, "reason": reason, "margin": margin, "min_pairs": min_pairs, "rule": detail}


def wave2_json(argv):
    """Options.as_dict() of rl-loop's wave 2 flags in `argv`; other rl-loop flags are ignored (named on stderr),
    so a launcher can pass its whole WAVE2_EXTRA."""
    from hivemind import wave2

    parser = argparse.ArgumentParser(prog="python -m hivemind.gate2 wave2-json")
    wave2.add_arguments(parser)
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        print(f"wave2-json: ignoring {' '.join(unknown)}", file=sys.stderr)
    try:
        return wave2.from_args(args).as_dict()
    except ValueError as error:
        parser.error(str(error))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["wave2-json"]:
        print(json.dumps(wave2_json(argv[1:]), indent=1, sort_keys=True))
        return 0
    parser = argparse.ArgumentParser(prog="python -m hivemind.gate2", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("wave2-json", help="print the contender's engine options for rl-loop's wave 2 flags")
    d = sub.add_parser("decide", help="print the gate's decision for two net dirs as JSON")
    d.add_argument("candidate", type=Path)
    d.add_argument("incumbent", type=Path)
    d.add_argument("--margin", type=float, default=DROP_MARGIN)
    d.add_argument("--min-pairs", type=int, default=MIN_PAIRS)
    d.add_argument("--rule", choices=RULES, default="sum", help="the promotion rule (default: %(default)s)")
    d.add_argument("--min-gain", type=float, default=DEFAULT_MIN_GAIN,
                   help="equal_first: the least equal gain; time_first: the least free gain")
    d.add_argument("--promote-z", type=float, default=DEFAULT_PROMOTE_Z,
                   help="equal_first, time_first: z of d - z SE")
    d.add_argument("--elo0", type=float, default=SPRT_ELO0, help="sprt: H0's Elo of the paired outcome")
    d.add_argument("--elo1", type=float, default=SPRT_ELO1, help="sprt: H1's Elo of the paired outcome")
    d.add_argument("--alpha", type=float, default=SPRT_ALPHA, help="sprt: false promotion rate")
    d.add_argument("--beta", type=float, default=SPRT_BETA, help="sprt: missed promotion rate")
    args = parser.parse_args(argv)
    if args.rule == "sum":
        decision = decide(args.candidate, args.incumbent, args.margin, args.min_pairs)
    else:
        decision = decide(args.candidate, args.incumbent, args.margin, args.min_pairs, rule=args.rule,
                          min_gain=args.min_gain, promote_z=args.promote_z, elo0=args.elo0, elo1=args.elo1,
                          alpha=args.alpha, beta=args.beta)
    print(json.dumps(decision, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
