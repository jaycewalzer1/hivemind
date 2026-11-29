"""hivemind.gate2: the real-clock two-score gate's decision (talisman docs/custom_engine_spec_v7_league.md 3.2)."""

import json
import math
import subprocess
import sys

import pytest

from hivemind import gate2, wave2


def write_net(net_dir, arms, sha="ab" * 32):
    """A merged net dir: {arm: {(part, pair_index): score}} as pairs.tsv, with a summary.json and config.json."""
    net_dir.mkdir(parents=True, exist_ok=True)
    (net_dir / "config.json").write_text(json.dumps({"label": net_dir.name, "sha256": sha}))
    for arm, pairs in arms.items():
        (net_dir / arm).mkdir(exist_ok=True)
        rows = ["part\tpair_index\topening_id\tcontender_team\tscore_pair\tgame_ids"]
        rows += [f"{part}\t{index}\t{index}\tT1,T2\t{score}\tp{2 * index + 1},p{2 * index + 2}"
                 for (part, index), score in sorted(pairs.items())]
        (net_dir / arm / "pairs.tsv").write_text("\n".join(rows) + "\n")
        (net_dir / arm / "summary.json").write_text(json.dumps({"score": sum(pairs.values()) / max(1, len(pairs)),
                                                                "pairs": len(pairs)}))
    return net_dir


def table(scores, part=1):
    return {(part, i): s for i, s in enumerate(scores)}


def test_read_pairs(tmp_path):
    net = write_net(tmp_path / "n", {"equal": {(1, 0): 1.0, (2, 3): 0.25}})
    assert gate2.read_pairs(net, "equal") == {(1, 0): 1.0, (2, 3): 0.25}
    assert gate2.read_pairs(net, "free") == {}


def test_equal_networks_promote(tmp_path):
    pairs = table([1.0, 0.5, 0.0, 1.0] * 50)
    cand = write_net(tmp_path / "c", {"equal": pairs, "free": pairs})
    inc = write_net(tmp_path / "i", {"equal": pairs, "free": pairs})
    result = gate2.decide(cand, inc)
    assert result["promoted"] is True
    assert result["arms"]["equal"] == {"pairs": 200, "d": 0.0, "se": 0.0, "drop": False, "complete": True}
    assert result["reason"].startswith("promoted: d sum +0.000")
    assert result["candidate"]["label"] == "c" and result["candidate"]["equal"]["pairs"] == 200


def test_a_clear_drop_in_one_arm_blocks(tmp_path):
    inc_pairs = table([1.0] * 200)
    worse = table([0.0] * 30 + [1.0] * 170)  # d = -0.15, SE about 0.025
    better = table([1.0] * 200)
    cand = write_net(tmp_path / "c", {"equal": worse, "free": better})
    inc = write_net(tmp_path / "i", {"equal": inc_pairs, "free": table([0.0] * 100 + [1.0] * 100)})
    result = gate2.decide(cand, inc)
    assert result["arms"]["equal"]["drop"] is True and result["arms"]["free"]["drop"] is False
    assert result["promoted"] is False and result["reason"].startswith("drop in equal")


def test_a_noisy_small_drop_is_not_a_drop_but_the_sum_rule_still_applies(tmp_path):
    base = [1.0, 0.0] * 100
    inc = table(base)
    # Candidate a little worse in equal: 36 pairs lost, 30 won -> d = -0.03, SE about 0.04: not a drop.
    worse = [0.0 if i % 2 == 0 and i < 72 else 1.0 if i % 2 and i < 60 else s for i, s in enumerate(base)]
    cand = write_net(tmp_path / "c", {"equal": table(worse), "free": inc})
    incd = write_net(tmp_path / "i", {"equal": inc, "free": inc})
    result = gate2.decide(cand, incd)
    equal = result["arms"]["equal"]
    assert equal["d"] == pytest.approx(-0.03) and not equal["drop"]
    assert result["promoted"] is False and result["reason"].startswith("sum below 0")
    # The free arm making up for it promotes (d_free = +0.05).
    better = [1.0 if i % 2 and i < 20 else s for i, s in enumerate(base)]
    cand2 = write_net(tmp_path / "c2", {"equal": table(worse), "free": table(better)})
    assert gate2.decide(cand2, incd)["promoted"] is True


def test_incomplete_arms_do_not_promote(tmp_path):
    pairs = table([1.0] * 200)
    cand = write_net(tmp_path / "c", {"equal": pairs})  # free not merged
    inc = write_net(tmp_path / "i", {"equal": pairs, "free": pairs})
    result = gate2.decide(cand, inc)
    assert result["promoted"] is False
    assert result["reason"] == "incomplete: free 0 of 150 pairs"
    assert result["arms"]["free"] == {"pairs": 0, "d": None, "se": None, "drop": False, "complete": False}
    assert result["candidate"]["free"] is None


def test_only_shared_pairs_count(tmp_path):
    # Candidate: parts 1 and 2; incumbent: parts 2 and 3. Only part 2's pairs are compared.
    cand_pairs = {**table([0.0] * 100, part=1), **table([1.0] * 100, part=2)}
    inc_pairs = {**table([0.5] * 100, part=2), **table([1.0] * 100, part=3)}
    cand = write_net(tmp_path / "c", {"equal": cand_pairs, "free": cand_pairs})
    inc = write_net(tmp_path / "i", {"equal": inc_pairs, "free": inc_pairs})
    result = gate2.decide(cand, inc, min_pairs=100)
    assert result["arms"]["equal"]["pairs"] == 100 and result["arms"]["equal"]["d"] == 0.5
    assert result["promoted"] is True
    assert gate2.decide(cand, inc)["reason"] == "incomplete: equal 100 of 150 pairs, free 100 of 150 pairs"


def test_drop_needs_the_margin(tmp_path):
    inc = table([1.0] * 200)
    cand = table([0.0] * 2 + [1.0] * 198)  # d = -0.01: inside the margin, however small the SE
    result = gate2.compare(cand, inc)
    assert result["d"] == pytest.approx(-0.01) and result["drop"] is False


def test_decide_cli(tmp_path):
    pairs = table([1.0] * 160)
    cand = write_net(tmp_path / "c", {"equal": pairs, "free": pairs})
    inc = write_net(tmp_path / "i", {"equal": pairs, "free": pairs})
    out = subprocess.run([sys.executable, "-m", "hivemind.gate2", "decide", str(cand), str(inc)],
                         capture_output=True, text=True, check=True).stdout
    assert json.loads(out)["promoted"] is True


@pytest.mark.parametrize("argv", [[], ["--wave2"], ["--wave2", "--durative-tree", "false", "--sit-gate", "true",
                                                    "--hybrid"]])
def test_wave2_json_round_trip(argv, capsys):
    assert gate2.main(["wave2-json", *argv, "--gate2", "--gate2-games", "400"]) == 0
    out = capsys.readouterr()
    printed = json.loads(out.out)
    parser = __import__("argparse").ArgumentParser()
    wave2.add_arguments(parser)
    assert printed == wave2.from_args(parser.parse_args(argv)).as_dict()
    assert "ignoring --gate2 --gate2-games 400" in out.err


def test_wave2_json_refuses_bad_options():
    with pytest.raises(SystemExit):
        gate2.main(["wave2-json", "--hybrid"])  # hybrid needs a base mix


# ---------------------------------------------------------------- the promotion rules (--gate2-rule)

def league1_it2(tmp_path):
    """league1 it2's shape: the equal arm falls a little (d -0.015), the free arm gains (d +0.02), sum +0.005."""
    base = [1.0, 0.0] * 100
    equal = [0.0 if i % 2 == 0 and i < 6 else s for i, s in enumerate(base)]  # 3 pairs lost: d -0.015
    free = [1.0 if i % 2 and i < 8 else s for i, s in enumerate(base)]  # 4 pairs won: d +0.02
    cand = write_net(tmp_path / "c", {"equal": table(equal), "free": table(free)})
    inc = write_net(tmp_path / "i", {"equal": table(base), "free": table(base)})
    return cand, inc


def test_sum_is_the_default_and_unchanged(tmp_path):
    cand, inc = league1_it2(tmp_path)
    default = gate2.decide(cand, inc)
    assert default == gate2.decide(cand, inc, rule="sum", min_gain=0.5, promote_z=3, elo0=5, elo1=50)
    assert default["promoted"] is True and default["reason"].startswith("promoted: d sum +0.005")
    assert set(default) == {"candidate", "incumbent", "arms", "promoted", "reason", "margin", "min_pairs"}
    assert set(default["arms"]["equal"]) == {"pairs", "d", "se", "drop", "complete"}


def test_equal_first_refuses_league1_it2(tmp_path):
    cand, inc = league1_it2(tmp_path)
    result = gate2.decide(cand, inc, rule="equal_first")
    assert result["arms"]["equal"]["d"] == pytest.approx(-0.015) and not result["arms"]["equal"]["drop"]
    assert result["promoted"] is False
    assert result["reason"].startswith("no equal gain (d - 0 SE -0.015 below 0) [equal_first]")
    assert result["rule"]["name"] == "equal_first" and result["rule"]["equal_gain"] is False
    assert result["rule"]["equal_d_low"] == pytest.approx(-0.015)


def test_equal_first_promotes_an_equal_gain_and_the_free_arm_never_carries(tmp_path):
    base = [1.0, 0.0] * 100
    up = [1.0 if i % 2 and i < 10 else s for i, s in enumerate(base)]  # d +0.025
    inc = write_net(tmp_path / "i", {"equal": table(base), "free": table(base)})
    good = write_net(tmp_path / "g", {"equal": table(up), "free": table(base)})
    result = gate2.decide(good, inc, rule="equal_first")
    assert result["promoted"] is True and result["reason"].startswith("promoted [equal_first]: equal d - 0 SE +0.025")
    assert result["rule"]["free"] == "compared"
    # A big free gain cannot lift an equal arm at 0 gain under min_gain 0.01.
    even = write_net(tmp_path / "e", {"equal": table(base), "free": table([1.0] * 200)})
    assert gate2.decide(even, inc)["promoted"] is True  # the sum rule promotes it
    result = gate2.decide(even, inc, rule="equal_first", min_gain=0.01)
    assert result["promoted"] is False and result["reason"].startswith("no equal gain")
    # A free drop blocks an equal gain.
    blocked = write_net(tmp_path / "b", {"equal": table(up), "free": table([0.0] * 200)})
    result = gate2.decide(blocked, inc, rule="equal_first")
    assert result["arms"]["free"]["drop"] is True
    assert result["promoted"] is False and result["reason"].startswith("drop in free [equal_first]")


def test_equal_first_drop_incomplete_and_z(tmp_path):
    inc_pairs = table([1.0] * 200)
    worse = write_net(tmp_path / "w", {"equal": table([0.0] * 30 + [1.0] * 170), "free": inc_pairs})
    inc = write_net(tmp_path / "i", {"equal": inc_pairs, "free": inc_pairs})
    result = gate2.decide(worse, inc, rule="equal_first")
    assert result["promoted"] is False and result["reason"].startswith("drop in equal [equal_first]")
    short = write_net(tmp_path / "s", {"equal": table([1.0] * 100), "free": inc_pairs})
    result = gate2.decide(short, inc, rule="equal_first")
    assert result["reason"].startswith("incomplete: equal 100 of 150 pairs [equal_first]")
    # promote_z: a gain of +0.025 with SE about 0.011 passes at z 1.645 (d_low about +0.007), not at z 3.
    base = [1.0, 0.0] * 100
    up = write_net(tmp_path / "u", {"equal": table([1.0 if i % 2 and i < 10 else s for i, s in enumerate(base)]),
                                    "free": table(base)})
    flat = write_net(tmp_path / "f", {"equal": table(base), "free": table(base)})
    se = gate2.compare(gate2.read_pairs(up, "equal"), gate2.read_pairs(flat, "equal"))["se"]
    assert gate2.decide(up, flat, rule="equal_first", promote_z=1.645)["rule"]["equal_d_low"] == \
        pytest.approx(0.025 - 1.645 * se, abs=1e-6)
    assert gate2.decide(up, flat, rule="equal_first", promote_z=1.645)["promoted"] is True
    assert gate2.decide(up, flat, rule="equal_first", promote_z=3)["promoted"] is False


# ---------------------------------------------------------------- NEW-2: an arm with no pairs

def write_empty_arm(net_dir, arm):
    (net_dir / arm).mkdir(parents=True, exist_ok=True)
    (net_dir / arm / "pairs.tsv").write_text("part\tpair_index\topening_id\tcontender_team\tscore_pair\tgame_ids\n")
    (net_dir / arm / "summary.json").write_text(json.dumps({"score": None, "pairs": 0}))


def test_an_incumbent_free_arm_with_no_pairs_blocks_sum_but_not_equal_first(tmp_path):
    base = [1.0, 0.0] * 100
    up = table([1.0 if i % 2 and i < 10 else s for i, s in enumerate(base)])
    cand = write_net(tmp_path / "c", {"equal": up, "free": table(base)})
    inc = write_net(tmp_path / "i", {"equal": table(base)})
    write_empty_arm(inc, "free")
    # sum (unchanged): "incomplete", for this candidate and every later one against this incumbent.
    assert gate2.decide(cand, inc)["reason"] == "incomplete: free 0 of 150 pairs"
    result = gate2.decide(cand, inc, rule="equal_first")
    assert result["arms"]["free"]["missing"] == ["incumbent"] and result["arms"]["free"]["unmerged"] == []
    assert result["arms"]["free"]["incumbent_pairs"] == 0 and result["arms"]["free"]["candidate_pairs"] == 200
    assert result["promoted"] is True
    assert "free d n/a SE n/a over 0 pairs (no pairs: incumbent)" in result["reason"]
    assert result["reason"].endswith("; free not compared (incumbent merged with 0 pairs; the free arm only blocks)")
    assert result["rule"]["free"].startswith("free not compared")
    assert gate2.decide(cand, inc, rule="sprt", elo1=5)["arms"]["free"]["missing"] == ["incumbent"]


def test_a_candidate_or_equal_arm_with_no_pairs_is_named_and_does_not_promote(tmp_path):
    base = [1.0, 0.0] * 100
    up = table([1.0 if i % 2 and i < 10 else s for i, s in enumerate(base)])
    inc = write_net(tmp_path / "i", {"equal": table(base), "free": table(base)})
    cand = write_net(tmp_path / "c", {"equal": up})
    write_empty_arm(cand, "free")
    result = gate2.decide(cand, inc, rule="equal_first")
    assert result["promoted"] is False
    assert result["reason"].startswith("missing: candidate free merged with 0 pairs (final")
    inc2 = write_net(tmp_path / "i2", {"free": table(base)})
    write_empty_arm(inc2, "equal")
    cand2 = write_net(tmp_path / "c2", {"equal": up, "free": table(base)})
    for rule in ("equal_first", "sprt"):
        result = gate2.decide(cand2, inc2, rule=rule)
        assert result["promoted"] is False
        assert result["reason"].startswith(f"missing: incumbent equal merged with 0 pairs (final: gate2_match.sh")
        assert result["arms"]["equal"]["missing"] == ["incumbent"]
    # Not merged yet (no pairs.tsv): incomplete, named.
    cand3 = write_net(tmp_path / "c3", {"equal": up})
    result = gate2.decide(cand3, inc, rule="equal_first")
    assert result["promoted"] is False and result["reason"].startswith("incomplete: candidate free not merged")
    assert result["arms"]["free"]["unmerged"] == ["candidate"]



def test_a_short_or_unshared_candidate_free_arm_blocks_equal_first_and_sprt(tmp_path):
    # Review 2026-11-28: a free arm merged with a few pairs, or none shared, never blocked unless it dropped.
    base = [1.0, 0.0] * 100
    up = table([1.0 if i % 2 and i < 10 else s for i, s in enumerate(base)])
    strong = table([1.0] * 200)
    inc = write_net(tmp_path / "i", {"equal": table(base), "free": table(base)})
    short = write_net(tmp_path / "s", {"equal": up, "free": table(base[:10])})
    result = gate2.decide(short, inc, rule="equal_first")
    assert result["arms"]["free"]["drop"] is False and result["arms"]["free"]["candidate_pairs"] == 10
    assert result["promoted"] is False
    assert result["reason"].startswith("incomplete: candidate free 10 of 150 pairs [equal_first]")
    sprt_short = write_net(tmp_path / "ss", {"equal": strong, "free": table(base[:10])})
    result = gate2.decide(sprt_short, inc, rule="sprt")
    assert result["rule"]["decision"] == "accept" and result["promoted"] is False
    assert result["reason"].startswith("incomplete: candidate free 10 of 150 pairs [sprt]")
    # Both free arms full but on other pairs (part 2 against part 1): 0 shared, blocks.
    apart = write_net(tmp_path / "a", {"equal": up, "free": table(base, part=2)})
    result = gate2.decide(apart, inc, rule="equal_first")
    assert result["arms"]["free"]["pairs"] == 0 and result["promoted"] is False
    assert result["reason"].startswith("incomplete: free 0 of 150 pairs shared [equal_first]")
    # The incumbent alone short: reported, does not block (NEW-2); sum is unchanged ("incomplete").
    inc_short = write_net(tmp_path / "is", {"equal": table(base), "free": table(base[:10])})
    full = write_net(tmp_path / "f", {"equal": up, "free": table(base)})
    result = gate2.decide(full, inc_short, rule="equal_first")
    assert result["promoted"] is True
    assert result["reason"].endswith("; free short (incumbent 10 of 150 pairs, 10 shared; no drop; the free arm only "
                                     "blocks)")
    assert gate2.decide(full, inc_short)["reason"] == "incomplete: free 10 of 150 pairs"


def test_pair_differences_off_the_quarter_grid_are_refused_not_rounded(tmp_path):
    # Review 2026-11-28: paired_counts moved 0.333 - 0.5 to the 0.375 outcome without a word.
    assert gate2.off_grid([0.25, -0.5, 0.333 - 0.5, 1.0]) == [pytest.approx(-0.167)]
    with pytest.raises(ValueError):
        gate2.paired_counts([0.25, 0.333 - 0.5])
    test = gate2.sprt([1.0] * 100 + [0.333 - 0.5])
    assert test["decision"] == "invalid" and test["off_grid"] == 1 and test["llr"] == 0
    base = [1.0, 0.0] * 100
    inc = write_net(tmp_path / "i", {"equal": table(base), "free": table(base)})
    odd = write_net(tmp_path / "o", {"equal": table([1.0] * 199 + [0.333]), "free": table(base)})
    result = gate2.decide(odd, inc, rule="sprt")
    assert result["promoted"] is False and result["rule"]["decision"] == "invalid"
    assert result["reason"].startswith("refused: 1 equal pair differences off the 1/4 grid (not two finished games) "
                                       "[sprt]")


# ---------------------------------------------------------------- the SPRT

def test_llr_of_two_outcomes_is_the_binomial_ratio():
    # Two outcomes: the constrained MLE is Bernoulli(s), so LLR = W ln(s1 / s0) + L ln((1 - s1) / (1 - s0)).
    s0, s1 = 0.5, 1 / (1 + 10 ** (-10 / 400))
    assert gate2.logistic(10) == pytest.approx(s1) and s1 == pytest.approx(0.514387, abs=1e-6)
    by_hand = 60 * math.log(s1 / s0) + 40 * math.log((1 - s1) / (1 - s0))
    assert by_hand == pytest.approx(0.534231, abs=1e-6)
    assert gate2.llr_pdf([(0.0, 0.4), (1.0, 0.6)], 100, s0, s1) == pytest.approx(by_hand, abs=1e-9)
    assert gate2.llr({0.0: 40, 1.0: 60}, 0, 10, support=(0.0, 1.0)) == pytest.approx(by_hand, abs=1e-9)


def test_llr_of_two_pentanomial_outcomes():
    # Pair scores 0.25 and 0.75 only: mean s means P(0.75) = (s - 0.25) / 0.5. 30 of 0.75, 20 of 0.25, H0 0.5
    # (q0 0.5) vs H1 0.6 (q1 0.7): 30 ln(0.7 / 0.5) + 20 ln(0.3 / 0.5) = 10.094166 - 10.216512 = -0.122346.
    value = gate2.llr_pdf([(0.25, 0.4), (0.75, 0.6)], 50, 0.5, 0.6)
    assert value == pytest.approx(30 * math.log(0.7 / 0.5) + 20 * math.log(0.3 / 0.5), abs=1e-9)
    assert value == pytest.approx(-0.122346, abs=1e-6)


def test_the_mle_distribution_has_the_expectation_and_maximizes_the_likelihood():
    pdf = [(0.0, 0.05), (0.25, 0.2), (0.5, 0.45), (0.75, 0.2), (1.0, 0.1)]
    for s in (0.45, 0.5, 0.55, 0.6):
        q = gate2.mle(pdf, s)
        assert sum(p for _, p in q) == pytest.approx(1, abs=1e-12)
        assert sum(a * p for a, p in q) == pytest.approx(s, abs=1e-12)
        best = sum(p * math.log(qq) for (_, p), (_, qq) in zip(pdf, q))
        # Any other distribution with expectation s (moved along a direction that keeps both sums) is less likely.
        for step in (1e-3, -1e-3):
            moved = [qq + step * w for (_, qq), w in zip(q, (1, -2, 1, 0, 0))]
            assert sum(p * math.log(m) for (_, p), m in zip(pdf, moved)) < best
    with pytest.raises(ValueError):
        gate2.mle(pdf, 1.0)


def test_regularization_and_the_exact_llr_near_the_approximation():
    # fishtest's eps (1e-3) on each empty outcome changes little; LLR_alt2 = N (s1 - s0)(2 m - s0 - s1) / (2 var)
    # is within a few percent at small Elo.
    counts = {0.0: 5, 0.25: 20, 0.5: 50, 0.75: 30, 1.0: 10}
    support = (0.0, 0.25, 0.5, 0.75, 1.0)
    exact = gate2.llr(counts, 0, 10, support=support)
    n = sum(counts.values())
    m = sum(a * c for a, c in counts.items()) / n
    var = sum(c * (a - m) ** 2 for a, c in counts.items()) / n
    s0, s1 = 0.5, gate2.logistic(10)
    assert exact == pytest.approx(n * (s1 - s0) * (2 * m - s0 - s1) / var / 2, rel=0.05)
    assert exact == pytest.approx(1.008252, abs=1e-5)
    pdf = [(a, counts[a] / n) for a in support]
    assert gate2.llr({**counts}, 0, 10, support=support) == pytest.approx(gate2.llr_pdf(pdf, n, s0, s1))
    with pytest.raises(ValueError):
        gate2.llr({0.1: 3}, 0, 10, support=support)


def test_sprt_bounds_counts_and_decisions():
    lower, upper = gate2.sprt_bounds(0.05, 0.05)
    assert lower == pytest.approx(math.log(0.05 / 0.95)) and upper == pytest.approx(math.log(0.95 / 0.05))
    assert upper == pytest.approx(2.944439, abs=1e-6)
    assert gate2.paired_counts([1.0, -1.0, 0.25, 0.0, -0.75]) == {1.0: 1, 0.0: 1, 0.625: 1, 0.5: 1, 0.125: 1}
    assert gate2.sprt([1.0] * 200)["decision"] == "accept"
    assert gate2.sprt([-1.0] * 200)["decision"] == "reject"
    assert gate2.sprt([0.0] * 4 + [0.25, -0.25])["decision"] == "continue"
    empty = gate2.sprt([])
    assert empty["llr"] == 0 and empty["decision"] == "continue" and empty["pairs"] == 0
    test = gate2.sprt([0.25] * 3, elo0=-5, elo1=5, alpha=0.1, beta=0.2)
    assert test["counts"] == {"0.625": 3} and test["elo0"] == -5 and test["alpha"] == 0.1
    assert test["lower"] == pytest.approx(math.log(0.2 / 0.9), abs=1e-6)


def test_sprt_rule(tmp_path):
    base = [1.0, 0.0] * 100
    inc = write_net(tmp_path / "i", {"equal": table(base), "free": table(base)})
    strong = write_net(tmp_path / "s", {"equal": table([1.0] * 200), "free": table(base)})
    result = gate2.decide(strong, inc, rule="sprt")
    assert result["rule"]["decision"] == "accept" and result["promoted"] is True
    assert result["reason"].startswith("promoted [sprt]: equal SPRT [0, 10] LLR +")
    assert result["rule"]["pairs"] == 200 and result["rule"]["llr"] >= result["rule"]["upper"]
    cand, inc2 = league1_it2(tmp_path / "l")
    result = gate2.decide(cand, inc2, rule="sprt")
    assert result["promoted"] is False and result["rule"]["decision"] in ("reject", "continue")
    assert result["reason"].startswith(f"SPRT {result['rule']['decision']}")
    flat = write_net(tmp_path / "f", {"equal": table(base), "free": table(base)})
    result = gate2.decide(flat, inc, rule="sprt", elo0=-50, elo1=50)
    assert result["rule"]["decision"] == "continue" and result["promoted"] is False
    assert result["reason"].startswith("SPRT continue (undecided at the gate's last game) [sprt]")
    # Few pairs: the SPRT ignores min_pairs (40 pairs, half won outright: LLR 5.34 at H1 elo 50), but a free drop
    # still blocks.
    few = write_net(tmp_path / "w", {"equal": table([1.0] * 40, part=1), "free": table([0.0] * 200)})
    result = gate2.decide(few, inc, rule="sprt", elo1=50)
    assert result["arms"]["equal"]["pairs"] == 40 and result["rule"]["decision"] == "accept"
    assert result["promoted"] is False and result["reason"].startswith("drop in free [sprt]")
    with pytest.raises(ValueError):
        gate2.decide(flat, inc, rule="median")
    with pytest.raises(ValueError):
        gate2.decide(flat, inc, rule="sprt", arms=("free",))


def test_decide_cli_rules(tmp_path):
    cand, inc = league1_it2(tmp_path)
    run = [sys.executable, "-m", "hivemind.gate2", "decide", str(cand), str(inc)]
    plain = json.loads(subprocess.run(run, capture_output=True, text=True, check=True).stdout)
    assert plain["promoted"] is True and "rule" not in plain
    first = json.loads(subprocess.run(run + ["--rule", "equal_first"], capture_output=True, text=True,
                                      check=True).stdout)
    assert first["promoted"] is False and first["rule"]["name"] == "equal_first"
    test = json.loads(subprocess.run(run + ["--rule", "sprt", "--elo0", "-1", "--elo1", "4", "--alpha", "0.1"],
                                     capture_output=True, text=True, check=True).stdout)
    assert test["rule"]["elo0"] == -1 and test["rule"]["elo1"] == 4 and test["rule"]["alpha"] == 0.1


# ---------------------------------------------------------------- time_first (talisman docs/time_strength_runs.md)

def test_time_first_promotes_a_free_gain_and_the_equal_arm_only_blocks(tmp_path):
    base = [1.0, 0.0] * 100
    up = [1.0 if i % 2 and i < 10 else s for i, s in enumerate(base)]  # d +0.025
    inc = write_net(tmp_path / "i", {"equal": table(base), "free": table(base)})
    good = write_net(tmp_path / "g", {"equal": table(base), "free": table(up)})
    result = gate2.decide(good, inc, rule="time_first")
    assert result["promoted"] is True
    assert result["reason"].startswith("promoted [time_first]: free d - 0 SE +0.025 (>= 0); equal d +0.000 SE "
                                       "0.000 no drop")
    rule = result["rule"]
    assert rule["name"] == "time_first" and rule["free_gain"] is True and rule["equal"] == "no drop"
    assert rule["free_d_low"] == pytest.approx(0.025) and rule["equal_d"] == 0 and rule["equal_drop"] is False
    assert "free" not in rule  # the free arm is the judged one here, not a blocker
    # An equal gain cannot carry a flat free arm under min_gain 0.01 (equal_first would promote it).
    even = write_net(tmp_path / "e", {"equal": table(up), "free": table(base)})
    assert gate2.decide(even, inc, rule="equal_first")["promoted"] is True
    result = gate2.decide(even, inc, rule="time_first", min_gain=0.01)
    assert result["promoted"] is False and result["reason"].startswith("no free gain (d - 0 SE +0.000 below 0.01)")
    # An equal drop blocks a free gain.
    blocked = write_net(tmp_path / "b", {"equal": table([0.0] * 200), "free": table(up)})
    result = gate2.decide(blocked, inc, rule="time_first")
    assert result["arms"]["equal"]["drop"] is True and result["rule"]["equal"] == "drop in equal"
    assert result["promoted"] is False and result["reason"].startswith("drop in equal [time_first]")
    # A free drop is named before the gain test.
    worse = write_net(tmp_path / "w", {"equal": table(base), "free": table([0.0] * 200)})
    assert gate2.decide(worse, inc, rule="time_first")["reason"].startswith("drop in free [time_first]")


def test_time_first_needs_both_arms_complete_and_merged(tmp_path):
    base = [1.0, 0.0] * 100
    up = table([1.0 if i % 2 and i < 10 else s for i, s in enumerate(base)])
    inc = write_net(tmp_path / "i", {"equal": table(base), "free": table(base)})
    short_free = write_net(tmp_path / "sf", {"equal": table(base), "free": table([1.0] * 100)})
    assert gate2.decide(short_free, inc, rule="time_first")["reason"].startswith(
        "incomplete: free 100 of 150 pairs [time_first]")
    short_equal = write_net(tmp_path / "se", {"equal": table(base[:100]), "free": up})
    result = gate2.decide(short_equal, inc, rule="time_first")
    assert result["promoted"] is False and result["reason"].startswith("incomplete: equal 100 of 150 pairs")
    no_equal = write_net(tmp_path / "ne", {"free": up})
    result = gate2.decide(no_equal, inc, rule="time_first")
    assert result["promoted"] is False and result["reason"].startswith("incomplete: candidate equal not merged")
    # An incumbent arm merged with 0 pairs blocks here (both arms must be compared), unlike equal_first's free arm.
    inc0 = write_net(tmp_path / "i0", {"equal": table(base)})
    write_empty_arm(inc0, "free")
    cand = write_net(tmp_path / "c", {"equal": table(base), "free": up})
    result = gate2.decide(cand, inc0, rule="time_first")
    assert result["promoted"] is False and result["reason"].startswith("missing: incumbent free merged with 0 pairs")
    inc1 = write_net(tmp_path / "i1", {"free": table(base)})
    write_empty_arm(inc1, "equal")
    result = gate2.decide(cand, inc1, rule="time_first")
    assert result["promoted"] is False and result["reason"].startswith("missing: incumbent equal merged with 0 pairs")
    with pytest.raises(ValueError):
        gate2.decide(cand, inc, rule="time_first", arms=("equal",))


def test_time_first_z_and_the_cli(tmp_path):
    base = [1.0, 0.0] * 100
    up = write_net(tmp_path / "u", {"equal": table(base),
                                    "free": table([1.0 if i % 2 and i < 10 else s for i, s in enumerate(base)])})
    flat = write_net(tmp_path / "f", {"equal": table(base), "free": table(base)})
    se = gate2.compare(gate2.read_pairs(up, "free"), gate2.read_pairs(flat, "free"))["se"]
    result = gate2.decide(up, flat, rule="time_first", promote_z=1.645)
    assert result["rule"]["free_d_low"] == pytest.approx(0.025 - 1.645 * se, abs=1e-6) and result["promoted"]
    assert gate2.decide(up, flat, rule="time_first", promote_z=3)["promoted"] is False
    run = [sys.executable, "-m", "hivemind.gate2", "decide", str(up), str(flat), "--rule", "time_first",
           "--min-gain", "0.01", "--promote-z", "1"]
    out = json.loads(subprocess.run(run, capture_output=True, text=True, check=True).stdout)
    assert out["rule"]["name"] == "time_first" and out["rule"]["min_gain"] == 0.01 and out["rule"]["promote_z"] == 1
    assert out["promoted"] is (0.025 - se >= 0.01)


def test_the_other_rules_are_unchanged_by_time_first(tmp_path):
    cand, inc = league1_it2(tmp_path)
    assert set(gate2.decide(cand, inc, rule="equal_first")["rule"]) == {
        "name", "min_gain", "promote_z", "equal_d_low", "equal_gain", "free"}
    assert "free" in gate2.decide(cand, inc, rule="sprt")["rule"]
