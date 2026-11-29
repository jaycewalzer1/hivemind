"""rl-loop --engine-wait-head (talisman docs/time_strength_runs.md section 11): the engine side of the time-only run's
wait head. Off by default: Options, as_dict (markers, wave2.json) and every engine command are as before. On: the
selfplay and reanalyse commands get --wait-head true, the 100 ms tournament does not (it has no such option), and
wave2.json carries "wait_head": true for the gate's contender (UCI UseWaitHead)."""

import argparse
import json
import sys
from pathlib import Path

import pytest

from hivemind import gate2, wave2
from hivemind.cli import reanalyse, rl_loop

REAL = ["--wave2", "--real-rules", "--base-mix", "20000:1"]


def options(*argv):
    parser = argparse.ArgumentParser()
    wave2.add_arguments(parser)
    return wave2.from_args(parser.parse_args(list(argv)))


def test_off_by_default_changes_nothing():
    assert wave2.STOCK.engine_args() == [] and wave2.STOCK.is_stock
    assert "wait_head" not in wave2.STOCK.as_dict() and "wait_head" not in wave2.WAVE2.as_dict()
    real = options(*REAL)
    assert "--wait-head" not in real.engine_args() and "wait_head" not in real.as_dict()
    assert options(*REAL, "--engine-wait-head", "false") == real
    assert wave2.tournament_args(real.engine_args()) == real.engine_args()
    assert gate2.wave2_json(REAL) == real.as_dict()


def test_on_reaches_selfplay_and_wave2_json_not_the_tournament():
    on = options(*REAL, "--engine-wait-head", "true")
    args = on.engine_args()
    assert args[-2:] == ["--wait-head", "true"] and on.as_dict()["wait_head"] is True
    assert wave2.tournament_args(args) == options(*REAL).engine_args()
    assert gate2.wave2_json([*REAL, "--engine-wait-head", "true"])["wait_head"] is True
    # reanalyse (think labels) rebuilds the options from a segment marker: the flag comes back
    assert reanalyse.wave2_engine_args({"wave2": on.as_dict()}) == args
    assert reanalyse.wave2_engine_args({"wave2": options(*REAL).as_dict()}) == options(*REAL).engine_args()


def test_rl_loop_selfplay_gets_it_and_the_match_does_not(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).parent))
    from test_rl_loop_search_balance import World

    base = wave2.Options(base_mix=((20_000, 1.0),))
    on = World(tmp_path / "on", rl_loop, monkeypatch, wave2=True,
               wave2_options=wave2.Options(base_mix=((20_000, 1.0),), wait_head=True))
    on.loop().run(1, 1)
    off = World(tmp_path / "off", rl_loop, monkeypatch, wave2=True, wave2_options=base)
    off.loop().run(1, 1)
    selfplay = [c for c in on.commands if "selfplay" in c]
    match = [c for c in on.commands if "tournament" in c]
    assert selfplay and match
    assert all(c[c.index("--wait-head") + 1] == "true" for c in selfplay)
    assert not any("--wait-head" in c for c in match)
    assert not any("--wait-head" in c for c in off.commands)
    # Apart from the flag, the commands are the same.
    strip = [[a for i, a in enumerate(c) if not (a == "--wait-head" or (i and c[i - 1] == "--wait-head"))]
             for c in on.commands]
    assert json.dumps(strip).replace("/on/", "/x/") == json.dumps(off.commands).replace("/off/", "/x/")


@pytest.mark.parametrize("value", ["yes", "1"])
def test_bad_value_is_refused(value):
    with pytest.raises(SystemExit):
        options("--engine-wait-head", value)
