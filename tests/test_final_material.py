"""Strength plan rank 7's other half (talisman docs/time_strength_runs.md section 10): the end-of-game
material/pocket head, its labels, distill-train --final-material-head and rl-loop's passthrough."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_time_strength import TINY, WIDE, planes, save_checkpoint, tiny  # noqa: E402
from test_trainer_extras import base, hook_args, run, segment  # noqa: E402,F401

from hivemind import trainer_extras  # noqa: E402
from hivemind.architectures.twin_board import load_twin_board_checkpoint  # noqa: E402
from hivemind.cli import rl_loop  # noqa: E402
from hivemind.distill import final_material, opp_reply, train  # noqa: E402
from hivemind.distill.data import chunk_paths, read_chunk  # noqa: E402


@pytest.fixture(scope="module")
def base_train(tmp_path_factory):
    return base("src/hivemind/distill/train.py", "material_base_train", tmp_path_factory)


# --- the head ---------------------------------------------------------------------------------

@pytest.mark.parametrize("variant", [{}, WIDE, {**WIDE, "wait_head": True, "think_gain": True, "opp_reply_head": True}])
def test_the_head_changes_no_output_and_is_training_only(variant):
    plain, headed = tiny(**variant), tiny(**variant, final_material_head=True)
    x = planes(plain)
    flat = lambda o: [o[0], *o[1], *o[2:]]  # noqa: E731
    with torch.no_grad():
        a, b = plain(x), headed(x)
        outputs, aux = headed.forward_with_aux(x, final_material=True)
    assert all(torch.equal(p, q) for p, q in zip(flat(a), flat(b))) and len(flat(a)) == len(flat(b))
    assert all(torch.equal(p, q) for p, q in zip(flat(a), flat(outputs)))
    assert aux["final_material"].shape == (5, 40) and not aux["final_material"].any()  # last layer starts at 0
    state = plain.state_dict()
    assert all(torch.equal(state[k], v) for k, v in headed.state_dict().items() if not k.startswith("final_material"))
    with pytest.raises(ValueError):
        plain.forward_with_aux(x, final_material=True)
    if variant.get("opp_reply_head"):
        _, both = headed.forward_with_aux(x, opp_reply=True, final_material=True)
        _, (opp_a, _) = headed.forward_with_opp_reply(x)
        assert torch.equal(both["opp_reply"][0], opp_a)


def test_the_head_is_swap_equivariant():
    model = tiny(**WIDE, final_material_head=True)
    torch.nn.init.normal_(model.final_material_head.body[-1].weight)
    x = planes(model)
    half = model.planes_per_board
    swapped = torch.cat((x[:, half:], x[:, :half]), dim=1)
    with torch.no_grad():
        out = model.forward_with_aux(x, final_material=True)[1]["final_material"]
        back = model.forward_with_aux(swapped, final_material=True)[1]["final_material"]
    assert torch.allclose(out[:, :20], back[:, 20:], atol=1e-5) and torch.allclose(out[:, 20:], back[:, :20], atol=1e-5)


def test_the_loader_and_the_export_drop_the_head(tmp_path):
    path = save_checkpoint(tmp_path / "plain.pt", tiny(**WIDE), {**TINY, **WIDE})
    headed, _, variant = load_twin_board_checkpoint(path, final_material_head=True)
    assert variant["final_material_head"] is True
    again = save_checkpoint(tmp_path / "headed.pt", headed, variant)
    assert load_twin_board_checkpoint(again)[0].final_material_head is not None
    dropped, _, dropped_variant = load_twin_board_checkpoint(again, final_material_head=False)
    assert dropped.final_material_head is None and "final_material_head" not in dropped_variant
    pytest.importorskip("onnxsim")
    save_checkpoint(tmp_path / "dropped.pt", dropped, dropped_variant)
    train.export(tmp_path, "twin-s", checkpoint_name="headed.pt", path=tmp_path / "headed.onnx")
    train.export(tmp_path, "twin-s", checkpoint_name="dropped.pt", path=tmp_path / "dropped.onnx")
    assert (tmp_path / "headed.onnx").read_bytes() == (tmp_path / "dropped.onnx").read_bytes()


# --- labels -----------------------------------------------------------------------------------

def test_counts_and_the_other_teams_frame():
    bits = np.zeros((1, 78), np.int64)
    values = np.zeros((1, 78), np.float16)
    bits[0, 0] = 0xFF00                       # our 8 pawns on board A
    bits[0, 10] = 1 << 3                      # their queen on A
    bits[0, 39 + 1] = (1 << 1) | (1 << 6)     # our partner's two knights on B
    values[0, 12] = 3 / 16                    # three pawns in our pocket on A
    values[0, 39 + 21] = 1 / 16               # a queen in their pocket on B
    counts = final_material.board_counts(bits, values)[0]
    assert counts[0] == 8 and counts[9] == 1 and counts[10] == 3 and counts[20 + 1] == 2 and counts[20 + 19] == 1
    assert counts.sum() == 8 + 1 + 3 + 2 + 1
    other = final_material.swap_sides(counts[None])[0]
    assert other[5] == 8 and other[4] == 1 and other[15] == 3 and other[20 + 6] == 2 and other[20 + 14] == 1
    assert np.array_equal(final_material.swap_sides(other[None])[0], counts)
    assert final_material.last_records(np.array([1, 1, 1, 2, 2, 3])).tolist() == [2, 2, 2, 4, 4, 5]


def test_labels_on_the_fixture(segment):  # noqa: F811
    directory = segment / "train" / "seg00"
    summary = final_material.write_labels(directory)
    assert summary["records"] > 0 and summary["labelled"] > 0
    with np.load(directory / final_material.LABELS_NAME) as saved:
        label, mask, source = saved["label"], saved["mask"], saved["source"]
    games, teams = opp_reply.record_teams(segment / "train_run" / "seg00", len(mask))
    chunks = [read_chunk(p) for p in chunk_paths([directory])]
    bits = np.concatenate([c["plane_bits"] for c in chunks])
    values = np.concatenate([c["plane_values"] for c in chunks])
    wdl = np.concatenate([c["wdl"] for c in chunks])
    counts = final_material.board_counts(bits, values)
    for r in np.nonzero(mask)[0]:
        s = source[r]
        assert games[s] == games[r] and (s + 1 == len(games) or games[s + 1] != games[s]) and wdl[r].sum() > 0
        own = counts[s] if teams[s] == teams[r] else final_material.swap_sides(counts[s][None])[0]
        assert np.allclose(label[r].astype(np.float32) * final_material.SCALE, own, atol=1e-2)
    finished = wdl.sum(1) > 0
    assert np.array_equal(mask, finished & finished[final_material.last_records(games)])
    assert (source[~mask] == -1).all()
    assert final_material.write_labels(directory)["kept"]
    # The dataset's targets, and a dir without labels.
    path = chunk_paths([directory])[0]
    chunk = final_material.attach(path, read_chunk(path, layout="wide"))
    batch = final_material.dataset_class()([chunk], torch.device("cpu"), source=1).batch(torch.arange(8))
    assert torch.equal(batch["has_final_material"], torch.from_numpy(mask[:8]))
    assert torch.allclose(batch["final_material"], torch.from_numpy(label[:8].astype(np.float32)))
    bare = final_material.attach(segment / "train" / "seg01" / "x.dst", {"value": np.zeros(4)})
    assert bare["final_material"].shape == (4, 40) and not bare["has_final_material"].any()


def test_the_term_masks_unlabelled_rows():
    loss, valid = train.final_material_loss(torch.ones(3, 40), torch.zeros(3, 40), torch.tensor([True, False, True]))
    assert valid.tolist() == [1, 0, 1] and torch.allclose(loss, torch.ones(3))


def test_resumed_seat_clocks_deduplicates_replayed_and_longer_aborted_games(segment):  # noqa: F811
    from hivemind.cli.balance import record_games
    from hivemind.distill.timing import read_seat_rows
    directory = segment / "train" / "seg00"
    records_dir = segment / "train_run" / "seg00"
    seat = records_dir / "seat_clocks.tsv"
    lines = seat.read_text().splitlines()
    header, body = lines[0], lines[1:]
    base_games, base_teams = opp_reply.record_teams(records_dir, len(body))

    # Simulate an interrupted uncheckpointed tail starting at the last game (plus an extra trailing record
    # from a longer aborted playout) followed by a --resume replay of that final game.
    last_game = str(int(base_games[-1]))
    prefix = [ln for ln in body if ln.split("\t", 1)[0] != last_game]
    tail = [ln for ln in body if ln.split("\t", 1)[0] == last_game]
    extra_cols = tail[-1].split("\t")
    extra_cols[1] = str(int(extra_cols[1]) + 1)
    aborted_tail = [*tail, "\t".join(extra_cols)]
    seat.write_text("\n".join([header, *prefix, *aborted_tail, *tail]) + "\n")

    games, teams = opp_reply.record_teams(records_dir, len(body))
    assert np.array_equal(games, base_games) and np.array_equal(teams, base_teams)
    assert len(read_seat_rows(seat)["team"]) == len(body)
    assert record_games(seat) == (base_games - 1).tolist()
    summary = final_material.write_labels(directory, force=True)
    assert summary["records"] == len(body) and "kept" not in summary


# --- whole trainer runs -----------------------------------------------------------------------

def test_a_default_run_is_bit_identical_to_before(base_train, segment, tmp_path, monkeypatch):  # noqa: F811
    from test_trainer_extras import drop_seconds
    init = save_checkpoint(tmp_path / "init.pt", tiny(**WIDE), {**TINY, **WIDE})
    data, val = segment / "train" / "seg00", segment / "train" / "seg01"
    old, old_history = run(base_train, tmp_path, monkeypatch, "old", init, data, val)
    new, new_history = run(train, tmp_path, monkeypatch, "new", init, data, val)
    assert new["variant"] == old["variant"] and new["model"].keys() == old["model"].keys()
    assert all(torch.equal(new["model"][k], old["model"][k]) for k in old["model"])
    assert drop_seconds(new_history) == drop_seconds(old_history)
    assert not (data / final_material.LABELS_NAME).exists()


def test_the_head_trains_with_and_without_the_opp_reply_head(segment, tmp_path, monkeypatch):  # noqa: F811
    init = save_checkpoint(tmp_path / "init.pt", tiny(**WIDE), {**TINY, **WIDE})
    data, val = segment / "train" / "seg00", segment / "train" / "seg01"
    saved, history = run(train, tmp_path, monkeypatch, "fm", init, data, val, "--final-material-head")
    assert saved["variant"]["final_material_head"] is True and (val / final_material.LABELS_NAME).is_file()
    assert saved["model"]["final_material_head.body.2.weight"].abs().sum() > 0
    assert math.isfinite(history[-1]["search_final_material"]) and history[-1]["search_final_material"] > 0
    both, history = run(train, tmp_path, monkeypatch, "both", init, data, val, "--final-material-head",
                        "--final-material-weight", "0.3", "--opp-reply-head", "--train-heads", "strength")
    assert both["variant"]["final_material_head"] and both["variant"]["opp_reply_head"]
    assert all(torch.isfinite(v).all() for v in both["model"].values())
    assert math.isfinite(history[-1]["search_opp_reply"]) and math.isfinite(history[-1]["search_final_material"])


@pytest.mark.parametrize("flags", [["--final-material-weight", "0.2"],
                                   ["--final-material-head", "--final-material-weight", "-1"],
                                   ["--train-heads", "time", "--wait-head", "--final-material-head"]])
def test_trainer_refusals(segment, tmp_path, monkeypatch, flags):  # noqa: F811
    init = save_checkpoint(tmp_path / "init.pt", tiny(**WIDE), {**TINY, **WIDE})
    with pytest.raises(SystemExit):
        run(train, tmp_path, monkeypatch, "refused", init, segment / "train" / "seg00", segment / "train" / "seg01",
            *flags)


# --- rl-loop ----------------------------------------------------------------------------------

def test_hooks():
    args = hook_args("--final-material-head", "--final-material-weight", "0.2")
    assert trainer_extras.trainer_args(args) == ["--final-material-head", "--final-material-weight", "0.2"]
    assert trainer_extras.active(args) and trainer_extras.trainer_args(hook_args("--final-material-head")) == \
        ["--final-material-head"]
    for argv in (["--final-material-weight", "1"], ["--train-heads", "time", "--final-material-head"]):
        with pytest.raises(SystemExit):
            hook_args(*argv)


def test_rl_loop_passes_the_flag(tmp_path, monkeypatch):
    from test_rl_loop_search_balance import World
    on = World(tmp_path / "on", rl_loop, monkeypatch, final_material_head=True)
    on.loop().run(1, 1)
    command = next(c for c in on.commands if "distill-train" in c)
    assert command[-1:] == ["--final-material-head"]
    marker = json.loads((on.runs / "rl-it1" / "stages" / "train.done").read_text())
    assert marker["extras_trainer_args"] == ["--final-material-head"]
