"""FICS bughouse BPGN reader (hivemind.data.bpgn): parsing, the real-rules
check, the engine's planes and the HDST v3 chunks. No download: the games
are inline (game 3141831 as printed at https://ccif.sourceforge.net/examples.html,
and small hand-made games)."""
import bz2
import json
import subprocess

import chess
import numpy as np
import pytest
import torch
from chess.variant import CrazyhouseBoard

from hivemind import wide
from hivemind.constants import NUM_CLOCKED_CHANNELS_PER_BOARD, NUM_WIDE_CHANNELS
from hivemind.data import bpgn
from hivemind.distill.data import DistillDataset, chunk_problem, read_chunk
from hivemind.domain.board2planes import board2planes
from hivemind.domain.wide_planes import SEATS, extend_planes, format_seat_arrivals, relative_order
from hivemind.paths import PROJECT_ROOT

N = NUM_CLOCKED_CHANNELS_PER_BOARD

SAMPLE = """[Event "FICS rated bughouse game"]\r
[Site "FICS - freechess.org"]\r
[Date "2014.12.22"]\r
[Time "06:14:57"]\r
[BughouseDBGameNo "3141831"]\r
[WhiteA "crankinhaus"][WhiteAElo "1719"]\r
[BlackA "XrayVizion"][BlackAElo "1690"]\r
[WhiteB "nonspiego"][WhiteBElo "1911"]\r
[BlackB "jesusga"][BlackBElo "1806"]\r
[TimeControl "120+0"]\r
[Lag "241 211 123 615 296 164 172 475 205 125 250 119 138 470 61 514\r
      236 73 262 301 265 59 544 184 60 386 424 121 153 118 132 62 122 143\r
      242 71 119 110 118 293 118 239 123 118 126"]\r
[Result "1-0"]\r
\r
{C:This is game number 3141831 at http://www.bughouse-db.org}\r
1A. d4{117.674} 1a. Nf6{119.900} 1B. e4{116.768} 2A. Nc3{117.529}\r
1b. Nf6{119.900} 2a. d5{119.169} 2B. e5{115.812} 3A. Bf4{117.429}\r
3a. Nc6{118.489} 2b. Ne4{118.579} 4A. e3{117.037} 3B. Nc3{115.402}\r
4a. e6{118.162} 5A. Nf3{116.743} 5a. Bd6{116.998} 6A. Bb5{116.643}\r
3b. Nxf2{116.136} 6a. Bxf4{116.230} 4B. Kxf2{114.646} 7A. exf4{116.355}\r
4b. d6{115.401} 7a. Bd7{114.939} 8A. Bxc6{116.255} 5B. exd6{113.376}\r
8a. Bxc6{114.471} 9A. Ne5{115.982} 5b. N@g4+{113.279} 6B. Qxg4{111.634}\r
6b. Bxg4{113.052} 7B. dxc7{110.629} 7b. B@b6+{111.955} 9a. P@h6{107.102}\r
8B. B@e3{108.304} 8b. Bxc7{111.065} 10A. Nxf7{111.307} 10a. Kxf7{106.205}\r
9B. N@g5{102.356} 9b. P@f6{108.746} 10B. Nxf7{101.055} 10b. Kxf7{108.646}\r
11B. B@e2{100.107} 11A. N@e5+{103.179} 11b. Be6{105.186} 12B. d4{95.280}\r
12b. Nc6{103.219}\r
{nonspiego resigns} 1-0\r
"""

NAMES = {"Aw": "wa", "Ab": "ba", "Bw": "wb", "Bb": "bb"}


def make_game(moves, result, termination, control="120+0", event="FICS rated bughouse game",
              elos=(1800, 1800, 1800, 1800), think=1.0):
    """BPGN text for `moves` [(label "A"/"a"/"B"/"b", san)], every move taking
    `think` seconds of the mover's clock."""
    base = float(control.split("+")[0])
    clock = {label: base for label in "AaBb"}
    numbers = {label: 0 for label in "AaBb"}
    text = []
    for label, san in moves:
        clock[label] -= think
        numbers[label.upper()] += 1 if label.isupper() else 0
        number = numbers[label.upper()] if label.isupper() else numbers[label.upper()]
        text.append(f"{number}{label}. {san}{{{clock[label]:.3f}}}")
    tags = [f'[Event "{event}"]', '[Site "FICS - freechess.org"]', '[BughouseDBGameNo "1"]']
    for (tag, seat), elo in zip((("WhiteA", "Aw"), ("BlackA", "Ab"), ("WhiteB", "Bw"), ("BlackB", "Bb")), elos):
        tags.append(f'[{tag} "{NAMES[seat]}"][{tag}Elo "{elo}"]')
    tags += [f'[TimeControl "{control}"]', '[Lag "1 2 3"]', f'[Result "{result}"]']
    epilogue = f"{{{termination}}} " if termination else ""
    return "\n".join(tags) + "\n\n" + " ".join(text) + f"\n{epilogue}{result}\n"


def game_of(text):
    games = bpgn.parse_bpgn(text)
    assert len(games) == 1
    return games[0]


def check(text, **options):
    return bpgn.check_game(game_of(text), bpgn.Options(**options))


SCHOLAR = [("A", "e4"), ("a", "e5"), ("A", "Bc4"), ("a", "Nc6"), ("A", "Qh5"), ("a", "Nf6"), ("A", "Qxf7#")]
FOOL = [("A", "f3"), ("a", "e5"), ("A", "g4"), ("a", "Qh4+")]
SHUFFLE = [("A", "Nf3"), ("a", "Nf6"), ("A", "Ng1"), ("a", "Ng8")] * 2


# ---- parsing ----------------------------------------------------------------

def test_the_ccif_sample_parses_with_tags_clocks_lag_and_termination():
    game = bpgn.parse_movetext(game_of(SAMPLE))
    assert game.tags["BughouseDBGameNo"] == "3141831"
    assert game.tags["WhiteB"] == "nonspiego" and bpgn.ratings(game.tags)["Bw"] == 1911
    assert bpgn.time_control(game.tags) == (120_000, 0)
    assert len(game.lag_ms) == 45 and game.lag_ms[:3] == [241, 211, 123]
    assert len(game.moves) == 45
    first, last = game.moves[0], game.moves[-1]
    assert (first.board, first.color, first.san, first.clock_s) == (0, chess.WHITE, "d4", 117.674)
    assert (last.board, last.color, last.number, last.san) == (1, chess.BLACK, 12, "Nc6")
    assert game.moves[26].san == "N@g4+"
    assert game.result == "1-0" and game.termination == "nonspiego resigns"
    assert any(c.startswith("C:This is game number 3141831") for c in game.comments)


def test_several_games_and_bz2_files_are_read(tmp_path):
    text = SAMPLE + "\r\n" + make_game(SCHOLAR, "1-0", "ba checkmated")
    path = tmp_path / "export.bpgn.bz2"
    path.write_bytes(bz2.compress(text.encode("latin-1")))
    games = bpgn.read_games(path)
    assert [g.tags["BughouseDBGameNo"] for g in games] == ["3141831", "1"]


def test_terminations_are_classified_and_unreal_ones_named():
    cases = {
        "nonspiego resigns": ("resign", "nonspiego", True),
        "XrayVizion checkmated": ("checkmate", "XrayVizion", True),
        "jesusga forfeits on time": ("flag", "jesusga", True),
        "Game drawn by repetition": ("repetition", None, True),
        "Game drawn because both players ran out of time": ("both_flag", None, True),
        "jesusga forfeits by disconnection": ("disconnection", "jesusga", False),
        "Game aborted by mutual agreement": ("abort", None, False),
        "Game drawn by mutual agreement": ("agreement", None, False),
        "jesusga ran out of time and nonspiego has no material to mate": ("flag_no_material", "jesusga", False),
        "Game adjourned by mutual agreement": ("adjourn", None, False),
        "something else": ("unknown", None, False),
    }
    for text, expected in cases.items():
        assert bpgn.classify_termination(text) == expected, text


# ---- the real rules ---------------------------------------------------------

def test_a_drop_blockable_check_is_never_mate_but_contact_and_double_checks_are():
    back_rank = CrazyhouseBoard("6k1/8/8/8/8/8/6PP/r6K w - - 0 1")
    assert back_rank.is_check() and not any(back_rank.generate_legal_moves())
    assert not bpgn.is_real_mate(back_rank)            # a drop on b1..g1 would block
    contact = CrazyhouseBoard("6k1/8/8/8/8/5p2/6q1/7K w - - 0 1")
    assert bpgn.is_real_mate(contact)
    knight = CrazyhouseBoard("6k1/8/8/8/8/8/5nPP/6RK w - - 0 1")
    assert bpgn.is_real_mate(knight)                   # smothered: a knight check is never blockable


def test_the_sample_and_a_real_mate_are_accepted():
    reason, replay = check(SAMPLE)
    assert reason is None and replay.winner == 0 and replay.termination == "resign"
    # 3b. Nxf2 (black on B) takes a pawn to its partner, white on A.
    landing = next(l for l in replay.landings if l.index == 16)
    assert (bpgn.SEATS[landing.seat], landing.piece) == ("Aw", chess.PAWN)
    reason, replay = check(make_game(SCHOLAR, "1-0", "ba checkmated"))
    assert reason is None and replay.winner == 0


def test_a_checkmate_that_a_drop_could_block_is_rejected():
    # Fool's mate: Qh4 checks along h4-g3-f2-e1, two empty squares to drop on.
    assert check(make_game(FOOL, "0-1", "wa checkmated"))[0] == "mate_not_real"
    assert check(make_game(FOOL, "0-1", "wa resigns"))[0] is None


def test_results_that_contradict_the_real_rules_are_rejected():
    assert check(make_game(SCHOLAR, "0-1", "ba checkmated"))[0] == "result_contradicts"
    assert check(make_game(SCHOLAR, "1-0", "wa checkmated"))[0] == "mate_not_real"
    played_on = SCHOLAR + [("B", "e4")]
    assert check(make_game(played_on, "1-0", "bb resigns"))[0] == "mate_before_end"
    # A resignation on the move that mated is the mate's result.
    assert check(make_game(SCHOLAR, "0-1", "wa resigns"))[0] == "result_contradicts"
    # A flag needs the flagged seat on turn.
    assert check(make_game(FOOL, "1-0", "ba forfeits on time"))[0] == "result_contradicts"
    assert check(make_game(FOOL, "0-1", "wa forfeits on time"))[0] is None


def test_repetition_is_board_only_never_reset_and_ends_the_game():
    assert check(make_game(SHUFFLE, "1/2-1/2", "Game drawn by repetition"))[0] is None
    assert check(make_game(SHUFFLE + [("A", "e4")], "1-0", "ba resigns"))[0] == "repetition_before_end"
    assert check(make_game(SHUFFLE + [("A", "e4")], "1-0", "ba resigns"),
                 repetition_check=False)[0] is None
    # Pockets do not count: the same shuffle with a capture on B in between
    # (a pawn reaching A's pocket) still repeats.
    captured = SHUFFLE[:4] + [("B", "e4"), ("b", "d5"), ("B", "exd5")] + SHUFFLE[4:]
    assert check(make_game(captured, "1/2-1/2", "Game drawn by repetition"))[0] is None
    assert check(make_game(SHUFFLE[:4], "1/2-1/2", "Game drawn by repetition"))[0] == "repetition_not_real"


def test_endings_and_games_real_rules_lack_or_filters_refuse():
    moves = [("A", "e4"), ("a", "e5")]
    assert check(make_game(moves, "1-0", "ba forfeits by disconnection"))[0] == "termination:disconnection"
    assert check(make_game(moves, "1/2-1/2", "Game drawn by mutual agreement"))[0] == "termination:agreement"
    assert check(make_game(moves, "*", "Game aborted by mutual agreement"))[0] == "result_unknown"
    assert check(make_game(moves, "1-0", "ba wins by adjudication"))[0] == "termination:adjudication"
    assert check(make_game(moves, "1-0", None))[0] == "termination_unknown"
    assert check(make_game(moves, "1-0", "ba resigns", event="FICS unrated bughouse game"))[0] == "unrated"
    assert check(make_game(moves, "1-0", "ba resigns", event="FICS unrated bughouse game"),
                 rated_only=False)[0] is None
    assert check(make_game(moves, "1-0", "ba resigns", elos=(2000, 1500, 2000, 2000)),
                 min_rating=1600)[0] == "rating"
    assert check(make_game(moves, "1-0", "ba resigns"), time_controls=("180+0",))[0] == "time_control"
    no_clock = make_game(moves, "1-0", "ba resigns").replace("{119.000}", "", 1)
    assert check(no_clock)[0] == "no_clocks"
    assert check(make_game([("A", "e4"), ("A", "d4")], "1-0", "ba resigns"))[0].startswith("turn")
    assert check(make_game([("A", "e5")], "1-0", "ba resigns"))[0].startswith("illegal")


# ---- planes and records -----------------------------------------------------

def records_of(text, **options):
    game = game_of(text)
    opts = bpgn.Options(**options)
    reason, replay = bpgn.check_game(game, opts)
    assert reason is None
    seen = []
    records = bpgn.game_records(game, replay, opts, on_record=lambda b, t, r: seen.append((b.__copy__(), t, r)))
    return game, replay, records, seen


def test_the_encoder_is_board2planes_where_python_chess_and_fairy_agree():
    """Everything but en passant (Fairy keeps it only when a pawn can take),
    the repetition planes (board-only count), the sit plane and the clock
    planes equals hivemind.domain.board2planes."""
    differ = {24, 31, 35, 36}
    for board, team in wide.random_positions(40, seed=3):
        ours = bpgn.encode_planes(board, team, 0.0, 0.0, True, [1, 1])
        theirs = board2planes(board, team)
        for block in range(2):
            for channel in range(37):
                if channel not in differ:
                    np.testing.assert_array_equal(ours[block * N + channel], theirs[block * 37 + channel])


def test_records_carry_the_move_the_outcome_and_the_clocks():
    game, replay, records, seen = records_of(SAMPLE)
    assert len(records) == 45
    first = records[0]
    # White on A plays d4 at 2.326 s; the white team's view.
    np.testing.assert_array_equal(first.seat_clocks_ms, [117_674, 120_000, 120_000, 120_000 - 2_326])
    np.testing.assert_array_equal(first.elapsed_ms, [2_326, 2_326])
    indices, probabilities = first.policy[0]
    assert probabilities.count(1.0) == 1 and indices[-1] == 0          # the pass is listed, never labelled
    assert indices[probabilities.index(1.0)] == bpgn.policy_index(chess.Move.from_uci("d2d4"), chess.WHITE)
    assert first.policy[1] == ([], [])
    assert first.outcome == 1 and first.wdl == (0.0, 0.0, 1.0) and first.value == 1.0
    assert first.moves_left == -1.0                                      # resigned: no game length
    black = records[1]                                                    # 1a. Nf6, the black team
    assert black.outcome == -1 and black.policy[1] == ([], [])
    assert black.policy[0][0][black.policy[0][1].index(1.0)] == \
        bpgn.policy_index(chess.Move.from_uci("g8f6"), chess.BLACK)
    # Sit plane 1 for every team (SitPlane always), as the real-rules engine encodes.
    assert all(r.plane_values[31] == 1 and r.plane_values[N + 31] == 1 for r in records)
    # 3b. Nxf2 (record 16; black on B plays for the white team) sends a pawn
    # to its partner Aw at 8.462 s on B's clocks: an arrival (ours A) for it
    # and for 6A. Bb5
    # at 6.359 s, and a recent landing for 7A. exf4 (record 19), whose
    # 7.415 s on A's clocks is "before" it: the drift counts as 0 ms ago.
    assert seen[15][1] == chess.WHITE and records[15].arrivals[0] == 1
    assert seen[16][1] == chess.WHITE and records[16].arrivals[0] == 1
    assert records[19].recent_landed[0] == 1 and records[19].plane_values[12] == np.float16(1 / 16)


def test_mated_games_have_moves_left_and_policy_indices_mirror_for_black():
    _, _, records, _ = records_of(make_game(SCHOLAR, "1-0", "ba checkmated"))
    assert [round(float(r.moves_left), 2) for r in records] == [0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01]
    assert bpgn.policy_index(chess.Move.from_uci("e7e5"), chess.BLACK) == \
        bpgn.policy_index(chess.Move.from_uci("e2e4"), chess.WHITE)
    assert bpgn.policy_index(chess.Move(chess.E2, chess.E2, drop=chess.KNIGHT), chess.WHITE) > 0
    assert bpgn.policy_index(chess.Move.from_uci("a7a8r"), chess.WHITE) == -1
    assert bpgn.policy_index(chess.Move.from_uci("a7a8q"), chess.WHITE) == \
        bpgn.policy_index(chess.Move.from_uci("a7a8"), chess.WHITE)


def test_lead_and_speed_planes_follow_the_engine_formulas():
    times = {chess.WHITE: 100, chess.BLACK: 100}
    # White team ahead by ((Aw - Bw) + (Bb - Ab)) / 2 = (10 s + 10 s) / 2 = 10 s = 100 moves.
    clocks = [60_000, 50_000, 50_000, 60_000]
    value = bpgn.lead_plane_value(clocks, chess.WHITE, times)
    assert value == pytest.approx(np.log2(101) / 10, abs=1e-6)
    assert bpgn.lead_plane_value(clocks, chess.BLACK, times) == -value
    assert bpgn.lead_plane_value([1, 0, 0, 0], chess.WHITE, times) == 0.0     # 1 // 2 truncates to 0
    assert bpgn.speed_plane_value(chess.WHITE, {chess.WHITE: 400, chess.BLACK: 100}) == pytest.approx(0.4)
    assert bpgn.speed_plane_value(chess.WHITE, {chess.WHITE: 1, chess.BLACK: 10_000}) == -1.0


def test_board_swap_equals_converting_the_game_with_the_boards_relabelled():
    """theory/08 5.1 #12: a board-swap augmentation must swap the clocks
    and timing too. The swapped records equal those of the same game with
    A and B exchanged (tags, labels and the result, from WhiteA's side)."""
    text = SAMPLE
    swapped_text = (text.replace("A. ", "#X. ").replace("a. ", "#x. ").replace("B. ", "A. ")
                    .replace("b. ", "a. ").replace("#X. ", "B. ").replace("#x. ", "b. ")
                    .replace("[WhiteA ", "[#W ").replace("[WhiteAElo", "[#WElo")
                    .replace("[BlackA ", "[#B ").replace("[BlackAElo", "[#BElo")
                    .replace("[WhiteB ", "[WhiteA ").replace("[WhiteBElo", "[WhiteAElo")
                    .replace("[BlackB ", "[BlackA ").replace("[BlackBElo", "[BlackAElo")
                    .replace("[#W ", "[WhiteB ").replace("[#WElo", "[WhiteBElo")
                    .replace("[#B ", "[BlackB ").replace("[#BElo", "[BlackBElo")
                    .replace('[Result "1-0"]', '[Result "0-1"]').replace("} 1-0", "} 0-1"))
    _, _, records, _ = records_of(text, board_swap=True)
    _, _, relabelled, _ = records_of(swapped_text)
    swapped = records[1::2]
    assert len(swapped) == len(relabelled) == 45
    for ours, theirs in zip(swapped, relabelled):
        np.testing.assert_array_equal(ours.plane_bits, theirs.plane_bits)
        np.testing.assert_array_equal(ours.plane_values, theirs.plane_values)
        assert ours.policy == theirs.policy and ours.outcome == theirs.outcome
        for name in ("seat_clocks_ms", "elapsed_ms", "recent_landed", "arrivals"):
            np.testing.assert_array_equal(getattr(ours, name), getattr(theirs, name), err_msg=name)


def test_chunks_read_back_through_the_trainers_reader_narrow_and_wide(tmp_path):
    _, _, records, _ = records_of(SAMPLE)
    bpgn.write_chunk(tmp_path / "human_0.dst", records)
    assert chunk_problem(tmp_path / "human_0.dst") is None
    narrow = read_chunk(tmp_path / "human_0.dst")
    assert narrow["plane_values"].shape == (45, 2 * N)
    np.testing.assert_array_equal(narrow["seat_clocks_ms"], np.stack([r.seat_clocks_ms for r in records]))
    np.testing.assert_array_equal(narrow["outcome"], [r.outcome for r in records])
    assert narrow["has_arrivals"].all()
    wide_chunk = read_chunk(tmp_path / "human_0.dst", layout="wide")
    expected = extend_planes(narrow["plane_values"].astype(np.float32), narrow["seat_clocks_ms"],
                             narrow["elapsed_ms"], narrow["recent_landed"])
    np.testing.assert_allclose(wide_chunk["plane_values"].astype(np.float32), expected, atol=1e-3)
    dataset = DistillDataset([wide_chunk], torch.device("cpu"), source=2)
    batch = dataset.batch(torch.arange(4))
    assert batch["planes"].shape == (4, NUM_WIDE_CHANNELS, 8, 8)
    target, legal, mask = batch["policy"][0]
    assert mask.tolist() == [True, True, False, True]                     # record 2 is 1B. e4
    assert (target.max(1).values[mask] == 1).all() and legal[mask][:, 0].all()


def test_cli_check_and_convert(tmp_path, capsys):
    path = tmp_path / "games.bpgn"
    path.write_text(SAMPLE + "\n" + make_game(FOOL, "0-1", "wa checkmated")
                    + "\n" + make_game(SCHOLAR, "1-0", "ba checkmated"), encoding="latin-1")
    assert bpgn.main(["check", str(path)]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["games"] == 3 and stats["accepted"] == 2 and stats["rejected"] == {"mate_not_real": 1}
    assert bpgn.main(["convert", str(path), "--out", str(tmp_path / "out"), "--chunk-positions", "40"]) == 0
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["records"] == 52 and manifest["chunks"] == 2 and manifest["options"]["sit_plane"] == "always"
    assert sorted(p.name for p in (tmp_path / "out").glob("*.dst")) == ["human_0.dst", "human_1.dst"]
    with pytest.raises(SystemExit):
        bpgn.main(["convert", str(path), "--out", str(tmp_path / "out")])


def _engine():
    for name in ("build-ninja", "build-x8"):
        engine = PROJECT_ROOT / "engine" / name / "hivemind"
        if engine.is_file():
            usage = subprocess.run([str(engine), "dumpplanes"], capture_output=True, text=True).stderr
            if "--wide-planes" in usage:
                return engine
    return None


def test_planes_equal_the_engines_encoder(tmp_path):
    """The records' 130 planes (78 + the wide extras the reader builds from
    the timing block) against the C++ encoder (`hivemind dumpplanes
    --wide-planes true`, a durative clock from the four seat clocks, both
    teams at 100 ms, sit plane = lead > 0). Skipped without an engine build.
    Not compared: last move, en passant and repetition planes, which a FEN
    line cannot carry."""
    engine = _engine()
    if engine is None:
        pytest.skip("no wave 2b engine build")
    options = dict(speed_plane="fixed", sit_plane="lead")
    _, replay, records, seen = records_of(SAMPLE, **options)
    lines = []
    for index, (board, team, record) in enumerate(seen):
        fen_a, fen_b = board.fen()
        seats = [SEATS.index(name) for name in relative_order(team)]
        absolute = [0] * 4
        for position, seat in enumerate(seats):
            absolute[seat] = int(record.seat_clocks_ms[position])
        now = replay.times_ms[index]
        landings = [(SEATS[l.seat], chess.piece_symbol(l.piece).upper(), max(0, now - l.time_ms))
                    for l in replay.landings if l.index < index and max(0, now - l.time_ms) < 5000]
        lines.append(f"{fen_a};{fen_b};{'w' if team == chess.WHITE else 'b'};0;"
                     f"{' '.join(map(str, absolute))};{int(record.elapsed_ms[0])} {int(record.elapsed_ms[1])};"
                     f"{format_seat_arrivals(landings)}")
    (tmp_path / "fens.txt").write_text("\n".join(lines) + "\n")
    subprocess.run([str(engine), "dumpplanes", "--fens", str(tmp_path / "fens.txt"), "--output",
                    str(tmp_path / "planes.bin"), "--wide-planes", "true"], check=True, capture_output=True)
    theirs = np.fromfile(tmp_path / "planes.bin", np.float32).reshape(-1, NUM_WIDE_CHANNELS, 8, 8)
    assert len(theirs) == len(records)
    bpgn.write_chunk(tmp_path / "c.dst", records)
    dataset = DistillDataset([read_chunk(tmp_path / "c.dst", layout="wide")], torch.device("cpu"))
    ours = dataset.planes(torch.arange(len(records))).numpy()
    width = NUM_WIDE_CHANNELS // 2
    skip = {24, 32, 33, 35, 36}
    for block in range(2):
        for channel in range(width):
            if channel in skip:
                continue
            plane = block * width + channel
            np.testing.assert_allclose(ours[:, plane], theirs[:, plane], atol=2e-3,
                                       err_msg=f"block {block} channel {channel}")


def test_the_hivemind_cli_dispatches_bpgn(tmp_path, capsys):
    from hivemind.cli import main as cli_main

    path = tmp_path / "games.bpgn"
    path.write_text(SAMPLE, encoding="latin-1")
    assert cli_main(["bpgn", "check", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["accepted"] == 1


# ---- distill-train --human-data ---------------------------------------------

FORK = PROJECT_ROOT


@pytest.fixture(scope="module")
def base_train(tmp_path_factory):
    """distill/train.py before the --human-data hook (the parent of the commit
    that brought it in, 625f97f, or HEAD while it is uncommitted), as a module."""
    import importlib.util

    try:
        # The oldest commit whose train.py has the flag (git log -S finds where it appeared).
        shas = subprocess.run(["git", "log", "--format=%H", "-S", '"--human-data"', "--",
                               "src/hivemind/distill/train.py"], cwd=FORK, capture_output=True, text=True,
                              check=True).stdout.split()
        sha = shas[-1] if shas else ""
        source = subprocess.run(["git", "show", f"{sha + '^' if sha else 'HEAD'}:src/hivemind/distill/train.py"],
                                cwd=FORK, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("the fork's git history is not available")
    path = tmp_path_factory.mktemp("base") / "base_train.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("base_train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _chunks(tmp_path):
    _, _, records, _ = records_of(SAMPLE)
    _, _, more, _ = records_of(make_game(SCHOLAR, "1-0", "ba checkmated"))
    (tmp_path / "search").mkdir()
    (tmp_path / "human").mkdir()
    bpgn.write_chunk(tmp_path / "search" / "a.dst", records)
    bpgn.write_chunk(tmp_path / "search" / "b.dst", records[:20] + more)
    bpgn.write_chunk(tmp_path / "human" / "human_0.dst", more + records)
    return tmp_path / "search", tmp_path / "human"


def _common(search, tmp_path):
    return ["--search-data", str(search / "a.dst"), "--search-val", str(search / "b.dst"),
            "--search-fraction", "1", "--size", "twin-s", "--batch-size", "16", "--steps", "3",
            "--eval-every", "3", "--eval-batch-size", "32", "--train-probe", "0", "--no-compile",
            "--seed", "5", "--export", "last"]


def test_without_human_data_a_training_run_is_bit_identical(base_train, tmp_path, monkeypatch):
    from hivemind.distill import train

    search, _ = _chunks(tmp_path)
    runs = {"base": (base_train, []), "new": (train, []), "new0": (train, ["--human-weight", "0"])}
    for name, (module, flags) in runs.items():
        monkeypatch.setattr(module, "export", lambda *args, **kwargs: None)
        monkeypatch.setattr("sys.argv", ["distill-train", *_common(search, tmp_path), *flags,
                                         "--out", str(tmp_path / name)])
        module.main()
    reference = torch.load(tmp_path / "base" / "last.pt", map_location="cpu", weights_only=True)["model"]
    strip = lambda name: [{k: v for k, v in h.items() if k != "seconds"}
                          for h in json.loads((tmp_path / name / "history.json").read_text())]
    for name in ("new", "new0"):
        state = torch.load(tmp_path / name / "last.pt", map_location="cpu", weights_only=True)["model"]
        assert state.keys() == reference.keys() and all(torch.equal(state[k], reference[k]) for k in state)
        assert strip(name) == strip("base")


def test_human_data_trains_as_its_own_weighted_group(tmp_path, monkeypatch, capsys):
    from hivemind.architectures.twin_board import get_twin_board_model
    from hivemind.distill import train

    search, human = _chunks(tmp_path)
    monkeypatch.setattr(train, "export", lambda *args, **kwargs: None)
    base = ["distill-train", *_common(search, tmp_path), "--out", str(tmp_path / "out")]
    for flags in (["--human-data", str(human)], ["--human-weight", "0.5"],
                  ["--human-data", str(human), "--human-weight", "0.5", "--human-fraction", "0.01"]):
        monkeypatch.setattr("sys.argv", [*base, *flags])
        with pytest.raises(SystemExit):
            train.main()
    monkeypatch.setattr("sys.argv", [*base, "--human-data", str(human), "--human-weight", "0.5"])
    train.main()
    assert "human 1 chunks (52 positions), 2 rows added to each batch, weight 0.5" in capsys.readouterr().out
    assert (tmp_path / "out" / "last.pt").is_file()
    # The human group is normalised on its own and weighted; its rows never
    # count as search rows, and the q blend leaves their outcome alone.
    chunk = read_chunk(human / "human_0.dst")
    rows = DistillDataset([chunk], torch.device("cpu"), source=2).batch(torch.arange(8))
    assert not train.q_blend_rows(rows).any()
    torch.manual_seed(0)
    net = get_twin_board_model("twin-s").eval()
    terms = {name: 1.0 for name in ("policy_a", "policy_b", "wdl", "value", "moves_left")}
    with_human = {"raw": terms, "search": terms, "human": {k: 0.5 * v for k, v in terms.items()}}
    total, _, _ = train.losses(net, rows, with_human)
    # (audit 2026-11-29: the human rows' pass is out of the policy loss, so the flat reference takes it out too)
    no_pass = dict(rows, policy=train.human_non_pass(rows["policy"], rows["source"]))
    flat, _, _ = train.losses(net, no_pass, {"raw": terms, "search": terms})
    torch.testing.assert_close(total, 0.5 * flat)


def test_human_rows_never_teach_the_pass(tmp_path):
    """audit 2026-11-29: a BPGN record's target is one-hot on the move played with the pass legal, so under --train-heads
    all every human row would push P(pass) toward 0 ("never wait"). The pass is out of human rows' policy loss;
    every other row is exactly as before."""
    from hivemind.architectures.twin_board import get_twin_board_model
    from hivemind.distill import train

    _, human = _chunks(tmp_path)
    chunk = read_chunk(human / "human_0.dst")
    rows = DistillDataset([chunk], torch.device("cpu"), source=2).batch(torch.arange(8))
    assert any(bool(legal[:, train.PASS_INDEX].any()) for _, legal, _ in rows["policy"])
    out = train.human_non_pass(rows["policy"], rows["source"])
    for (target, legal, mask), (t2, l2, m2) in zip(rows["policy"], out):
        assert not l2[m2, train.PASS_INDEX].any() and (t2[:, train.PASS_INDEX] == 0).all()
    search = dict(rows, source=torch.ones_like(rows["source"]))
    for before, after in zip(search["policy"], train.human_non_pass(search["policy"], search["source"])):
        assert all(torch.equal(a, b) for a, b in zip(before, after))
    # the pass logit gets no gradient from human rows under the default --train-heads all
    torch.manual_seed(0)
    net = get_twin_board_model("twin-s").train()
    kept = {}

    def keep(module, inputs, output):
        output.retain_grad()
        kept["out"] = output

    net.policy_head.register_forward_hook(keep)
    terms = {name: 1.0 for name in ("policy_a", "policy_b")}
    total, _, _ = train.losses(net, rows, {"raw": terms, "search": terms, "human": terms})
    total.backward()
    assert kept["out"].grad[:, 0].abs().max() == 0 and kept["out"].grad[:, 1:].abs().max() > 0
