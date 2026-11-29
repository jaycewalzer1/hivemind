"""FICS bughouse BPGN games as supervised training chunks (strength plan rank 10).

The FICS bughouse database (http://www.bughouse-db.org/, yearly
`dl/export<year>.bpgn.bz2`) stores games in BPGN, the bughouse extension of
PGN. Sources for the format (read 2026-11-29):

* the CCIF examples page, https://ccif.sourceforge.net/examples.html, which
  prints game 3141831 of the database verbatim (tags, movetext, `Lag`);
* the export files themselves (2022 and 2025 were read for this module).

The original "BPGN standard" (bughouse.be/BPGN_Standard.txt, later
bughousedb.com/Lieven_BPGN_Standard.txt) is no longer reachable, so the
reader follows the files:

    [Event "FICS rated bughouse game"]       or "FICS unrated bughouse game"
    [WhiteA "name"][WhiteAElo "1719"]        two tags on one line
    [BlackA ...] [WhiteB ...] [BlackB ...]   with their Elo tags
    [TimeControl "120+0"]                    base seconds + increment seconds
    [Lag "241 211 ..."]                      one lag value (ms) per move, may wrap
    [Result "1-0"]                           from WhiteA's team's side
    {C:This is game number 3141831 at http://www.bughouse-db.org}
    1A. d4{117.674} 1a. Nf6{119.900} 1B. e4{116.768} ... N@g4+{113.279} ...
    {nonspiego resigns} 1-0

`1A.` is white on board A, `1a.` black on A, `1B.`/`1b.` board B; the brace
after a move is the mover's remaining clock in seconds after the move (three
decimals before about 2018, whole seconds later); `{C:...}` comments may
appear inside the movetext; the last plain comment is the termination
("X checkmated", "X resigns", "X forfeits on time", "X forfeits by
disconnection", "Game drawn by repetition", "X aborted ...", ...). The files
are latin-1 with CRLF line ends. The white team is WhiteA and BlackB.

What this module does:

1. `read_games` parses games (plain or .bz2 files).
2. `check_game` replays a game under the real rules (docs/real_rules.md) and
   says why it is unfit, or None: an illegal move, a termination the real
   rules lack (disconnection, abort, adjudication, agreement, insufficient
   material), a recorded result that contradicts the rules (a "checkmated"
   that is a drop-blockable check, which is never mate, A3; a real mate or a
   threefold repetition, board only and never reset, A10, that the game
   played on past), clocks out of step, plus the filters (rated, time
   control, rating, clocks present).
3. `game_records` turns an accepted game into training records, one per
   human move, from the mover's team's side, with the planes the engine's
   encoder writes (environment/planes.cc: 78 planes, lead and speed planes
   from the four clocks, the sit plane 1 under SitPlane always) and the HDST
   v3 timing block (seat clocks, thinking time, recent landings, arrivals
   labels), from which hivemind.distill.data widens to the 130 wide planes.
   Policy target: the move played, one-hot over every legal representable
   move plus the pass (the engine's policy_actions), so the pass is never
   labelled; the partner's board has no target. Value, WDL and outcome: the
   game result for the mover's team. Moves left: the game's moves from this
   one on (capped at 100, / 100); unknown for a resignation, as the engine
   writes it.
4. `write_chunk` writes HDST v3 chunks the trainer reads
   (`distill-train --human-data DIR --human-weight W`).

CLI: `hivemind bpgn check FILE...` (counts and reject reasons) and
`hivemind bpgn convert FILE... --out DIR` (chunks plus manifest.json).
"""
from __future__ import annotations

import argparse
import bz2
import json
import math
import re
import struct
import sys
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path

import chess
import numpy as np
from chess.variant import CrazyhouseBoard

from hivemind.constants import (
    ARRIVALS_WINDOW_MS,
    MAX_NUM_DROPS,
    MAX_NUM_NO_PROGRESS,
    NUM_ARRIVALS,
    NUM_BUGHOUSE_CHANNELS_PER_BOARD,
    NUM_CLOCKED_CHANNELS,
    NUM_CLOCKED_CHANNELS_PER_BOARD,
)
from hivemind.domain.board import BughouseBoard
from hivemind.domain.move2planes import make_map
from hivemind.domain.wide_planes import relative_order

SEATS = ("Aw", "Ab", "Bw", "Bb")
SEAT_TAGS = ("WhiteA", "BlackA", "WhiteB", "BlackB")
RESULTS = ("1-0", "0-1", "1/2-1/2", "*")
DEFAULT_MOVE_TIME_MS = 100          # TimeState::DEFAULT_MOVE_TIME_MS
MAX_LEAD_MS = 1 << 30               # TimeState::MAX_LEAD_MS
TIMED_VERSION = 3
MAGIC = b"HDST"
PIECE_ORDER = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
_PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
_FLIP = np.arange(64).reshape(8, 8)[::-1, :].reshape(-1)


def seat_of(board, color):
    """TimeState::seat_of: Aw 0, Ab 1, Bw 2, Bb 3."""
    return board * 2 + (0 if color == chess.WHITE else 1)


def team_of_seat(seat):
    """The team (colour on board A) a seat plays for: Aw and Bb are white."""
    color = chess.WHITE if seat % 2 == 0 else chess.BLACK
    return color if seat < 2 else (not color)


# ---- parsing ----------------------------------------------------------------

@dataclass
class BpgnMove:
    board: int              # 0 = A, 1 = B
    color: bool             # chess.WHITE / chess.BLACK
    number: int
    san: str
    clock_s: float | None   # mover's remaining clock after the move, seconds


@dataclass
class BpgnGame:
    tags: dict
    moves: list
    result: str
    termination: str | None = None      # last plain comment
    comments: list = field(default_factory=list)

    @property
    def lag_ms(self):
        return [int(v) for v in self.tags.get("Lag", "").split() if v.lstrip("-").isdigit()]


_TAG = re.compile(r'\[(\w+)\s+"((?:[^"\\]|\\.)*)"\]')
_TOKEN = re.compile(r'\{[^}]*\}|(\d+)([ABab])\.|1-0|0-1|1/2-1/2|\*|[^\s{}]+')


def parse_bpgn(text):
    """Games in a BPGN text, in file order. A game starts at its first tag
    line after movetext (or at the start); a malformed movetext raises
    ValueError from `parse_movetext` when the game is checked, not here."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    games, tag_lines, move_lines = [], [], []

    def flush():
        if tag_lines or move_lines:
            games.append(_build_game("\n".join(tag_lines), "\n".join(move_lines)))

    for line in text.split("\n"):
        stripped = line.strip()
        if tag_lines and not move_lines and _open_tag(tag_lines):
            tag_lines[-1] += " " + stripped   # a tag value that wraps (Lag)
        elif stripped.startswith("["):
            if move_lines:
                flush()
                tag_lines, move_lines = [], []
            tag_lines.append(stripped)
        elif stripped:
            move_lines.append(stripped)
    flush()
    return games


def _open_tag(tag_lines):
    """Whether the last tag line has an unclosed quoted value."""
    last = tag_lines[-1]
    return last.count('"') % 2 == 1


def _build_game(tag_text, move_text):
    tags = {name: " ".join(value.split()) for name, value in _TAG.findall(tag_text.replace("\n", " "))}
    return BpgnGame(tags=tags, moves=[], result=tags.get("Result", "*"), comments=[move_text])


def parse_movetext(game):
    """Fills game.moves, game.result and game.termination from the raw
    movetext kept in game.comments[0] by parse_bpgn. Raises ValueError on a
    label without a move or a movetext with no result."""
    if game.moves or not game.comments:
        return game
    raw = game.comments[0]
    game.comments = []
    tokens = list(_TOKEN.finditer(raw))
    index, result = 0, None
    while index < len(tokens):
        match = tokens[index]
        token = match.group(0)
        if match.group(1):
            board = 0 if match.group(2) in "Aa" else 1
            color = chess.WHITE if match.group(2).isupper() else chess.BLACK
            index += 1
            if index >= len(tokens) or tokens[index].group(1) or tokens[index].group(0).startswith("{") \
                    or tokens[index].group(0) in RESULTS:
                raise ValueError(f"move label {token} without a move")
            san = tokens[index].group(0)
            clock = None
            if index + 1 < len(tokens) and re.fullmatch(r"\{\s*-?\d+(?:\.\d*)?\s*\}", tokens[index + 1].group(0)):
                clock = float(tokens[index + 1].group(0)[1:-1])
                index += 1
            game.moves.append(BpgnMove(board, color, int(match.group(1)), san, clock))
        elif token.startswith("{"):
            body = token[1:-1].strip()
            game.comments.append(body)
            if not body.startswith(("C:", "A:")) and not re.fullmatch(r"-?\d+(?:\.\d*)?", body):
                game.termination = body
        elif token in RESULTS:
            result = token
        # anything else (a stray token) is ignored
        index += 1
    if result is None:
        raise ValueError("movetext has no result")
    game.result = result
    return game


def read_games(path):
    """Games of a .bpgn or .bpgn.bz2 file (latin-1, as the exports are)."""
    path = Path(path)
    raw = bz2.decompress(path.read_bytes()) if path.suffix == ".bz2" else path.read_bytes()
    return parse_bpgn(raw.decode("latin-1"))


def time_control(tags):
    """(base ms, increment ms) of a TimeControl tag "120+0", or None."""
    match = re.fullmatch(r"(\d+)(?:\+(\d+))?", tags.get("TimeControl", "").strip())
    if not match:
        return None
    return int(match.group(1)) * 1000, int(match.group(2) or 0) * 1000


def ratings(tags):
    """{seat: Elo or None} from the four Elo tags."""
    out = {}
    for seat, tag in zip(SEATS, SEAT_TAGS):
        value = tags.get(tag + "Elo", "")
        out[seat] = int(value) if value.isdigit() and int(value) > 0 else None
    return out


# ---- terminations -----------------------------------------------------------

# (kind, pattern, real): `real` False = an ending real bughouse does not have
# (docs/real_rules.md A6, A11); such games are rejected.
TERMINATIONS = (
    ("checkmate", r"(?P<name>\S+) checkmated", True),
    ("resign", r"(?P<name>\S+) resigns", True),
    ("both_flag", r"(?:game drawn because )?both players ran out of time.*", True),
    ("flag_no_material", r"(?P<name>\S+) ran out of time and .* no material to mate", False),
    ("flag", r"(?P<name>\S+) forfeits on time", True),
    ("repetition", r"(?:game|\S+) drawn by repetition", True),
    ("disconnection", r"(?P<name>\S+) forfeits by disconnection", False),
    ("agreement", r"(?:game|\S+) drawn by mutual agreement", False),
    ("abort", r".*\babort(?:ed)?\b.*", False),
    ("adjourn", r".*\badjourn.*", False),
    ("adjudication", r".*\badjudicat.*", False),
    ("stalemate", r".*\bstalemate\b.*", False),
    ("insufficient", r".*(?:no material|mating material|insufficient).*", False),
    ("fifty", r".*\b50\b.*move.*", False),
)


def classify_termination(text):
    """(kind, player name or None, real) of a termination comment;
    ("unknown", None, False) when nothing matches or there is none."""
    if not text:
        return "unknown", None, False
    for kind, pattern, real in TERMINATIONS:
        match = re.fullmatch(pattern, text.strip(), re.IGNORECASE)
        if match:
            return kind, match.groupdict().get("name"), real
    return "unknown", None, False


# ---- the real rules on one board --------------------------------------------

def is_real_mate(board):
    """Mate under real bughouse rules (docs/real_rules.md A3): in check, no
    legal move, and the check cannot be blocked by a drop: a double check, or
    a contact, knight or pawn check (no square between king and checker). A
    drop-blockable check is never mate, even with an empty pocket."""
    if not board.is_check() or any(board.generate_legal_moves()):
        return False
    king = board.king(board.turn)
    checkers = list(board.checkers())
    if len(checkers) >= 2:
        return True
    return chess.between(king, checkers[0]) == 0


def engine_ep_square(board):
    """The en passant square as Fairy-Stockfish keeps it: set after a double
    step only when an enemy pawn attacks the passed square (position.cpp
    do_move); python-chess sets it after every double step."""
    square = board.ep_square
    if square is None:
        return None
    return square if board.attackers_mask(board.turn, square) & board.pawns & board.occupied_co[board.turn] \
        else None


def repetition_key(board):
    """One board's repetition key as the engine counts it (board.h
    board_only_key, real_rules S4/A10): placement with promoted markers, side
    to move, castling rights, en passant (Fairy's rule). Pockets ignored."""
    return (board.board_fen(promoted=True), board.turn, board.clean_castling_rights(), engine_ep_square(board))


# ---- replay -----------------------------------------------------------------

@dataclass
class Landing:
    time_ms: int
    seat: int          # pocket owner
    piece: int         # chess piece type
    index: int         # move index that caused it


@dataclass
class Replay:
    """What check_game learnt about a game."""
    times_ms: list           # per move: board time when it landed
    think_ms: list           # per move: the mover's thinking time
    clocks_after_ms: list    # per move: mover's clock after the move (increment in)
    landings: list           # Landing per capture
    winner: int | None       # 0 white team, 1 black team, None draw
    termination: str
    max_skew_ms: int = 0
    unrepresentable: int = 0


@dataclass
class Options:
    rated_only: bool = True
    time_controls: tuple = ()          # e.g. ("120+0", "180+0"); empty = any
    min_rating: int = 0                # every player at least this
    min_mover_rating: int = 0          # records only for movers at least this
    require_clocks: bool = True
    repetition_check: bool = True
    max_skew_ms: int = 10000
    every: int = 1                     # keep every n-th record of a game
    skip_plies: int = 0                # no records for the first n moves
    board_swap: bool = False           # also write each record with the boards swapped
    speed_plane: str = "observed"      # observed: team mean think time so far; fixed: move_time_ms
    move_time_ms: int = DEFAULT_MOVE_TIME_MS
    sit_plane: str = "always"          # always (SitPlane always, real rules) or lead (lead > 0)


def _winner_of_result(result):
    return {"1-0": 0, "0-1": 1, "1/2-1/2": None}.get(result, "unknown")


def _seat_by_name(tags, name):
    seats = [seat for seat, tag in enumerate(SEAT_TAGS) if tags.get(tag, "").lower() == (name or "").lower()]
    return seats[0] if len(seats) == 1 else None


def check_game(game, options=Options()):
    """(None, Replay) for a game fit to train on, else (reason, None).

    Reasons: parse, unrated, time_control, rating, no_clocks, turn, illegal
    (with the move), result_unknown, termination:<kind> (an ending real rules
    lack), termination_unknown, mate_not_real, mate_before_end,
    repetition_before_end, repetition_not_real, result_contradicts,
    clock_order."""
    try:
        parse_movetext(game)
    except ValueError as error:
        return f"parse: {error}", None
    tags = game.tags
    if options.rated_only and "unrated" in tags.get("Event", "").lower():
        return "unrated", None
    control = time_control(tags)
    if control is None or (options.time_controls and tags.get("TimeControl") not in options.time_controls):
        return "time_control", None
    if options.min_rating:
        elos = ratings(tags).values()
        if any(elo is None or elo < options.min_rating for elo in elos):
            return "rating", None
    if not game.moves:
        return "no_moves", None
    if options.require_clocks and any(move.clock_s is None for move in game.moves):
        return "no_clocks", None
    if game.result not in ("1-0", "0-1", "1/2-1/2"):
        return "result_unknown", None
    kind, name, real = classify_termination(game.termination)
    if kind == "unknown":
        return "termination_unknown", None
    if not real:
        return f"termination:{kind}", None
    base, increment = control
    board = BughouseBoard()
    last_clock = [base] * 4
    board_time = [0, 0]
    counts = [Counter({repetition_key(b): 1}) for b in board.boards]
    replay = Replay([], [], [], [], _winner_of_result(game.result), kind)
    order_time = 0
    mate_at, repetition_at = None, None
    for index, move in enumerate(game.moves):
        single = board.boards[move.board]
        if single.turn != move.color:
            return f"turn: move {index + 1} {move.number}{'AaBb'[move.board * 2 + (move.color == chess.BLACK)]}", None
        try:
            parsed = single.parse_san(move.san)
        except ValueError:
            return f"illegal: move {index + 1} {move.san}", None
        if parsed.promotion in (chess.ROOK, chess.BISHOP):
            replay.unrepresentable += 1
        seat = seat_of(move.board, move.color)
        if move.clock_s is not None:
            after = int(round(move.clock_s * 1000))
            think = max(0, last_clock[seat] - after + increment)
            last_clock[seat] = after
        else:
            after, think = None, 0
        board_time[move.board] += think
        now = board_time[move.board]
        replay.max_skew_ms = max(replay.max_skew_ms, order_time - now)
        order_time = max(order_time, now)
        if parsed.drop is None and single.is_capture(parsed):
            captured = single.piece_type_at(parsed.to_square) or chess.PAWN
            if single.promoted & chess.BB_SQUARES[parsed.to_square]:
                captured = chess.PAWN
            partner = (1 - move.board) * 2 + (1 if move.color == chess.WHITE else 0)
            replay.landings.append(Landing(now, partner, captured, index))
        board.push(move.board, parsed)
        replay.times_ms.append(now)
        replay.think_ms.append(think)
        replay.clocks_after_ms.append(after)
        if is_real_mate(single) and mate_at is None:
            mate_at = (index, move.board)
        key = repetition_key(single)
        counts[move.board][key] += 1
        if options.repetition_check and counts[move.board][key] >= 3 and repetition_at is None:
            repetition_at = index
    last = len(game.moves) - 1
    if replay.max_skew_ms > options.max_skew_ms:
        return "clock_order", None
    if mate_at is not None and mate_at[0] < last:
        return "mate_before_end", None
    if repetition_at is not None and repetition_at < last:
        return "repetition_before_end", None
    winner = replay.winner
    if kind == "checkmate":
        seat = _seat_by_name(tags, name)
        if seat is None:
            return "result_contradicts", None
        mated_board = seat // 2
        mated_color = chess.WHITE if seat % 2 == 0 else chess.BLACK
        target = board.boards[mated_board]
        if target.turn != mated_color or not is_real_mate(target):
            return "mate_not_real", None
        if winner != (1 - _team_index(seat)):
            return "result_contradicts", None
    elif mate_at is not None:
        # The last move mated under the real rules: that decides the game.
        mated_board = mate_at[1]
        mated_seat = seat_of(mated_board, board.boards[mated_board].turn)
        if winner != (1 - _team_index(mated_seat)):
            return "result_contradicts", None
    elif kind in ("resign", "flag"):
        seat = _seat_by_name(tags, name)
        if seat is None or winner != (1 - _team_index(seat)):
            return "result_contradicts", None
        if kind == "flag":
            on_turn = board.boards[seat // 2].turn == (chess.WHITE if seat % 2 == 0 else chess.BLACK)
            if not on_turn:
                return "result_contradicts", None
    elif kind == "repetition":
        if winner is not None:
            return "result_contradicts", None
        if options.repetition_check and repetition_at != last:
            return "repetition_not_real", None
    elif kind == "both_flag":
        if winner is not None:
            return "result_contradicts", None
    return None, replay


def _team_index(seat):
    return 0 if team_of_seat(seat) == chess.WHITE else 1


# ---- planes -----------------------------------------------------------------

def _bitboard_plane(plane, bitboard, flip):
    while bitboard:
        lsb = bitboard & -bitboard
        square = lsb.bit_length() - 1
        plane.flat[_FLIP[square] if flip else square] = 1.0
        bitboard ^= lsb


def lead_plane_value(clocks_ms, team, move_time_ms):
    """planes.cc clock_lead_plane_value on a durative state: the white team's
    lead is ((Aw - Bw) + (Bb - Ab)) / 2 (time_state.h sync_lead, truncated
    toward zero); `move_time_ms` is {WHITE: ms, BLACK: ms}."""
    total = (int(clocks_ms[0]) - int(clocks_ms[2])) + (int(clocks_ms[3]) - int(clocks_ms[1]))
    white = int(math.copysign(abs(total) // 2, total)) if total else 0
    white = max(-MAX_LEAD_MS, min(MAX_LEAD_MS, white))
    lead = white if team == chess.WHITE else -white
    if lead == 0:
        return 0.0
    ahead = team if lead > 0 else (not team)
    moves = abs(lead) / move_time_ms[ahead]
    size = float(np.float32(min(1.0, math.log2(1.0 + moves) / 10.0)))
    return size if lead > 0 else -size


def speed_plane_value(team, move_time_ms):
    """planes.cc clock_speed_plane_value."""
    ratio = move_time_ms[team] / move_time_ms[not team]
    return float(np.float32(min(1.0, max(-1.0, math.log2(ratio) / 5.0))))


def encode_planes(board, team, lead, speed, sit, repetitions):
    """The engine's 78 input planes (planes.cc board_to_planes_impl) of a
    BughouseBoard for `team`. Same as hivemind.domain.board2planes plus the
    lead and speed planes, except where python-chess and Fairy-Stockfish
    differ: en passant only when an enemy pawn attacks the square
    (engine_ep_square), repetition planes from the engine's board-only count
    (`repetitions`: [count on A, count on B]), sit plane `sit` (1 under
    SitPlane always)."""
    per = NUM_CLOCKED_CHANNELS_PER_BOARD
    planes = np.zeros((NUM_CLOCKED_CHANNELS, 8, 8), np.float32)
    for index, single in enumerate(board.boards):
        o = index * per
        first = team if index == 0 else (not team)
        flip = first == chess.BLACK
        c = 0
        for color in (first, not first):
            for piece in _PIECE_TYPES:
                _bitboard_plane(planes[o + c], int(single.pieces_mask(piece, color)), flip)
                c += 1
        for color in (first, not first):
            for piece in PIECE_ORDER:
                planes[o + c] = single.pockets[color].count(piece) / MAX_NUM_DROPS
                c += 1
        for color in (first, not first):
            _bitboard_plane(planes[o + c], int(single.occupied_co[color] & single.promoted), flip)
            c += 1
        ep = engine_ep_square(single)
        if ep is not None:
            planes[o + 24].flat[_FLIP[ep] if flip else ep] = 1.0
        planes[o + 25] = 1.0 if single.turn == first else 0.0
        planes[o + 26] = 1.0
        planes[o + 27] = float(single.has_kingside_castling_rights(first))
        planes[o + 28] = float(single.has_queenside_castling_rights(first))
        planes[o + 29] = float(single.has_kingside_castling_rights(not first))
        planes[o + 30] = float(single.has_queenside_castling_rights(not first))
        planes[o + 31] = 1.0 if sit else 0.0
        last = next((board.move_history[i] for i in range(len(board.board_order) - 1, -1, -1)
                     if board.board_order[i] == index), None)
        if last is not None:
            if last.drop is None:
                planes[o + 32].flat[_FLIP[last.from_square] if flip else last.from_square] = 1.0
            planes[o + 33].flat[_FLIP[last.to_square] if flip else last.to_square] = 1.0
        planes[o + 34] = min(single.halfmove_clock, MAX_NUM_NO_PROGRESS) / MAX_NUM_NO_PROGRESS
        planes[o + 35] = 1.0 if repetitions[index] >= 2 else 0.0
        planes[o + 36] = 1.0 if repetitions[index] >= 3 else 0.0
        planes[o + NUM_BUGHOUSE_CHANNELS_PER_BOARD] = lead
        planes[o + NUM_BUGHOUSE_CHANNELS_PER_BOARD + 1] = speed
    return planes


def pack_planes(planes):
    """distill_data.cc pack_planes: (bits int64 [P], values float16 [P]); a
    constant plane keeps its value with bits 0, a 0/1 plane its bitboard with
    value 1. Anything else raises."""
    count = len(planes)
    bits = np.zeros(count, np.uint64)
    values = np.zeros(count, np.float16)
    flat = planes.reshape(count, 64).astype(np.float16)
    weights = (np.uint64(1) << np.arange(64, dtype=np.uint64))
    for index in range(count):
        row = flat[index]
        if (row == row[0]).all():
            values[index] = row[0]
        elif np.isin(row, (0, 1)).all():
            bits[index] = np.bitwise_or.reduce(weights[row == 1])
            values[index] = 1.0
        else:
            raise ValueError(f"input plane {index} is neither constant nor binary")
    return bits.view(np.int64), values


_POLICY_INDEX = {}


def policy_index(move, color):
    """utils.h get_fast_policy_index: the index of a python-chess move for
    the side `color` (black's moves mirrored), -1 if unrepresentable (rook
    and bishop promotions). The pass is 0."""
    if not _POLICY_INDEX:
        for index, label in enumerate(make_map()):
            _POLICY_INDEX.setdefault(label, index)
    if move is None:
        return 0
    if move.promotion in (chess.ROOK, chess.BISHOP):
        return -1
    if move.drop:
        label = f"{chess.piece_symbol(move.drop).upper()}@{chess.square_name(move.to_square)}"
    else:
        label = chess.square_name(move.from_square) + chess.square_name(move.to_square)
        if move.promotion == chess.KNIGHT:
            label += "n"
    if color == chess.BLACK:
        label = "".join(str(9 - int(ch)) if ch.isdigit() else ch for ch in label)
    return _POLICY_INDEX.get(label, -1)


def policy_entries(single, played):
    """(indices, probabilities) over every legal representable move and the
    pass (distill_data.cc policy_actions), 1 on `played`."""
    indices, probabilities = [], []
    for move in single.generate_legal_moves():
        index = policy_index(move, single.turn)
        if index < 0:
            continue
        indices.append(index)
        probabilities.append(1.0 if move == played else 0.0)
    indices.append(0)
    probabilities.append(0.0)
    return indices, probabilities


# ---- records ----------------------------------------------------------------

@dataclass
class Record:
    plane_bits: np.ndarray
    plane_values: np.ndarray
    value: float
    wdl: tuple
    moves_left: float
    ply: int
    outcome: int
    policy: tuple            # ((indices A, probs A), (indices B, probs B))
    seat_clocks_ms: np.ndarray   # [4] ours A, theirs A, ours B, theirs B
    elapsed_ms: np.ndarray       # [2]
    recent_landed: np.ndarray    # [20]
    arrivals: np.ndarray         # [20]


def swap_record(record):
    """The record with the boards exchanged (the two plane blocks, the
    policies, the timing block's halves): the same position seen with board
    A called B. theory/08 5.1 #12 asks that a board-swap augmentation swaps
    the clocks too; tests check this equals converting the relabelled game."""
    half = NUM_CLOCKED_CHANNELS_PER_BOARD
    swap = lambda array, size: np.concatenate((array[size:], array[:size]))
    return Record(swap(record.plane_bits, half), swap(record.plane_values, half), record.value, record.wdl,
                  record.moves_left, record.ply, record.outcome, (record.policy[1], record.policy[0]),
                  swap(record.seat_clocks_ms, 2), swap(record.elapsed_ms, 1),
                  swap(record.recent_landed, NUM_ARRIVALS // 2), swap(record.arrivals, NUM_ARRIVALS // 2))


def _seat_counts(landings, team, now, past):
    """Counts in the arrivals order (ours A, theirs A, ours B, theirs B x
    P..Q) for `team` of the landings less than 5 s before `now` (past) or
    from `now` on (not past). The two boards' times come from their own
    clocks and drift apart by a few seconds (lag, whole-second clocks), so a
    landing earlier in the movetext with a later time counts as 0 ms ago,
    and a later one with an earlier time as arriving now."""
    order = [SEATS.index(name) for name in relative_order(team)]
    counts = np.zeros(NUM_ARRIVALS, np.float32)
    for landing in landings:
        gap = max(0, now - landing.time_ms) if past else max(0, landing.time_ms - now)
        if gap < ARRIVALS_WINDOW_MS:
            counts[5 * order.index(landing.seat) + PIECE_ORDER.index(landing.piece)] += 1
    return counts


def game_records(game, replay, options=Options(), on_record=None):
    """Training records of a game check_game accepted, in move order.
    `on_record(board, team, record)`, if given, sees each record with the
    BughouseBoard it was encoded from (before the move; tests)."""
    base, increment = time_control(game.tags)
    elos = ratings(game.tags)
    board = BughouseBoard()
    counts = [Counter({repetition_key(b): 1}) for b in board.boards]
    current = [1, 1]
    clock_after = [base] * 4          # each seat's clock at its last move
    last_time = [0, 0]                # each board's last landing time
    think_sum = {chess.WHITE: 0, chess.BLACK: 0}
    think_count = {chess.WHITE: 0, chess.BLACK: 0}
    total = len(game.moves)
    resigned = replay.termination == "resign"
    records = []
    for index, move in enumerate(game.moves):
        single = board.boards[move.board]
        played = single.parse_san(move.san)
        seat = seat_of(move.board, move.color)
        team = team_of_seat(seat)
        now = replay.times_ms[index]
        wanted = (index >= options.skip_plies and (index - options.skip_plies) % options.every == 0
                  and (not options.min_mover_rating or (elos[SEATS[seat]] or 0) >= options.min_mover_rating))
        index_played = policy_index(played, move.color)
        if wanted and index_played >= 0:
            # Clocks just before the move lands: the seat on turn on each board
            # has been running since that board's last landing.
            clocks = list(clock_after)
            for number, other in enumerate(board.boards):
                on_turn = seat_of(number, other.turn)
                clocks[on_turn] = clock_after[on_turn] - max(0, now - last_time[number])
            clocks = [max(0, c) for c in clocks]
            if options.speed_plane == "observed" and all(think_count.values()):
                # Each team's mean think time so far (both its seats); until
                # both teams have moved, --move-time-ms for both.
                move_time = {color: max(1, int(round(think_sum[color] / think_count[color])))
                             for color in (chess.WHITE, chess.BLACK)}
            else:
                move_time = {chess.WHITE: options.move_time_ms, chess.BLACK: options.move_time_ms}
            lead = lead_plane_value(clocks, team, move_time)
            speed = speed_plane_value(team, move_time)
            sit = options.sit_plane == "always" or lead > 0
            planes = encode_planes(board, team, lead, speed, sit, current)
            bits, values = pack_planes(planes)
            our_a, their_a, our_b, their_b = (SEATS.index(name) for name in relative_order(team))
            seat_clocks = np.array([clocks[our_a], clocks[their_a], clocks[our_b], clocks[their_b]], np.float32)
            elapsed = np.array([max(0, now - last_time[0]), max(0, now - last_time[1])], np.float32)
            past = [landing for landing in replay.landings if landing.index < index]
            ahead = [landing for landing in replay.landings if landing.index >= index]
            recent = np.minimum(_seat_counts(past, team, now, True), 255).astype(np.uint8)
            arrivals = _seat_counts(ahead, team, now, False)
            team_index = 0 if team == chess.WHITE else 1
            outcome = 0 if replay.winner is None else (1 if replay.winner == team_index else -1)
            wdl = [0.0, 0.0, 0.0]
            wdl[outcome + 1] = 1.0
            left = min(total - index, 100) / 100.0
            entries = policy_entries(single, played)
            policy = [([], []), ([], [])]
            policy[move.board] = entries
            record = Record(bits, values, float(outcome), tuple(wdl), -1.0 if resigned else left, min(index, 65535),
                            outcome, tuple(policy), seat_clocks, elapsed, recent, arrivals)
            records.append(record)
            if on_record is not None:
                on_record(board, team, record)
            if options.board_swap:
                records.append(swap_record(record))
        board.push(move.board, played)
        key = repetition_key(single)
        counts[move.board][key] += 1
        current[move.board] = counts[move.board][key]
        if replay.clocks_after_ms[index] is not None:
            clock_after[seat] = replay.clocks_after_ms[index]
        last_time[move.board] = now
        think_sum[team] += replay.think_ms[index]
        think_count[team] += 1
    return records


# ---- chunks -----------------------------------------------------------------

def write_chunk(path, records):
    """An HDST v3 chunk (78 planes and the timing block) hivemind.distill.data
    read_chunk reads; atomic through a temporary file."""
    path = Path(path)
    n = len(records)
    entries = sum(len(r.policy[b][0]) for r in records for b in (0, 1))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as stream:
        stream.write(MAGIC)
        stream.write(struct.pack("<II", TIMED_VERSION, NUM_CLOCKED_CHANNELS))
        stream.write(struct.pack("<QQ", n, entries))
        stream.write(np.stack([r.plane_bits for r in records]).astype(np.int64).tobytes())
        stream.write(np.stack([r.plane_values for r in records]).astype(np.float16).tobytes())
        stream.write(np.array([r.value for r in records], np.float32).tobytes())
        stream.write(np.array([r.wdl for r in records], np.float32).tobytes())
        stream.write(np.array([r.moves_left for r in records], np.float16).tobytes())
        stream.write(np.array([r.ply for r in records], np.uint16).tobytes())
        stream.write(np.array([r.outcome for r in records], np.int8).tobytes())
        stream.write(np.array([[len(r.policy[b][0]) for b in (0, 1)] for r in records], np.uint16).tobytes())
        stream.write(np.array([i for r in records for b in (0, 1) for i in r.policy[b][0]], np.uint16).tobytes())
        stream.write(np.array([p for r in records for b in (0, 1) for p in r.policy[b][1]], np.float16).tobytes())
        for name, dtype in (("seat_clocks_ms", np.float32), ("elapsed_ms", np.float32),
                            ("recent_landed", np.uint8), ("arrivals", np.float32)):
            stream.write(np.stack([getattr(r, name) for r in records]).astype(dtype).tobytes())
    tmp.replace(path)


def convert(paths, out, options=Options(), chunk_positions=16384, limit_games=0, prefix="human"):
    """Converts BPGN files into `out`/<prefix>_<n>.dst chunks and
    out/manifest.json (settings, games read, accepted, reject reasons,
    records). Games stay whole within a chunk."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob(f"{prefix}_*.dst")):
        raise SystemExit(f"{out} already holds {prefix}_*.dst chunks")
    stats = Counter()
    reasons = Counter()
    buffer, chunk = [], 0
    for path in paths:
        for game in read_games(path):
            if limit_games and stats["games"] >= limit_games:
                break
            stats["games"] += 1
            reason, replay = check_game(game, options)
            if reason:
                reasons[reason.split(":")[0] if not reason.startswith("termination:") else reason] += 1
                continue
            stats["accepted"] += 1
            stats["unrepresentable_moves"] += replay.unrepresentable
            records = game_records(game, replay, options)
            buffer.extend(records)
            stats["records"] += len(records)
            if len(buffer) >= chunk_positions:
                write_chunk(out / f"{prefix}_{chunk}.dst", buffer)
                chunk, buffer = chunk + 1, []
    if buffer:
        write_chunk(out / f"{prefix}_{chunk}.dst", buffer)
        chunk += 1
    manifest = {"source": "FICS bughouse database (bughouse-db.org), BPGN",
                "files": [str(p) for p in paths], "options": asdict(options), "chunks": chunk,
                **stats, "rejected": dict(sorted(reasons.items()))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _options(args):
    return Options(rated_only=not args.include_unrated, time_controls=tuple(args.time_control or ()),
                   min_rating=args.min_rating, min_mover_rating=args.min_mover_rating,
                   require_clocks=not args.allow_missing_clocks,
                   repetition_check=not args.no_repetition_check, max_skew_ms=args.max_skew_ms,
                   every=args.every, skip_plies=args.skip_plies, board_swap=args.board_swap,
                   speed_plane=args.speed_plane, move_time_ms=args.move_time_ms, sit_plane=args.sit_plane)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hivemind bpgn", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("check", "convert"):
        p = sub.add_parser(name)
        p.add_argument("files", nargs="+", type=Path, help=".bpgn or .bpgn.bz2 files")
        p.add_argument("--include-unrated", action="store_true", help="keep unrated games (default: rated only)")
        p.add_argument("--time-control", action="append", help='keep only this TimeControl, e.g. "120+0" (repeatable)')
        p.add_argument("--min-rating", type=int, default=0, help="every player at least this Elo (0: no filter)")
        p.add_argument("--min-mover-rating", type=int, default=0,
                       help="records only for moves by players of at least this Elo (0: all)")
        p.add_argument("--allow-missing-clocks", action="store_true",
                       help="keep games with moves lacking a clock (their timing is then wrong; default: reject)")
        p.add_argument("--no-repetition-check", action="store_true",
                       help="do not reject games that played on past a real-rules threefold repetition")
        p.add_argument("--max-skew-ms", type=int, default=10000,
                       help="reject games whose move order and clocks disagree by more than this")
        p.add_argument("--every", type=int, default=1, help="keep every n-th record of a game")
        p.add_argument("--skip-plies", type=int, default=0, help="no records for a game's first n moves")
        p.add_argument("--board-swap", action="store_true", help="also write every record with the boards swapped")
        p.add_argument("--speed-plane", choices=("observed", "fixed"), default="observed",
                       help="team move times for the lead/speed planes: the team's mean think time so far, "
                            "or --move-time-ms for both")
        p.add_argument("--move-time-ms", type=int, default=DEFAULT_MOVE_TIME_MS)
        p.add_argument("--sit-plane", choices=("always", "lead"), default="always",
                       help="sit plane 1 for every team (real rules) or only when ahead")
        p.add_argument("--limit-games", type=int, default=0)
        if name == "convert":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--chunk-positions", type=int, default=16384)
    args = parser.parse_args(argv)
    options = _options(args)
    if args.action == "convert":
        manifest = convert(args.files, args.out, options, args.chunk_positions, args.limit_games)
        print(json.dumps({k: v for k, v in manifest.items() if k not in ("options", "files")}, indent=2))
        return 0
    stats, reasons = Counter(), Counter()
    for path in args.files:
        for game in read_games(path):
            if args.limit_games and stats["games"] >= args.limit_games:
                break
            stats["games"] += 1
            reason, replay = check_game(game, options)
            if reason:
                reasons[reason if reason.startswith("termination:") else reason.split(":")[0]] += 1
            else:
                stats["accepted"] += 1
                stats["moves"] += len(game.moves)
    print(json.dumps({**stats, "rejected": dict(sorted(reasons.items()))}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
