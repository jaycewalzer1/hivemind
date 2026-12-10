#include "search/searchthread.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>

#include "nn/backend_compat.h"

#include "environment/joint_action.h"
#include "search/agent.h"
#include "common/utils.h"
#include "common/globals.h"

using namespace std;

namespace {

std::vector<Stockfish::Move> immediate_mates_on_board(
    Board& board,
    int boardNum,
    Stockfish::Color victimTeam,
    bool victimTeamHasTimeAdvantage) {
    std::vector<Stockfish::Move> mates;
    for (Stockfish::Move move : board.checking_moves(boardNum)) {
        board.push_move(boardNum, move);
        const bool isMate = board.is_checkmate(
            victimTeam, victimTeamHasTimeAdvantage);
        board.pop_move(boardNum);
        if (isMate) {
            mates.push_back(move);
        }
    }
    return mates;
}

/**
 * @param time The clock at this position. The defenders, on turn on one board
 *        only, reply without charge; the opponents' mating move is then made
 *        on turn on both boards after a real reply, and charged, so the mate
 *        is judged under the clock it would actually be played on.
 */
bool has_unavoidable_waiting_board_mate(Board& board,
                                        Stockfish::Color teamToPlay,
                                        const TimeState& time,
                                        bool waitingMateWinsRace,
                                        const std::array<int, 2>& boardSearchPlies,
                                        WaitingMateContinuation* continuation) {
    if (continuation) {
        *continuation = {};
    }
    const bool boardAOnTurn = board.side_to_move(BOARD_A) == teamToPlay;
    const bool boardBOnTurn = board.side_to_move(BOARD_B) == ~teamToPlay;
    if (boardAOnTurn == boardBOnTurn) {
        return false;
    }
    const bool teamToPlayHasTimeAdvantage = time.can_sit(teamToPlay);
    // On turn on one board, the defenders' reply costs nothing. A real reply
    // leaves the opponents on turn on both boards, so their mating move is
    // charged; after a sit the defenders keep the reply board, and it is not.
    const TimeState afterReply = time.after(teamToPlay, false);
    const TimeState afterMateFollowingMove = afterReply.after(~teamToPlay, true);
    const TimeState afterMateFollowingSit = afterReply.after(~teamToPlay, false);
    const bool opponentHasTimeAdvantage = afterReply.can_sit(~teamToPlay);

    const int activeBoard = boardAOnTurn ? BOARD_A : BOARD_B;
    const int waitingBoard = 1 - activeBoard;
    // Candidates are the moves that mate under the weakest right the
    // defenders could hold when they land; each is checked below under the
    // clock of the reply it follows. Under a fixed flag these are one.
    const bool weakestDefenderRight = teamToPlayHasTimeAdvantage
        && afterMateFollowingMove.can_sit(teamToPlay)
        && afterMateFollowingSit.can_sit(teamToPlay);
    std::vector<Stockfish::Move> matingMoves = immediate_mates_on_board(
        board, waitingBoard, teamToPlay, weakestDefenderRight);
    // Fix 2: a seat with a committed move lands that move and no other, so
    // it is credited only with a mate its commitment is.
    const Stockfish::Move committed = time.committed_move(
        TimeState::seat_of(waitingBoard, board.side_to_move(waitingBoard)));
    if (committed != Stockfish::MOVE_NONE) {
        std::erase_if(matingMoves, [committed](Stockfish::Move move) { return move != committed; });
    }
    if (matingMoves.empty()) {
        return false;
    }

    std::vector<Stockfish::Move> replies = board.legal_moves(activeBoard);
    if (teamToPlayHasTimeAdvantage) {
        replies.push_back(Stockfish::MOVE_NONE);
    }
    if (replies.empty()) {
        return false;
    }

    WaitingMateContinuation representative;
    bool hasRepresentative = false;
    for (Stockfish::Move reply : replies) {
        if (reply != Stockfish::MOVE_NONE) {
            board.push_move(activeBoard, reply);
        }

        bool matePersists = false;
        Stockfish::Move persistentMate = Stockfish::MOVE_NONE;
        const TimeState& afterMate = reply != Stockfish::MOVE_NONE
            ? afterMateFollowingMove : afterMateFollowingSit;
        if ((waitingMateWinsRace
             || !board.is_checkmate(
                 ~teamToPlay, opponentHasTimeAdvantage))
            && (time.is_durative() || !board.is_draw())) {
            for (Stockfish::Move matingMove : matingMoves) {
                if (!board.is_legal_move(waitingBoard, matingMove)) {
                    continue;
                }
                board.push_move(waitingBoard, matingMove);
                matePersists = board.is_checkmate(
                    teamToPlay, afterMate.can_sit(teamToPlay));
                board.pop_move(waitingBoard);
                if (matePersists) {
                    persistentMate = matingMove;
                    break;
                }
            }
        }

        if (reply != Stockfish::MOVE_NONE) {
            board.pop_move(activeBoard);
        }
        if (!matePersists) {
            return false;
        }
        if (!hasRepresentative) {
            representative = {
                activeBoard, reply, waitingBoard, persistentMate};
            hasRepresentative = true;
        }
    }
    if (continuation && hasRepresentative) {
        *continuation = representative;
    }
    return true;
}

/**
 * MateRaceByLanding, exact ties: the opponent of the team that captured last
 * wins (spec v4 leaves "or draw" open; this is the choice). Returns whether
 * @p team wins the tie; nullopt when no capture is known in the tree, and the
 * caller keeps upstream's rule.
 */
std::optional<bool> landing_tie_won_by(const TimeState& time, Stockfish::Color team) {
    const std::optional<Stockfish::Color> lastCapture = time.last_capture_team();
    if (!lastCapture) {
        return std::nullopt;
    }
    return *lastCapture != team;
}

/**
 * MateRaceByLanding in a durative tree: whether the opponents' waiting mate
 * (on the board where @p teamToPlay is not on turn) wins the race against a
 * mating reply of @p teamToPlay on its one board, by which lands first.
 * nullopt when the rule does not apply (or a tie with no capture known).
 */
std::optional<bool> waiting_mate_wins_by_landing(Board& board,
                                                 Stockfish::Color teamToPlay,
                                                 const TimeState& time) {
    if (!time.mate_race_by_landing()) {
        return std::nullopt;
    }
    const bool aOnTurn = board.side_to_move(BOARD_A) == teamToPlay;
    const bool bOnTurn = board.side_to_move(BOARD_B) == ~teamToPlay;
    if (aOnTurn == bOnTurn) {
        return std::nullopt;
    }
    const int active = aOnTurn ? BOARD_A : BOARD_B;
    const int waiting = 1 - active;
    const int defender = TimeState::seat_of(active, board.side_to_move(active));
    const int attacker = TimeState::seat_of(waiting, board.side_to_move(waiting));
    const int32_t defenderLands = time.seat_ready_ms(defender);
    const int32_t attackerLands = time.seat_ready_ms(attacker);
    if (attackerLands != defenderLands) {
        return attackerLands < defenderLands;
    }
    const std::optional<bool> tie = landing_tie_won_by(time, teamToPlay);
    if (!tie) {
        return std::nullopt;
    }
    return !*tie;
}

/**
 * MateRaceByLanding: @p teamToPlay was just mated by the root team's root
 * action, but one of its seats would have landed before that action (see
 * TimeState::mate_race_early_ms) with a mate of its own. WIN if that mate
 * lands first (or wins the exact tie), LOSS if the root's mate wins the tie,
 * nullopt when no such race exists.
 */
std::optional<TerminalOutcome> early_mate_race(Board& board,
                                               Stockfish::Color teamToPlay,
                                               const TimeState& time) {
    if (!time.mate_race_by_landing()) {
        return std::nullopt;
    }
    for (int boardNum : {BOARD_A, BOARD_B}) {
        const Stockfish::Color side = board.side_to_move(boardNum);
        const int seat = TimeState::seat_of(boardNum, side);
        if (TimeState::team_of_seat(seat) != teamToPlay) {
            continue;
        }
        const int32_t early = time.mate_race_early_ms(seat);
        if (early < 0) {
            continue;
        }
        if (immediate_mates_on_board(board, boardNum, ~teamToPlay, true).empty()) {
            continue;
        }
        if (early > 0) {
            return TerminalOutcome::WIN;
        }
        const std::optional<bool> tie = landing_tie_won_by(time, teamToPlay);
        if (tie) {
            return *tie ? TerminalOutcome::WIN : TerminalOutcome::LOSS;
        }
    }
    return std::nullopt;
}

}  // namespace

TerminalOutcome classify_terminal_position(Board& board,
                                             Stockfish::Color teamToPlay,
                                             Stockfish::Color rootTeam,
                                             bool rootTeamHasTimeAdvantage,
                                             const std::array<int, 2>& boardSearchPlies,
                                             int* endInPly,
                                             bool partnerBoardAgnostic,
                                             bool allowMatedTeamToMove,
                                             WaitingMateContinuation* waitingMate) {
    return classify_terminal_position(
        board, teamToPlay, rootTeam,
        TimeState::legacy(rootTeam, rootTeamHasTimeAdvantage),
        boardSearchPlies, endInPly, partnerBoardAgnostic,
        allowMatedTeamToMove, waitingMate);
}

TerminalOutcome classify_terminal_position(Board& board,
                                             Stockfish::Color teamToPlay,
                                             Stockfish::Color rootTeam,
                                             const TimeState& time,
                                             const std::array<int, 2>& boardSearchPlies,
                                             int* endInPly,
                                             bool partnerBoardAgnostic,
                                             bool allowMatedTeamToMove,
                                             WaitingMateContinuation* waitingMate) {
    if (waitingMate) {
        *waitingMate = {};
    }
    if (endInPly) {
        *endInPly = 0;
    }
    const bool teamToPlayHasTimeAdvantage = time.can_sit(teamToPlay);
    const bool opponentHasTimeAdvantage = time.can_sit(~teamToPlay);
    Board::LegalMoveCache legalMoveCache;

    const bool opponentIsMated = board.is_checkmate(
        ~teamToPlay, opponentHasTimeAdvantage, &legalMoveCache,
        partnerBoardAgnostic);
    bool matingTeamMustStillMove = false;
    if (opponentIsMated && allowMatedTeamToMove) {
        const bool aOnTurn = board.side_to_move(BOARD_A) == teamToPlay;
        const bool bOnTurn = board.side_to_move(BOARD_B) == ~teamToPlay;
        const bool canWait = is_double_sit_legal(teamToPlayHasTimeAdvantage, aOnTurn, bOnTurn);
        const bool hasMove = (aOnTurn && board.has_any_legal_move(BOARD_A))
            || (bOnTurn && board.has_any_legal_move(BOARD_B));
        matingTeamMustStillMove = !canWait && hasMove;
    }
    if (opponentIsMated && !matingTeamMustStillMove) {
        if (endInPly) {
            *endInPly = 1;
        }
        return TerminalOutcome::WIN;
    }
    const bool teamToPlayIsMated = board.is_checkmate(
        teamToPlay, teamToPlayHasTimeAdvantage, &legalMoveCache,
        partnerBoardAgnostic);
    bool matedTeamCanStillMove = false;
    if (teamToPlayIsMated && allowMatedTeamToMove) {
        matedTeamCanStillMove =
            (board.side_to_move(BOARD_A) == teamToPlay
             && board.has_any_legal_move(BOARD_A))
            || (board.side_to_move(BOARD_B) == ~teamToPlay
                && board.has_any_legal_move(BOARD_B));
    }
    if (teamToPlayIsMated && !matedTeamCanStillMove) {
        if (endInPly) {
            *endInPly = 1;
        }
        if (const std::optional<TerminalOutcome> race = early_mate_race(
                board, teamToPlay, time)) {
            return *race;
        }
        return TerminalOutcome::LOSS;
    }
    // Only the game's own draws end a line: a threefold repetition on
    // either board, or the fifty-move rule. A position seen once before -
    // in the game or earlier in the search - is not one: the side to move
    // there may play differently this time, and in bughouse a repetition on
    // one board leaves the other free to decide the game. It also keeps a
    // node's verdict independent of where the search started, which tree
    // reuse relies on.
    // Under a durative clock a repeated position is not the same state: the
    // clocks have moved on (spec v3 D4: repetition is not terminal in the
    // tree under tree clocks, rule50 is off).
    if (!time.is_durative() && board.is_draw()) {
        return TerminalOutcome::DRAW;
    }
    if (!partnerBoardAgnostic
        && (boardSearchPlies[BOARD_A] > 0 || boardSearchPlies[BOARD_B] > 0)
        && has_unavoidable_waiting_board_mate(
            board, teamToPlay, time,
            waiting_mate_wins_by_landing(board, teamToPlay, time)
                .value_or(teamToPlay == rootTeam),
            boardSearchPlies, waitingMate)) {
        if (endInPly) {
            // One forced reply, then the opponent's mating move. Terminal
            // nodes use distance 1, so this position is three solver plies out.
            *endInPly = 3;
        }
        return TerminalOutcome::LOSS;
    }
    return TerminalOutcome::NONE;
}

TerminalOutcome classify_terminal_position(Board& board,
                                             Stockfish::Color teamToPlay,
                                             Stockfish::Color rootTeam,
                                             bool rootTeamHasTimeAdvantage,
                                             int searchPly,
                                             int* endInPly,
                                             bool partnerBoardAgnostic,
                                             bool allowMatedTeamToMove,
                                             WaitingMateContinuation* waitingMate) {
    return classify_terminal_position(
        board, teamToPlay, rootTeam, rootTeamHasTimeAdvantage,
        {searchPly, searchPly}, endInPly, partnerBoardAgnostic,
        allowMatedTeamToMove, waitingMate);
}

bool board_is_frozen(Board& board, int boardNum, Stockfish::Color team) {
    if (board.is_single_board()) {
        return false;
    }
    const Stockfish::Color side = boardNum == BOARD_A ? team : ~team;
    const Stockfish::Position& position = *board.pos[boardNum];
    if (position.side_to_move() != side || !position.checkers()) {
        return false;
    }
    // A check with an empty square between king and checker could be blocked
    // by a piece the partner has yet to capture, so only a check no drop can
    // meet - double, contact or a leaper's - fixes the team's moves here for
    // good, whatever the other board does.
    const Stockfish::Bitboard checkers = position.checkers();
    if (!Stockfish::more_than_one(checkers)) {
        const Stockfish::Square king = position.square<Stockfish::KING>(side);
        if (Stockfish::between_bb(king, Stockfish::lsb(checkers))
            & ~position.pieces()) {
            return false;
        }
    }
    const std::vector<Stockfish::Move> moves = board.legal_moves(boardNum);
    if (moves.empty()) {
        return false;
    }
    for (Stockfish::Move move : moves) {
        board.push_move(boardNum, move);
        // A move that draws - the fifty-move rule, a threefold - ends the game
        // before any mate can answer it.
        if (board.is_draw()) {
            board.pop_move(boardNum);
            return false;
        }
        // The mate must hold however the partner board stands, as if the
        // partner could always supply a blocker: it is played straight after
        // this move, and nothing on the other board can come between them.
        bool answered = false;
        for (Stockfish::Move mate : board.checking_moves(boardNum)) {
            board.push_move(boardNum, mate);
            answered = board.is_checkmate(team, true, nullptr, true);
            board.pop_move(boardNum);
            if (answered) {
                break;
            }
        }
        board.pop_move(boardNum);
        if (!answered) {
            return false;
        }
    }
    return true;
}

Stockfish::Move freezing_move(Board& board, int boardNum, Stockfish::Color team) {
    if (board.is_single_board()) {
        return Stockfish::MOVE_NONE;
    }
    const Stockfish::Color side = boardNum == BOARD_A ? team : ~team;
    if (board.side_to_move(boardNum) != side) {
        return Stockfish::MOVE_NONE;
    }
    for (Stockfish::Move move : board.checking_moves(boardNum)) {
        board.push_move(boardNum, move);
        const bool frozen = !board.is_draw()
            && board_is_frozen(board, boardNum, ~team);
        board.pop_move(boardNum);
        if (frozen) {
            return move;
        }
    }
    return Stockfish::MOVE_NONE;
}

int frozen_race_board(Board& board, Stockfish::Color& outAttackers,
                      const std::function<bool()>& abort) {
    if (board.is_single_board()) {
        return -1;
    }
    for (int raceBoard : {BOARD_A, BOARD_B}) {
        const Stockfish::Color side = board.side_to_move(raceBoard);
        const Stockfish::Color onTurn = raceBoard == BOARD_A ? side : ~side;
        if (board_is_frozen(board, raceBoard, onTurn)) {
            outAttackers = ~onTurn;
            return raceBoard;
        }
        if (freezing_move(board, raceBoard, onTurn) != Stockfish::MOVE_NONE) {
            outAttackers = onTurn;
            return raceBoard;
        }
        // The freezing piece may still be on the other board, to be captured
        // there and handed across. The capture is made for real, so a
        // promoted piece arrives as the pawn it was.
        const int other = 1 - raceBoard;
        const Stockfish::Color otherSide = other == BOARD_A ? onTurn : ~onTurn;
        if (board.side_to_move(other) != otherSide) {
            continue;
        }
        for (Stockfish::Move capture : board.legal_moves(other)) {
            if (!board.is_capture(other, capture)) {
                continue;
            }
            if (abort && abort()) {
                return -1;
            }
            board.push_move(other, capture);
            const bool freezes = freezing_move(board, raceBoard, onTurn)
                != Stockfish::MOVE_NONE;
            board.pop_move(other);
            if (freezes) {
                outAttackers = onTurn;
                return raceBoard;
            }
        }
    }
    return -1;
}

bool frozen_board_loss(Board& board,
                       Stockfish::Color teamToPlay,
                       const TimeState& time) {
    if (board.is_single_board()) {
        return false;
    }
    const bool onTurn[2] = {board.side_to_move(BOARD_A) == teamToPlay,
                            board.side_to_move(BOARD_B) == ~teamToPlay};
    for (int frozen : {BOARD_A, BOARD_B}) {
        if (!onTurn[frozen] || !board_is_frozen(board, frozen, teamToPlay)) {
            continue;
        }
        // Every legal action, as the tree would generate it.
        std::vector<Stockfish::Move> moves[2];
        for (int boardNum : {BOARD_A, BOARD_B}) {
            if (onTurn[boardNum]) {
                moves[boardNum] = board.legal_moves(boardNum);
            }
        }
        const JointActionRules rules{
            onTurn[BOARD_A], onTurn[BOARD_B], time.can_sit(teamToPlay),
            !moves[BOARD_A].empty(), !moves[BOARD_B].empty()};
        for (std::vector<Stockfish::Move>& boardMoves : moves) {
            boardMoves.push_back(Stockfish::MOVE_NONE);
        }
        const TimeState afterAction =
            time.after(teamToPlay, onTurn[BOARD_A] && onTurn[BOARD_B]);
        const int other = 1 - frozen;
        bool sawAction = false;
        for (Stockfish::Move moveA : moves[BOARD_A]) {
            for (Stockfish::Move moveB : moves[BOARD_B]) {
                const bool captureA = moveA != Stockfish::MOVE_NONE
                    && board.is_capture(BOARD_A, moveA);
                const bool captureB = moveB != Stockfish::MOVE_NONE
                    && board.is_capture(BOARD_B, moveB);
                if (!is_joint_action_legal(rules, moveA, moveB,
                                           captureA, captureB)) {
                    continue;
                }
                sawAction = true;
                // An action that stays off the frozen board - a sit, or a
                // pass bought with a capture - leaves the race to be played.
                if ((frozen == BOARD_A ? moveA : moveB) == Stockfish::MOVE_NONE) {
                    return false;
                }
                board.make_moves(moveA, moveB);
                // The mate on the frozen board answers this action, unless
                // the action itself ends the game: a draw, a win for the team,
                // or a capture whose piece hands the partner an immediate
                // mate, which the partner plays before the answer lands. The
                // opponents also need an action holding the mate.
                const bool escapes = board.is_draw()
                    || board.is_checkmate(
                        ~teamToPlay, afterAction.can_sit(~teamToPlay))
                    || ((captureA || captureB)
                        && Agent::has_immediate_mate(
                            board, teamToPlay, afterAction))
                    || !(afterAction.can_sit(~teamToPlay)
                         || board.has_any_legal_move(other));
                board.unmake_moves(moveA, moveB);
                if (escapes) {
                    return false;
                }
            }
        }
        return sawAction;
    }
    return false;
}

LeafTurn leaf_turn(Board& board, Stockfish::Color team, const TimeState& time) {
    LeafTurn turn;
    turn.boardAOnTurn = board.side_to_move(BOARD_A) == team;
    turn.boardBOnTurn = board.side_to_move(BOARD_B) == ~team;
    if (time.is_durative()) {
        // Only the boards whose seat lands now are this team's to act on.
        const std::array<bool, 2> acting = time.acting_boards(team);
        turn.boardAOnTurn = turn.boardAOnTurn && acting[BOARD_A];
        turn.boardBOnTurn = turn.boardBOnTurn && acting[BOARD_B];
        turn.forcedWait = !turn.boardAOnTurn && !turn.boardBOnTurn;
    }
    return turn;
}

vector<Stockfish::Move> leaf_board_actions(Board& board, int boardNumber, bool onTurn,
                                           const TimeState& time) {
    vector<Stockfish::Move> actions;
    if (onTurn) {
        actions = board.legal_moves(boardNumber);
        std::erase_if(actions, [&](Stockfish::Move move) {
            return !is_policy_move_representable(board, boardNumber, move);
        });
        if (!time.instant_transfer()) {
            // InstantTransfer off: a piece that reached the pocket during
            // this seat's current decision is not droppable.
            const Stockfish::Color side = board.side_to_move(boardNumber);
            const int seat = TimeState::seat_of(boardNumber, side);
            std::erase_if(actions, [&](Stockfish::Move move) {
                if (type_of(move) != Stockfish::DROP) {
                    return false;
                }
                const Stockfish::PieceType type = Stockfish::in_hand_piece_type(move);
                const int pending = time.pending_in_hand(seat, type);
                return pending > 0
                    && board.count_in_hand(boardNumber, side, type) <= pending;
            });
        }
    }
    actions.push_back(Stockfish::MOVE_NONE);
    return actions;
}

uint32_t durative_expansion_key(Board& board, Stockfish::Color team, const TimeState& time) {
    if (!time.is_durative()) {
        return 0;
    }
    uint64_t h = 0x45585041ULL;
    auto mix = [&h](uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h *= 0xbf58476d1ce4e5b9ULL;
    };
    const LeafTurn turn = leaf_turn(board, team, time);
    // The generator's inputs besides the board (process_batch).
    const bool maySit = turn.forcedWait || time.can_sit(team);
    mix(uint64_t(turn.boardAOnTurn) | (uint64_t(turn.boardBOnTurn) << 1)
        | (uint64_t(turn.forcedWait) << 2) | (uint64_t(maySit) << 3)
        // The terminal check's time inputs (classify_terminal_position).
        | (uint64_t(time.can_sit(~team)) << 4)
        | (uint64_t(time.outcome()) << 8));
    if (!time.instant_transfer()) {
        // The held-back drops prepare_actions removes on the acting boards.
        for (int boardNumber : {BOARD_A, BOARD_B}) {
            if (!(boardNumber == BOARD_A ? turn.boardAOnTurn : turn.boardBOnTurn)) {
                continue;
            }
            const Stockfish::Color side = board.side_to_move(boardNumber);
            const int seat = TimeState::seat_of(boardNumber, side);
            uint64_t held = 0;
            for (int type = Stockfish::PAWN; type <= Stockfish::QUEEN; ++type) {
                const Stockfish::PieceType piece = static_cast<Stockfish::PieceType>(type);
                const int pending = time.pending_in_hand(seat, piece);
                if (pending > 0 && board.count_in_hand(boardNumber, side, piece) <= pending) {
                    held |= uint64_t{1} << type;
                }
            }
            mix((uint64_t(boardNumber) << 32) | held);
        }
    }
    if (time.mate_race_by_landing()) {
        // Waiting-board and early mate races read the landing order of the
        // seats on turn, the early landings and the last capturer.
        const int seatA = TimeState::seat_of(BOARD_A, board.side_to_move(BOARD_A));
        const int seatB = TimeState::seat_of(BOARD_B, board.side_to_move(BOARD_B));
        const int32_t readyA = time.seat_ready_ms(seatA);
        const int32_t readyB = time.seat_ready_ms(seatB);
        uint64_t race = readyA < readyB ? 1 : readyA > readyB ? 2 : 3;
        for (int seat = 0; seat < 4; ++seat) {
            const int32_t early = time.mate_race_early_ms(seat);
            race |= uint64_t(early < 0 ? 0 : early == 0 ? 1 : 2) << (4 + 2 * seat);
        }
        const std::optional<Stockfish::Color> last = time.last_capture_team();
        race |= uint64_t(last ? 1 + static_cast<int>(*last) : 0) << 16;
        mix(race);
    }
    if (time.joint_plans()) {
        // Fix 2: the planned board and every commitment (the forced halves
        // of seats that land one here). Off, keys are fix 1's.
        const std::array<bool, 2> planned = time.planned_boards(team);
        mix(0x504c414eULL | (uint64_t(planned[BOARD_A]) << 32) | (uint64_t(planned[BOARD_B]) << 33));
        for (int seat = 0; seat < 4; ++seat) {
            mix((uint64_t(seat) << 32) | static_cast<uint32_t>(time.committed_move(seat)));
        }
    }
    const uint32_t key = static_cast<uint32_t>(h ^ (h >> 32));
    return key == 0 ? 1u : key;
}

TimeState durative_time_after(const TimeState& time, Board& board, Stockfish::Color team,
                              const JointActionCandidate& action) {
    Stockfish::Move plannedA = Stockfish::MOVE_NONE;
    Stockfish::Move plannedB = Stockfish::MOVE_NONE;
    if (action.planned != Stockfish::MOVE_NONE) {
        // The node's path time names its planned board; the candidate
        // carries only the move.
        const std::array<bool, 2> planned = time.planned_boards(team);
        if (planned[BOARD_A]) {
            plannedA = action.planned;
        } else if (planned[BOARD_B]) {
            plannedB = action.planned;
        }
    }
    return time.after_action(team, action.moveA != Stockfish::MOVE_NONE,
                             action.moveB != Stockfish::MOVE_NONE,
                             board.hand_piece_type(BOARD_A, action.moveA),
                             board.hand_piece_type(BOARD_B, action.moveB),
                             plannedA, plannedB);
}

PlannedHalf leaf_planned_half(Board& board, int plannedBoard, Stockfish::Color team,
                              const TimeState& time, int immediateBoard,
                              const vector<Stockfish::Move>& immediate) {
    PlannedHalf half;
    half.suppliedTypes.reserve(immediate.size());
    std::array<bool, 7> supplied{};
    for (Stockfish::Move move : immediate) {
        const Stockfish::PieceType type = board.hand_piece_type(immediateBoard, move);
        const int index = static_cast<int>(type);
        half.suppliedTypes.push_back(static_cast<uint8_t>(
            index >= Stockfish::PAWN && index <= Stockfish::QUEEN ? index : 0));
        if (index >= Stockfish::PAWN && index <= Stockfish::QUEEN) {
            supplied[index] = true;
        }
    }
    // The seat's own moves, held-back drops removed, and a trailing
    // MOVE_NONE ("decide later").
    half.actions = leaf_board_actions(board, plannedBoard, true, time);
    half.actions.pop_back();
    half.neededTypes.assign(half.actions.size(), 0);
    const Stockfish::Color side = board.side_to_move(plannedBoard);
    const int seat = TimeState::seat_of(plannedBoard, side);
    // A supplied piece is the seat's to drop at its landing only if it
    // reaches the pocket before the decision that lands it starts: always
    // with InstantTransfer, otherwise only for a seat back from a pass.
    const bool mayDropSupplied = time.instant_transfer() || time.seat_sitting(seat);
    const Stockfish::Color victim = ~team;
    const auto mates_on_landing = [&](Stockfish::Move move) {
        if (!board.gives_check(plannedBoard, move)) {
            return false;
        }
        board.push_move(plannedBoard, move);
        // Mate however the victims could wait for a blocker.
        const bool mate = board.is_checkmate(victim, true);
        board.pop_move(plannedBoard);
        return mate;
    };
    half.mates.reserve(half.actions.size() + 8);
    for (Stockfish::Move move : half.actions) {
        half.mates.push_back(mates_on_landing(move) ? 1 : 0);
    }
    if (mayDropSupplied) {
        for (int type = Stockfish::PAWN; type <= Stockfish::QUEEN; ++type) {
            const Stockfish::PieceType piece = static_cast<Stockfish::PieceType>(type);
            if (!supplied[type] || board.count_in_hand(plannedBoard, side, piece) > 0) {
                continue;
            }
            const Stockfish::Piece handPiece = Stockfish::make_piece(side, piece);
            board.add_to_hand(plannedBoard, handPiece);
            for (Stockfish::Move move : board.legal_moves(plannedBoard)) {
                if (type_of(move) != Stockfish::DROP
                    || Stockfish::in_hand_piece_type(move) != piece
                    || !is_policy_move_representable(board, plannedBoard, move)) {
                    continue;
                }
                half.actions.push_back(move);
                half.neededTypes.push_back(static_cast<uint8_t>(type));
                half.mates.push_back(mates_on_landing(move) ? 1 : 0);
            }
            board.remove_from_hand(plannedBoard, handPiece);
        }
    }
    half.actions.push_back(Stockfish::MOVE_NONE);
    half.neededTypes.push_back(0);
    half.mates.push_back(0);
    return half;
}

void shape_planned_priors(vector<float>& priors, const vector<Stockfish::Move>& actions,
                          const vector<uint8_t>& mates, float freeShare) {
    const auto none = std::find(actions.begin(), actions.end(), Stockfish::MOVE_NONE);
    if (none == actions.end() || priors.size() != actions.size()) {
        return;
    }
    const size_t later = static_cast<size_t>(none - actions.begin());
    if (actions.size() == 1) {
        priors[later] = 1.0f;
        return;
    }
    const float free = std::clamp(std::max(priors[later], freeShare), 0.0f, 1.0f);
    float rest = 0.0f;
    for (size_t i = 0; i < priors.size(); ++i) {
        rest += i == later ? 0.0f : priors[i];
    }
    for (size_t i = 0; i < priors.size(); ++i) {
        if (i == later) {
            priors[i] = rest > 0.0f ? free : 1.0f;
        } else {
            priors[i] = rest > 0.0f ? priors[i] * (1.0f - free) / rest : 0.0f;
        }
    }
    if (SearchParams::JOINT_PLAN_MATE_PRIOR <= 0.0f) {
        return;
    }
    bool raised = false;
    for (size_t i = 0; i < priors.size() && i < mates.size(); ++i) {
        if (mates[i] && priors[i] < SearchParams::JOINT_PLAN_MATE_PRIOR) {
            priors[i] = SearchParams::JOINT_PLAN_MATE_PRIOR;
            raised = true;
        }
    }
    if (raised) {
        float total = 0.0f;
        for (float prior : priors) {
            total += prior;
        }
        for (float& prior : priors) {
            prior /= total;
        }
    }
}

std::atomic<bool> SearchThread::checkDurativeSides{false};
std::atomic<int> SearchThread::durativeSideMismatches{0};

SearchThread::SearchThread()
        : transpositionTable(nullptr), mateCandidateTable(nullptr),
            currentBatchSize(0) {
    // Buffers are allocated lazily in ensureBufferSize() when run_iteration is called
}

SearchThread::~SearchThread() {
    for (SearchBatch& batch : batches) {
        if (batch.observations) {
            hm::free_pinned(batch.observations);
        }
    }
}

void SearchThread::ensureBufferSize(int batchSize) {
    if (batchSize == currentBatchSize) return;
    if (pendingBatchIndex >= 0) {
        throw std::logic_error("Cannot resize search buffers with inference pending");
    }

    for (SearchBatch& batch : batches) {
        if (batch.observations) {
            hm::free_pinned(batch.observations);
            batch.observations = nullptr;
        }
        const bool result = hm::alloc_pinned(
            reinterpret_cast<void**>(&batch.observations),
            batchSize * NB_INPUT_VALUES() * sizeof(__half));
        if (!result) {
            throw std::runtime_error(
                std::string("observation buffer allocation failed: ") + hm::alloc_error());
        }
        batch.contexts.reserve(batchSize);
        batch.wideExtras.assign(static_cast<size_t>(batchSize) * NB_WIDE_EXTRA_VALUES, 0.0f);
    }
    currentBatchSize = batchSize;
}

void SearchThread::set_search_info(SearchInfo* info) {
    searchInfo = info;
}

void SearchThread::release_tree_references() {
    if (pendingBatchIndex >= 0) {
        throw std::logic_error("Cannot release tree references with inference pending");
    }
    trajectoryBuffer.clear();
    for (SearchBatch& batch : batches) {
        batch.contexts.clear();
    }
}

void SearchThread::set_root_node(const std::shared_ptr<Node>& node) {
    root = node.get();
    rootOwner = node;
    // Verdicts are the root team's unless the search says otherwise.
    if (node) {
        verdictTeam = node->get_team_to_play();
    }
}

void SearchThread::set_inference_worker_index(size_t workerIndex) {
    inferenceWorkerIndex = workerIndex;
}

void SearchThread::set_transposition_table(TranspositionTable* table) {
    transpositionTable = table;
}

void SearchThread::set_mate_candidate_table(MateCandidateTable* table) {
    mateCandidateTable = table;
}

void SearchThread::set_runtime_config(const SearchParams::RuntimeConfig& config) {
    runtimeConfig = config;
}

void SearchThread::set_verdict_team(Stockfish::Color team) {
    verdictTeam = team;
}

void SearchThread::backup(vector<TrajectoryEntry>& trajectory,
                          float valueToBackup) {
    // Process nodes in reverse order (from leaf to root)
    NodeType childType = trajectory.empty()
        ? NodeType::UNSOLVED
        : trajectory.back().node->get_node_type();
    if (childType == NodeType::WIN) {
        valueToBackup = 1.0f;
    } else if (childType == NodeType::LOSS) {
        valueToBackup = -1.0f;
    } else if (childType == NodeType::DRAW) {
        const Stockfish::Color leafTeam = trajectory.back().node->get_team_to_play();
        valueToBackup = leafTeam == verdictTeam.value_or(
                trajectory.front().node->get_team_to_play())
            ? -runtimeConfig.drawContempt
            : runtimeConfig.drawContempt;
    }
    
    for (auto it = trajectory.rbegin(); it != trajectory.rend(); ++it) {
        Node* node = it->node;
        int childIdx = it->selectedChildIdx;

        if (childIdx >= 0) {
            // Internal node - use the stored child index
            node->update_and_remove_virtual_loss(
                childIdx, valueToBackup, runtimeConfig.exactEdgeBackup);
            
            // MCTS Solver: propagate terminal states
            if (SearchParams::ENABLE_MCTS_SOLVER && childType != NodeType::UNSOLVED) {
                node->init_child_node_types();
                node->update_child_node_type(childIdx, childType);
                childType = node->get_node_type();
            } else {
                childType = NodeType::UNSOLVED;
            }
        } else {
            // Root or leaf without child selection
            node->update_terminal(valueToBackup);
        }
        valueToBackup = -valueToBackup;
    }
    
    // Note: moves are already undone during batch collection, no need to undo here
}

void SearchThread::cancel_virtual_losses(const vector<TrajectoryEntry>& trajectory) {
    for (const TrajectoryEntry& entry : trajectory) {
        if (entry.selectedChildIdx >= 0) {
            entry.node->remove_virtual_loss(entry.selectedChildIdx);
        }
    }
}

/**
 * @brief Runs a minibatch of MCTS iterations.
 * 
 * This collects leaves based on the engine's batch size, runs batched neural network inference,
 * then expands and backs up all leaves. This better utilizes GPU parallelism.
 */
/**
 * @brief Blocks on another worker's in-flight evaluation, bounded by the clock.
 *
 * A shared tree makes these waits common - and far more so once several GPUs
 * feed one tree, where workers meet on the same frontier constantly. The loop
 * that checks the move time sits one level above this call, so an unbounded
 * wait here runs straight through the end of the move: the wait carries the
 * deadline itself. A timed-out wait is reported as false and abandons the
 * batch; the worker then re-checks the clock and stops.
 *
 * @return true if the evaluation completed, false if the move time ran out.
 */
bool SearchThread::wait_for_pending_evaluation(Node& node) {
    const int moveTime = searchInfo ? searchInfo->get_move_time() : 0;
    if (moveTime <= 0) {
        // Node-limited and pondering searches have no deadline to enforce.
        node.wait_for_evaluation_completion();
        return true;
    }
    return node.wait_for_evaluation_completion_until([this] {
        return searchInfo->elapsed()
            >= searchInfo->get_effective_move_time();
    });
}

void SearchThread::collect_batch(SearchBatch& batch, Board& board,
                                 const TimeState& rootTime,
                                 bool allowReservationWait) {
    const int batchSize = currentBatchSize;
    vector<LeafContext>& batchContexts = batch.contexts;
    __half* obs = batch.observations;
    batchContexts.clear();
    int& validInferenceCount = batch.validInferenceCount;
    int& sameBatchCollisions = batch.sameBatchCollisions;
    int& reservationCollisions = batch.reservationCollisions;
    validInferenceCount = 0;
    sameBatchCollisions = 0;
    reservationCollisions = 0;

    // Leaves already accepted by this batch, or still in flight in the other
    // half of the inference pipeline, must not be selected again. As exhausted
    // subtrees are discovered they are added too, allowing the blocked frontier
    // to bubble toward the root instead of replaying the same collision path.
    std::unordered_set<const Node*> blockedNodes;
    blockedNodes.reserve(static_cast<size_t>(batchSize) * 4);
    if (pendingBatchIndex >= 0 && &batches[pendingBatchIndex] != &batch) {
        for (const LeafContext& pending : batches[pendingBatchIndex].contexts) {
            if (pending.leaf) {
                blockedNodes.insert(pending.leaf.get());
            }
        }
    }

    auto restore_selection = [&]() {
        cancel_virtual_losses(trajectoryBuffer);
        for (auto it = trajectoryBuffer.rbegin();
             it != trajectoryBuffer.rend(); ++it) {
            const JointActionCandidate& action = it->action;
            if (action.moveA != Stockfish::MOVE_NONE
                || action.moveB != Stockfish::MOVE_NONE) {
                board.unmake_moves(action.moveA, action.moveB);
            }
        }
    };
    
    // Phase 1: Collect batchSize leaf nodes
    constexpr int MAX_SELECTION_ATTEMPTS_PER_SLOT = 16;
    const int maxSelectionAttempts = batchSize * MAX_SELECTION_ATTEMPTS_PER_SLOT;
    int selectionAttempts = 0;
    std::shared_ptr<Node> pendingToWaitFor;
    while (static_cast<int>(batchContexts.size()) < batchSize &&
           selectionAttempts < maxSelectionAttempts) {
        selectionAttempts++;
        LeafContext ctx;
        trajectoryBuffer.clear();
        
        // Select and expand to get a leaf node (MCGS: with transposition lookup)
        LeafSelection selection = select_and_expand(
            board, rootTime, &blockedNodes);
        if (!selection.leaf) {
            if (selection.pendingEvaluation) {
                reservationCollisions++;
                pendingToWaitFor = selection.pendingEvaluation;
            } else {
                sameBatchCollisions++;
            }
            if (selection.exhaustedSubtree) {
                blockedNodes.insert(selection.exhaustedSubtree.get());
            }
            restore_selection();

            const bool rootExhausted = selection.exhaustedSubtree
                && selection.exhaustedSubtree.get() == root;
            if (rootExhausted && batchContexts.empty() && allowReservationWait
                && pendingToWaitFor) {
                if (!wait_for_pending_evaluation(*pendingToWaitFor)) {
                    break;
                }
                blockedNodes.clear();
                selectionAttempts = 0;
                pendingToWaitFor.reset();
                continue;
            }
            if (rootExhausted) {
                break;
            }
            if (batchContexts.empty()
                && selectionAttempts == maxSelectionAttempts
                && allowReservationWait && pendingToWaitFor) {
                if (!wait_for_pending_evaluation(*pendingToWaitFor)) {
                    break;
                }
                blockedNodes.clear();
                selectionAttempts = 0;
                pendingToWaitFor.reset();
            }
            continue;
        }
        const std::shared_ptr<Node>& leaf = selection.leaf;
        
        // A repeated leaf is not an independent simulation. Revert its
        // temporary selection state and leave the first trajectory responsible
        // for evaluating and backing up this position.
        bool isCollision = std::any_of(
            batchContexts.begin(), batchContexts.end(),
            [leaf](const LeafContext& previous) { return previous.leaf == leaf; });
        if (isCollision) {
            sameBatchCollisions++;
            blockedNodes.insert(leaf.get());
            if (selection.hasEvaluationReservation) {
                leaf->release_evaluation_reservation();
            }
            restore_selection();
            continue;
        }
        blockedNodes.insert(leaf.get());
        
        // Store trajectory
        ctx.trajectory = trajectoryBuffer;
        ctx.leaf = leaf;
        ctx.hasEvaluationReservation = selection.hasEvaluationReservation;
        ctx.teamToPlay = leaf->get_team_to_play();
        ctx.time = selection.time;
        
        // Check for terminal states
        // Track search moves independently per board. A combined tree depth is
        // insufficient in bughouse: one board can move while the other waits,
        // and an existing twofold on the waiting board is not thereby repeated.
        int searchPly = static_cast<int>(trajectoryBuffer.size()) - 1;
        std::array<int, 2> boardSearchPlies = {0, 0};
        for (const TrajectoryEntry& entry : trajectoryBuffer) {
            if (entry.action.moveA != Stockfish::MOVE_NONE) {
                ++boardSearchPlies[BOARD_A];
            }
            if (entry.action.moveB != Stockfish::MOVE_NONE) {
                ++boardSearchPlies[BOARD_B];
            }
        }
        searchInfo->set_max_depth(searchPly);
        const NodeType solvedType = SearchParams::ENABLE_MCTS_SOLVER
            ? ctx.leaf->get_node_type()
            : NodeType::UNSOLVED;
        if (solvedType != NodeType::UNSOLVED) {
            ctx.isTerminal = true;
            if (solvedType == NodeType::WIN) {
                ctx.terminalValue = 1.0f;
            } else if (solvedType == NodeType::LOSS) {
                ctx.terminalValue = -1.0f;
            } else {
                ctx.terminalValue = ctx.teamToPlay == verdictTeam.value_or(root->get_team_to_play())
                    ? -runtimeConfig.drawContempt
                    : runtimeConfig.drawContempt;
            }

            batchContexts.push_back(std::move(ctx));
            for (auto it = trajectoryBuffer.rbegin(); it != trajectoryBuffer.rend(); ++it) {
                const JointActionCandidate& action = it->action;
                if (action.moveA != Stockfish::MOVE_NONE || action.moveB != Stockfish::MOVE_NONE) {
                    board.unmake_moves(action.moveA, action.moveB);
                }
            }
            continue;
        }

        int terminalEndInPly = 0;
        // A durative clock can end the game by itself: a flag (FlagLoss) or a
        // sit-off at equal clocks. It comes first: the board never got there.
        const std::optional<int> clockResult = ctx.time.outcome_for(ctx.teamToPlay);
        const TerminalOutcome terminalOutcome = clockResult
            ? (*clockResult > 0 ? TerminalOutcome::WIN
               : *clockResult < 0 ? TerminalOutcome::LOSS : TerminalOutcome::DRAW)
            : classify_terminal_position(
            board, ctx.teamToPlay, verdictTeam.value_or(root->get_team_to_play()),
            ctx.time, boardSearchPlies, &terminalEndInPly,
            false, searchPly == 0 && !ctx.time.can_sit(ctx.teamToPlay));
        // Only the tree adopts the frozen-board loss. The mate provers share
        // classify_terminal_position() and report shortest lines, which a
        // loss three plies out would lengthen.
        TerminalOutcome treeOutcome = terminalOutcome;
        // The frozen-board loss assumes the team must act now; under a
        // durative clock it may only be waiting, so the tree does not use it.
        if (treeOutcome == TerminalOutcome::NONE && searchPly > 0
            && !ctx.time.is_durative()
            && frozen_board_loss(board, ctx.teamToPlay, ctx.time)) {
            // The forced move on the frozen board, then the mate there.
            treeOutcome = TerminalOutcome::LOSS;
            terminalEndInPly = 3;
        }
        if (treeOutcome != TerminalOutcome::NONE) {
            ctx.isTerminal = true;
            if (treeOutcome == TerminalOutcome::WIN) {
                ctx.terminalValue = 1.0f;
                if (SearchParams::ENABLE_MCTS_SOLVER) {
                    ctx.leaf->mark_as_win(terminalEndInPly);
                }
            } else if (treeOutcome == TerminalOutcome::LOSS) {
                ctx.terminalValue = -1.0f;
                if (SearchParams::ENABLE_MCTS_SOLVER) {
                    ctx.leaf->mark_as_loss(terminalEndInPly);
                }
            } else {
                ctx.terminalValue = ctx.teamToPlay == verdictTeam.value_or(root->get_team_to_play())
                    ? -runtimeConfig.drawContempt
                    : runtimeConfig.drawContempt;
                // The node key contains the complete clamped repetition map,
                // so a repetition terminal now holds for every path sharing
                // this node and can safely participate in solver propagation.
                if (SearchParams::ENABLE_MCTS_SOLVER) {
                    ctx.leaf->mark_as_draw(1);
                }
            }

            batchContexts.push_back(std::move(ctx));
            for (auto it = trajectoryBuffer.rbegin(); it != trajectoryBuffer.rend(); ++it) {
                const JointActionCandidate& action = it->action;
                if (action.moveA != Stockfish::MOVE_NONE || action.moveB != Stockfish::MOVE_NONE) {
                    board.unmake_moves(action.moveA, action.moveB);
                }
            }
            continue;
        }
        
        // This leaf needs neural network inference
        ctx.isTerminal = false;
        if (!ctx.hasEvaluationReservation) {
            reservationCollisions++;
            restore_selection();
            continue;
        }
        ctx.leafHash = board.search_hash_key(ctx.teamToPlay, ctx.time);
        if (ctx.time.is_durative()) {
            // Fix 2's invariant: a planned move is made only when it lands.
            const bool sidesAgree = board.side_to_move(BOARD_A) == ctx.time.side_on(BOARD_A)
                && board.side_to_move(BOARD_B) == ctx.time.side_on(BOARD_B);
            assert(sidesAgree);
            if (!sidesAgree && checkDurativeSides.load(std::memory_order_relaxed)) {
                durativeSideMismatches.fetch_add(1, std::memory_order_relaxed);
            }
        }

        // Only the boards whose seat lands now are this team's to act on
        // under a durative clock (leaf_turn).
        const LeafTurn turn = leaf_turn(board, ctx.teamToPlay, ctx.time);
        ctx.boardAOnTurn = turn.boardAOnTurn;
        ctx.boardBOnTurn = turn.boardBOnTurn;
        ctx.forcedWait = turn.forcedWait;
        // Wave 2c, fix 1: what besides the board fixed this expansion, so a
        // retained node re-timed to other clocks can be checked against it.
        ctx.expansionKey = durative_expansion_key(board, ctx.teamToPlay, ctx.time);
        auto prepare_actions = [&](int boardNumber, bool onTurn,
                                   vector<Stockfish::Move>& actions,
                                   vector<uint8_t>& captures,
                                   vector<int>& policyIndices) {
            // Legal moves, held-back drops removed, and a trailing pass.
            actions = leaf_board_actions(board, boardNumber, onTurn, ctx.time);
            captures.reserve(actions.size());
            policyIndices.reserve(actions.size());
            const Stockfish::Color side = board.side_to_move(boardNumber);
            for (Stockfish::Move move : actions) {
                captures.push_back(move != Stockfish::MOVE_NONE
                    && board.is_capture(boardNumber, move) ? 1 : 0);
                policyIndices.push_back(get_fast_policy_index(move, side));
            }
        };
        prepare_actions(BOARD_A, ctx.boardAOnTurn, ctx.actionsA,
                        ctx.capturesA, ctx.policyIndicesA);
        prepare_actions(BOARD_B, ctx.boardBOnTurn, ctx.actionsB,
                        ctx.capturesB, ctx.policyIndicesB);
        if (ctx.time.joint_plans() && !ctx.forcedWait) {
            // Wave 2c, fix 2. A seat that lands its committed move has that
            // move as its only action (the forced half).
            for (int boardNumber : {BOARD_A, BOARD_B}) {
                if (!(boardNumber == BOARD_A ? ctx.boardAOnTurn : ctx.boardBOnTurn)) {
                    continue;
                }
                const Stockfish::Color side = board.side_to_move(boardNumber);
                const Stockfish::Move committed =
                    ctx.time.committed_move(TimeState::seat_of(boardNumber, side));
                if (committed == Stockfish::MOVE_NONE) {
                    continue;
                }
                // It stays legal until it lands (its board waits for it,
                // its pocket only grows); were it not, the seat decides.
                assert(board.is_legal_move(boardNumber, committed));
                if (!board.is_legal_move(boardNumber, committed)) {
                    continue;
                }
                vector<Stockfish::Move>& actions = boardNumber == BOARD_A ? ctx.actionsA : ctx.actionsB;
                vector<uint8_t>& captures = boardNumber == BOARD_A ? ctx.capturesA : ctx.capturesB;
                vector<int>& indices = boardNumber == BOARD_A ? ctx.policyIndicesA : ctx.policyIndicesB;
                actions = {committed};
                captures = {static_cast<uint8_t>(board.is_capture(boardNumber, committed) ? 1 : 0)};
                indices = {get_fast_policy_index(committed, side)};
            }
            // The seat on turn that is not ready gets a planned half, chosen
            // with the acting board's move as one joint action.
            const std::array<bool, 2> planned = ctx.time.planned_boards(ctx.teamToPlay);
            const int plannedBoard = planned[BOARD_A] ? BOARD_A : planned[BOARD_B] ? BOARD_B : -1;
            if (plannedBoard >= 0) {
                const int immediateBoard = 1 - plannedBoard;
                PlannedHalf half = leaf_planned_half(
                    board, plannedBoard, ctx.teamToPlay, ctx.time, immediateBoard,
                    immediateBoard == BOARD_A ? ctx.actionsA : ctx.actionsB);
                // A seat with no move to plan stays as without planning.
                if (half.actions.size() > 1) {
                    ctx.plannedBoard = plannedBoard;
                    const Stockfish::Color side = board.side_to_move(plannedBoard);
                    vector<int>& indices = plannedBoard == BOARD_A
                        ? ctx.policyIndicesA : ctx.policyIndicesB;
                    indices.clear();
                    for (Stockfish::Move move : half.actions) {
                        indices.push_back(get_fast_policy_index(move, side));
                    }
                    // Planned entries are that board's MOVE_NONE to the pass
                    // rules, captures or not.
                    (plannedBoard == BOARD_A ? ctx.capturesA : ctx.capturesB)
                        .assign(half.actions.size(), 0);
                    (plannedBoard == BOARD_A ? ctx.handTypesA : ctx.handTypesB) = half.neededTypes;
                    (plannedBoard == BOARD_A ? ctx.handTypesB : ctx.handTypesA) = half.suppliedTypes;
                    (plannedBoard == BOARD_A ? ctx.actionsA : ctx.actionsB) = std::move(half.actions);
                    ctx.plannedMates = std::move(half.mates);
                }
            }
        }
        if (ctx.forcedWait) {
            // The other team lands first: this node's one action is to wait
            // (pass, pass), which keeps the tree alternating teams. The
            // generator reads it as a sit on board A, legal by the right
            // granted in process_batch.
            ctx.boardAOnTurn = true;
        }

        if (runtimeConfig.enhancedChecksThreshold > 0.0f && !ctx.forcedWait) {
            // Rank 11 enhanced checks: the boards whose seat moves now.
            for (int boardNumber : {BOARD_A, BOARD_B}) {
                const vector<Stockfish::Move>& actions =
                    boardNumber == BOARD_A ? ctx.actionsA : ctx.actionsB;
                if (boardNumber == ctx.plannedBoard || actions.size() <= 1) {
                    continue;
                }
                vector<uint8_t>& checks = boardNumber == BOARD_A ? ctx.checksA : ctx.checksB;
                checks.reserve(actions.size());
                for (Stockfish::Move move : actions) {
                    checks.push_back(move != Stockfish::MOVE_NONE
                        && board.gives_check(boardNumber, move) ? 1 : 0);
                }
            }
        }

        // Convert board to planes for this batch slot; D3: a forced wait
        // from the team that acts next (its value is negated in process_batch).
        const Stockfish::Color planesTeam =
            wait_node_planes_team(ctx.teamToPlay, ctx.forcedWait, ctx.time);
        board_to_planes(board, obs + validInferenceCount * NB_INPUT_VALUES(),
                        planesTeam, ctx.time);
        if (wideInputs) {
            wide_extra_planes(board, planesTeam, ctx.time,
                              batch.wideExtras.data()
                                  + static_cast<size_t>(validInferenceCount) * NB_WIDE_EXTRA_VALUES);
        }
        validInferenceCount++;
        
        batchContexts.push_back(std::move(ctx));
        
        // Undo moves to restore board for next selection
        for (auto it = trajectoryBuffer.rbegin(); it != trajectoryBuffer.rend(); ++it) {
            const JointActionCandidate& action = it->action;
            if (action.moveA != Stockfish::MOVE_NONE || action.moveB != Stockfish::MOVE_NONE) {
                board.unmake_moves(action.moveA, action.moveB);
            }
        }
    }
    
    // TensorRT is built for a fixed batch. Duplicate the last valid row so
    // underfilled batches never upload stale or uninitialized host memory.
    if (validInferenceCount > 0) {
        const __half* paddingSource = obs
            + static_cast<size_t>(validInferenceCount - 1) * NB_INPUT_VALUES();
        for (int batchIndex = validInferenceCount; batchIndex < batchSize; ++batchIndex) {
            std::copy_n(
                paddingSource, NB_INPUT_VALUES(),
                obs + static_cast<size_t>(batchIndex) * NB_INPUT_VALUES());
            if (wideInputs) {
                std::copy_n(
                    batch.wideExtras.data()
                        + static_cast<size_t>(validInferenceCount - 1) * NB_WIDE_EXTRA_VALUES,
                    NB_WIDE_EXTRA_VALUES,
                    batch.wideExtras.data() + static_cast<size_t>(batchIndex) * NB_WIDE_EXTRA_VALUES);
            }
        }
    }
}

void SearchThread::process_batch(
    SearchBatch& batch,
    const Engine::HalfInferenceOutputs& inferenceOutputs) {
    vector<LeafContext>& batchContexts = batch.contexts;
    int inferenceIdx = 0;
    for (auto& ctx : batchContexts) {
        if (ctx.isTerminal) {
            if (ctx.hasEvaluationReservation) {
                ctx.leaf->release_evaluation_reservation();
            }
            backup(ctx.trajectory, ctx.terminalValue);
        } else {
            if (SearchParams::ENABLE_MCTS_SOLVER
                && ctx.leaf->get_node_type() != NodeType::UNSOLVED) {
                ctx.leaf->release_evaluation_reservation();
                backup(ctx.trajectory, 0.0f);
                inferenceIdx++;
                continue;
            }

            // Non-terminal node - process NN output and expand
            const __half* batchValue = inferenceOutputs.value + inferenceIdx;
            const __half* batchPiA = inferenceOutputs.policyA
                + inferenceIdx * NB_POLICY_VALUES();
            const __half* batchPiB = inferenceOutputs.policyB
                + inferenceIdx * NB_POLICY_VALUES();
            const __half* batchWdl = inferenceOutputs.wdl
                ? inferenceOutputs.wdl + inferenceIdx * 3
                : nullptr;
            const __half* batchMovesLeft = inferenceOutputs.movesLeft
                ? inferenceOutputs.movesLeft + inferenceIdx
                : nullptr;
            const size_t jointFactorRank = inferenceOutputs.jointFactorRank;
            const size_t jointVocabularySize = NB_POLICY_VALUES() + 1;
            const __half* batchJointFactorsA = inferenceOutputs.jointFactorsA
                ? inferenceOutputs.jointFactorsA
                    + inferenceIdx * jointFactorRank * jointVocabularySize
                : nullptr;
            const __half* batchJointFactorsB = inferenceOutputs.jointFactorsB
                ? inferenceOutputs.jointFactorsB
                    + inferenceIdx * jointFactorRank * jointVocabularySize
                : nullptr;
            // Wait head: this row's pass-logit offsets (boards A, B), only
            // when asked for and the network has the output.
            const __half* batchWait = runtimeConfig.useWaitHead && inferenceOutputs.wait
                ? inferenceOutputs.wait + inferenceIdx * Engine::NB_WAIT_VALUES
                : nullptr;

            // Whether the team at this leaf may sit, from the clock state its
            // path reached it with.
            const bool leafTeamHasTimeAdvantage = ctx.forcedWait
                || ctx.time.can_sit(ctx.teamToPlay);
            
            vector<float> priorsA;
            vector<float> priorsB;
            
            // MOVE_NONE is always a valid option because it doesn't change the board state.
            // Even if in check, a team can "pass" on a board - the check persists until dealt with.
            // Double-pass requires time advantage and is invalid when both boards are on turn.
            // Without a time advantage and with both boards on turn, a pass on one
            // board is only legal when the other board captures.
            
            if (ctx.actionsA.size() == 1) {
                // Not on turn or no legal moves - MOVE_NONE is only option
                priorsA.push_back(1.0f);
            } else {
                // On turn with legal moves - can also pass (MOVE_NONE)
                // Wait head: the pass logit raised by the offset first. Not
                // on a planned board, whose pass entries are "decide later".
                priorsA = batchWait && ctx.plannedBoard != BOARD_A
                    ? get_normalized_probability_with_pass_offset(
                          batchPiA, ctx.policyIndicesA, runtimeConfig.policyTemperature,
                          __half2float(batchWait[BOARD_A]))
                    : get_normalized_probability(
                          batchPiA, ctx.policyIndicesA, runtimeConfig.policyTemperature);
            }
            
            if (ctx.actionsB.size() == 1) {
                // Not on turn or no legal moves - MOVE_NONE is only option
                priorsB.push_back(1.0f);
            } else {
                // On turn with legal moves - can also pass (MOVE_NONE)
                priorsB = batchWait && ctx.plannedBoard != BOARD_B
                    ? get_normalized_probability_with_pass_offset(
                          batchPiB, ctx.policyIndicesB, runtimeConfig.policyTemperature,
                          __half2float(batchWait[BOARD_B]))
                    : get_normalized_probability(
                          batchPiB, ctx.policyIndicesB, runtimeConfig.policyTemperature);
            }
            if (ctx.plannedBoard >= 0) {
                // Fix 2: the planned seat's policy (supplied drops at their
                // raw logits), "decide later" at least the free share, mates
                // on landing raised.
                shape_planned_priors(ctx.plannedBoard == BOARD_A ? priorsA : priorsB,
                                     ctx.plannedBoard == BOARD_A ? ctx.actionsA : ctx.actionsB,
                                     ctx.plannedMates, ctx.time.joint_plan_free_share());
            }

            // The priors as the network gave them, before the checks bonus:
            // kept by the node for self-play --record-prior, and the base of
            // the rank 11 first-visit-only ratios. Copied only when asked.
            const bool keepNetworkPriors = runtimeConfig.keepNetworkPriors
                || (runtimeConfig.enhancedChecksFirstVisit
                    && runtimeConfig.enhancedChecksThreshold > 0.0f);
            vector<float> networkPriorsA, networkPriorsB;
            if (keepNetworkPriors) {
                networkPriorsA = priorsA;
                networkPriorsB = priorsB;
            }

            if (runtimeConfig.enhancedChecksThreshold > 0.0f) {
                // Rank 11: checking moves below the threshold raised to it.
                SearchParams::enhance_check_priors(
                    priorsA, ctx.checksA, runtimeConfig.enhancedChecksThreshold);
                SearchParams::enhance_check_priors(
                    priorsB, ctx.checksB, runtimeConfig.enhancedChecksThreshold);
            }

            auto action_factors = [jointFactorRank, jointVocabularySize](
                const vector<Stockfish::Move>& actions,
                const vector<int>& policyIndices,
                const __half* factors) {
                vector<float> result;
                if (!factors || jointFactorRank == 0) {
                    return result;
                }
                result.reserve(actions.size() * jointFactorRank);
                for (size_t index = 0; index < actions.size(); ++index) {
                    const size_t policyIndex = actions[index] == Stockfish::MOVE_NONE
                        ? NB_POLICY_VALUES()
                        : static_cast<size_t>(policyIndices[index]);
                    for (size_t factor = 0; factor < jointFactorRank; ++factor) {
                        result.push_back(__half2float(
                            factors[factor * jointVocabularySize + policyIndex]));
                    }
                }
                return result;
            };
            const vector<float> jointFactorsA = action_factors(
                ctx.actionsA, ctx.policyIndicesA, batchJointFactorsA);
            const vector<float> jointFactorsB = action_factors(
                ctx.actionsB, ctx.policyIndicesB, batchJointFactorsB);

            // Expand leaf node and register in transposition table (MCGS)
            // Use leafTeamHasTimeAdvantage for the team making the move at this leaf.
            // The generator creates joint actions that THIS team will play.
            expand_leaf_node(ctx.leaf.get(), ctx.actionsA, ctx.actionsB,
                             priorsA, priorsB, leafTeamHasTimeAdvantage,
                             ctx.boardAOnTurn, ctx.boardBOnTurn,
                             ctx.capturesA, ctx.capturesB,
                             jointFactorsA, jointFactorsB,
                             jointFactorRank, ctx.leafHash, ctx.expansionKey,
                             ctx.plannedBoard, ctx.handTypesA, ctx.handTypesB,
                             // Spec v6: a depth-1 node of a triggered hybrid
                             // search, where the thinking seat lands a move.
                             ctx.time.hybrid_event_board() >= 0
                                 ? static_cast<uint8_t>(
                                       (1u << ctx.time.hybrid_event_board())
                                       | (ctx.time.hybrid_event_below_sit()
                                              ? HYBRID_MUST_MOVE_BELOW_SIT : 0u))
                                 : uint8_t{0},
                             keepNetworkPriors ? &networkPriorsA : nullptr,
                             keepNetworkPriors ? &networkPriorsB : nullptr);
            ctx.leaf->release_evaluation_reservation();
                
            // Backup value with WDL and moves-left shaping
            const float batchValueFloat = __half2float(*batchValue);
            float scalarValue = std::isfinite(batchValueFloat)
                ? std::clamp(batchValueFloat, -1.0f, 1.0f)
                : 0.0f;
            // D3: a wait leaf evaluated from the other team (collect_batch)
            // is that team's value: negate it, and read its WDL the other
            // way round.
            const bool otherTeamsValue =
                wait_node_planes_team(ctx.teamToPlay, ctx.forcedWait, ctx.time) != ctx.teamToPlay;
            if (otherTeamsValue) {
                scalarValue = -scalarValue;
            }

            float neuralValue = scalarValue;
            if (runtimeConfig.enableWdlEval && batchWdl) {
                const float lossLogit = __half2float(batchWdl[otherTeamsValue ? 2 : 0]);
                const float drawLogit = __half2float(batchWdl[1]);
                const float winLogit  = __half2float(batchWdl[otherTeamsValue ? 0 : 2]);

                if (std::isfinite(lossLogit) &&
                    std::isfinite(drawLogit) &&
                    std::isfinite(winLogit)) {
                    const float maxLogit =
                        std::max({lossLogit, drawLogit, winLogit});

                    const float expLoss = std::exp(lossLogit - maxLogit);
                    const float expDraw = std::exp(drawLogit - maxLogit);
                    const float expWin  = std::exp(winLogit - maxLogit);
                    const float sumExp  = expLoss + expDraw + expWin;

                    if (std::isfinite(sumExp) && sumExp > 0.0f) {
                        const float pLoss = expLoss / sumExp;
                        const float pDraw = expDraw / sumExp;
                        const float pWin  = expWin / sumExp;

                        const float wdlValue =
                            pWin - pLoss - runtimeConfig.drawContempt * pDraw;

                        const float wdlWeight =
                            std::clamp(runtimeConfig.wdlValueWeight, 0.0f, 1.0f);

                        neuralValue =
                            (1.0f - wdlWeight) * scalarValue +
                            wdlWeight * wdlValue;
                    }
                }
            }

            if (batchMovesLeft && runtimeConfig.movesLeftDiscount > 0.0f) {
                // Assuming the network predicts plies/100 in [0,1].
                const float normalizedPlies = std::clamp(
                    __half2float(*batchMovesLeft), 0.0f, 1.0f);

                const float discount = std::clamp(
                    runtimeConfig.movesLeftDiscount, 0.0f, 1.0f);

                neuralValue *= 1.0f - discount * normalizedPlies;
            }
            neuralValue = std::clamp(neuralValue, -1.0f, 1.0f);

            backup(ctx.trajectory, neuralValue);

            inferenceIdx++;
        }
    }
    
    searchInfo->increment_nodes(static_cast<int>(batchContexts.size()));
    searchInfo->increment_same_batch_collisions(batch.sameBatchCollisions);
    searchInfo->increment_reservation_collisions(batch.reservationCollisions);
    batchContexts.clear();
    batch.validInferenceCount = 0;
}

void SearchThread::abort_batch(SearchBatch& batch) {
    int completedTerminals = 0;
    for (LeafContext& ctx : batch.contexts) {
        if (ctx.hasEvaluationReservation) {
            ctx.leaf->release_evaluation_reservation();
        }
        if (ctx.isTerminal) {
            backup(ctx.trajectory, ctx.terminalValue);
            completedTerminals++;
        } else {
            cancel_virtual_losses(ctx.trajectory);
        }
    }
    searchInfo->increment_nodes(completedTerminals);
    searchInfo->increment_same_batch_collisions(batch.sameBatchCollisions);
    searchInfo->increment_reservation_collisions(batch.reservationCollisions);
    batch.contexts.clear();
    batch.validInferenceCount = 0;
}

void SearchThread::run_iteration(Board& board, Engine* engine,
                                 const TimeState& rootTime,
                                 const std::atomic<bool>* keepRunning) {
    ensureBufferSize(engine->getBatchSize());
    wideInputs = engine->wideInputs();

    if (pendingBatchIndex < 0) {
        SearchBatch& initialBatch = batches[0];
        collect_batch(initialBatch, board, rootTime, true);
        if (initialBatch.validInferenceCount == 0) {
            process_batch(initialBatch, {});
            return;
        }
        if (keepRunning && !keepRunning->load(std::memory_order_acquire)) {
            abort_batch(initialBatch);
            return;
        }
        if (!engine->enqueueInferenceHalf(
                initialBatch.observations, inferenceWorkerIndex,
                initialBatch.wideExtras.data())) {
            abort_batch(initialBatch);
            throw std::runtime_error("Batch inference submission failed");
        }
        pendingBatchIndex = 0;
    }

    const int completedBatchIndex = pendingBatchIndex;
    const int lookaheadBatchIndex = 1 - completedBatchIndex;
    SearchBatch& completedBatch = batches[completedBatchIndex];
    SearchBatch& lookaheadBatch = batches[lookaheadBatchIndex];

    collect_batch(lookaheadBatch, board, rootTime, false);

    Engine::HalfInferenceOutputs inferenceOutputs;
    if (!engine->synchronizeInferenceHalf(
            inferenceOutputs, inferenceWorkerIndex)) {
        pendingBatchIndex = -1;
        abort_batch(completedBatch);
        abort_batch(lookaheadBatch);
        throw std::runtime_error("Batch inference completion failed");
    }
    pendingBatchIndex = -1;

    // A mate or stop may land while inference is in flight. Release the
    // lookahead reservations instead of submitting another batch afterward.
    const auto stopRequested = [keepRunning] {
        return keepRunning && !keepRunning->load(std::memory_order_acquire);
    };
    if (runtimeConfig.submitBeforeBackup && !stopRequested()
        && lookaheadBatch.validInferenceCount > 0) {
        // The GPU computes the lookahead while this thread backs up. The
        // engine double-buffers its host outputs, so this enqueue does not
        // overwrite the outputs process_batch is about to read.
        if (!engine->enqueueInferenceHalf(
                lookaheadBatch.observations, inferenceWorkerIndex,
                lookaheadBatch.wideExtras.data())) {
            process_batch(completedBatch, inferenceOutputs);
            abort_batch(lookaheadBatch);
            throw std::runtime_error("Batch inference submission failed");
        }
        pendingBatchIndex = lookaheadBatchIndex;
        try {
            process_batch(completedBatch, inferenceOutputs);
        } catch (...) {
            // The worker's caller skips the pending-batch cleanup when a
            // search throws, so drain the lookahead here: no request may
            // outlive this search.
            pendingBatchIndex = -1;
            Engine::HalfInferenceOutputs discarded;
            engine->synchronizeInferenceHalf(discarded, inferenceWorkerIndex);
            abort_batch(lookaheadBatch);
            throw;
        }
        return;
    }
    process_batch(completedBatch, inferenceOutputs);

    if (stopRequested()) {
        abort_batch(lookaheadBatch);
        return;
    }
    if (lookaheadBatch.validInferenceCount == 0) {
        process_batch(lookaheadBatch, {});
        return;
    }
    if (!engine->enqueueInferenceHalf(
            lookaheadBatch.observations, inferenceWorkerIndex,
            lookaheadBatch.wideExtras.data())) {
        abort_batch(lookaheadBatch);
        throw std::runtime_error("Batch inference submission failed");
    }
    pendingBatchIndex = lookaheadBatchIndex;
}

void SearchThread::finish_pending_iteration(Board& board, Engine* engine,
                                            const TimeState& rootTime) {
    if (pendingBatchIndex < 0) {
        return;
    }

    const int completedBatchIndex = pendingBatchIndex;
    pendingBatchIndex = -1;
    SearchBatch& completedBatch = batches[completedBatchIndex];
    Engine::HalfInferenceOutputs inferenceOutputs;
    if (!engine->synchronizeInferenceHalf(
            inferenceOutputs, inferenceWorkerIndex)) {
        abort_batch(completedBatch);
        throw std::runtime_error("Batch inference completion failed");
    }
    process_batch(completedBatch, inferenceOutputs);
}

void SearchThread::discard_pending_iteration(Board& board, Engine* engine) {
    if (pendingBatchIndex < 0) {
        return;
    }

    const int completedBatchIndex = pendingBatchIndex;
    pendingBatchIndex = -1;
    SearchBatch& completedBatch = batches[completedBatchIndex];
    Engine::HalfInferenceOutputs dummyOutputs;
    engine->synchronizeInferenceHalf(dummyOutputs, inferenceWorkerIndex);
    abort_batch(completedBatch);
}

SearchThread::CanonicalChildResult SearchThread::canonicalize_child(
    Board& board,
    Node* parent,
    int childIdx,
    const JointActionCandidate& action,
    shared_ptr<Node>& child,
    bool& hasEvaluationReservation,
    const TimeState& childTime) {
    if (!runtimeConfig.enableMCGS || !runtimeConfig.enableTranspositions
        || !transpositionTable) {
        return {child->is_expanded(), nullptr};
    }
    if (child->get_hash() != 0) {
        return {child->is_expanded(), nullptr};
    }

    const uint64_t childHash = board.search_hash_key(
        child->get_team_to_play(), childTime);
    child->set_hash(childHash);

    shared_ptr<Node> canonicalNode = transpositionTable->insertOrGet(
        childHash, child);
    // The overwhelmingly common case is a new node. Avoid scanning the whole
    // trajectory unless the table actually supplied a different candidate.
    if (canonicalNode == child) {
        return {child->is_expanded(), nullptr};
    }
    const bool isAncestor = std::any_of(
        trajectoryBuffer.begin(), trajectoryBuffer.end(),
        [&canonicalNode](const TrajectoryEntry& entry) {
            return entry.node == canonicalNode.get();
        });
    // Retain the guard as corruption/collision defence even though team is now
    // encoded in the search hash.
    const bool teamMismatch =
        canonicalNode->get_team_to_play() != child->get_team_to_play();
    if (isAncestor || teamMismatch) {
        return {child->is_expanded(), nullptr};
    }

    if (hasEvaluationReservation) {
        child->release_evaluation_reservation();
        hasEvaluationReservation = false;
    }
    parent->replace_child(childIdx, canonicalNode);
    child = std::move(canonicalNode);

    if (child->is_expanded()) {
        return {true, nullptr};
    }
    if (child->get_node_type() != NodeType::UNSOLVED) {
        return {false, nullptr};
    }
    if (!child->try_reserve_evaluation()) {
        parent->remove_virtual_loss(childIdx);
        board.unmake_moves(action.moveA, action.moveB);
        return {false, child};
    }
    if (child->is_expanded()
        || child->get_node_type() != NodeType::UNSOLVED) {
        child->release_evaluation_reservation();
        return {child->is_expanded(), nullptr};
    }

    hasEvaluationReservation = true;
    return {false, nullptr};
}

/**
 * @brief Selects a leaf node and expands all actions in policy order with MCGS.
 * 
 * MCGS Enhancement: When expanding a new child, checks the transposition table
 * first. If the resulting position already exists, reuses that node instead of
 * creating a new one. This transforms the tree into a DAG for better convergence.
 * 
 * @param board The current board state (will be modified during selection)
 * @param rootTime Clock state at the root. Each action on the way down is
 *        charged to the team playing it, so every node is judged - who may
 *        sit, its hash, its terminal status - by the clock its path reached.
 */
LeafSelection SearchThread::select_and_expand(
    Board& board,
    bool teamHasTimeAdvantage,
    const std::unordered_set<const Node*>* blockedNodes) {
    const Stockfish::Color rootTeam = root
        ? root->get_team_to_play() : Stockfish::WHITE;
    return select_and_expand(
        board, TimeState::legacy(rootTeam, teamHasTimeAdvantage), blockedNodes);
}

LeafSelection SearchThread::select_and_expand(
    Board& board,
    const TimeState& rootTime,
    const std::unordered_set<const Node*>* blockedNodes) {
    shared_ptr<Node> currentNode = rootOwner.lock();
    if (!currentNode) {
        return {};
    }
    shared_ptr<Node> nextNode;
    int childIdx;
    bool hasEvaluationReservation = false;
    TimeState pathTime = rootTime;
    const Node* const searchRoot = currentNode.get();
    // The clock state after the current node's team plays its action, read
    // from the position before that action is made.
    // A durative clock (DurativeTree) also needs to know which boards the
    // action moved on: a pass there lasts until the other board's next event.
    auto time_after_action = [&](Node& node, const JointActionCandidate& action) {
        TimeState next = pathTime;
        const Stockfish::Color actingTeam = node.get_team_to_play();
        if (next.is_durative()) {
            // The pieces the action sends to the partners' pockets: delayed
            // transfer and the last-capture tie rule read them. A planned
            // half (fix 2) becomes its seat's committed move.
            return durative_time_after(next, board, actingTeam, action);
        }
        if (next.is_real_joint()) {
            return next.after_real_joint(
                actingTeam, action.moveA != Stockfish::MOVE_NONE,
                action.moveB != Stockfish::MOVE_NONE,
                board.hand_piece_type(BOARD_A, action.moveA),
                board.hand_piece_type(BOARD_B, action.moveB));
        }
        next.advance(actingTeam, board.on_turn_on_both_boards(actingTeam));
        if (runtimeConfig.hybridEventBoard >= 0 && &node == searchRoot) {
            // Spec v6 H3, step 4: below the root of a triggered search the
            // opponent seat thinking on the event board lands a move (its
            // pass there is illegal at depth 1), below every root child or
            // only below the hybrid sit, the root's one action passing on
            // both boards.
            const bool hybridSit = action.moveA == Stockfish::MOVE_NONE
                && action.moveB == Stockfish::MOVE_NONE;
            if (runtimeConfig.hybridEventLands == SearchParams::HYBRID_EVENT_LANDS_ALL
                || (runtimeConfig.hybridEventLands == SearchParams::HYBRID_EVENT_LANDS_SIT
                    && hybridSit)) {
                // Only the sit's mark keeps proofs that need the event
                // (reported as "assumes event"); below a moving child the
                // node proves nothing the dropped pass could refute.
                next = next.with_hybrid_event(runtimeConfig.hybridEventBoard, hybridSit);
            }
        }
        return next;
    };

    // Root node has no incoming action, -1 means no child selected yet
    trajectoryBuffer.emplace_back(currentNode, JointActionCandidate(), -1);
    int collapsedWaits = 0;

    auto try_collapse_forced_wait = [&]() -> bool {
        if (!pathTime.collapse_wait_nodes() || currentNode.get() == searchRoot
            || !hasEvaluationReservation || collapsedWaits >= 8
            || currentNode->get_node_type() != NodeType::UNSOLVED) {
            return false;
        }
        const Stockfish::Color leafTeam = currentNode->get_team_to_play();
        if (pathTime.outcome_for(leafTeam).has_value()) {
            return false;
        }
        if (!leaf_turn(board, leafTeam, pathTime).forcedWait) {
            return false;
        }
        const Stockfish::Color rootTeam =
            verdictTeam.value_or(searchRoot->get_team_to_play());
        if (classify_terminal_position(board, leafTeam, rootTeam, pathTime,
                                       {1, 1}) != TerminalOutcome::NONE) {
            return false;
        }
        const uint64_t leafHash = board.search_hash_key(leafTeam, pathTime);
        const uint32_t expansionKey =
            durative_expansion_key(board, leafTeam, pathTime);
        static const std::vector<Stockfish::Move> kPassActions = {
            Stockfish::MOVE_NONE};
        static const std::vector<float> kUnitPrior = {1.0f};
        static const std::vector<uint8_t> kNoCapture = {0};
        expand_leaf_node(currentNode.get(), kPassActions, kPassActions,
                         kUnitPrior, kUnitPrior, true, true, false,
                         kNoCapture, kNoCapture, {}, {}, 0, leafHash,
                         expansionKey);
        currentNode->release_evaluation_reservation();
        hasEvaluationReservation = false;
        ++collapsedWaits;
        return true;
    };

    while (true) {
        if (blockedNodes && blockedNodes->contains(currentNode.get())) {
            return {
                nullptr,
                false,
                currentNode->is_evaluation_pending() ? currentNode : nullptr,
                currentNode};
        }

        if (SearchParams::ENABLE_MCTS_SOLVER
            && currentNode->get_node_type() != NodeType::UNSOLVED) {
            break;
        }

        // If not expanded, this is a leaf node
        if (!currentNode->is_expanded()) {
            if (!hasEvaluationReservation) {
                if (!currentNode->try_reserve_evaluation()) {
                    return {nullptr, false, currentNode, currentNode};
                }
                if (currentNode->is_expanded()
                    || currentNode->get_node_type() != NodeType::UNSOLVED) {
                    currentNode->release_evaluation_reservation();
                    continue;
                }
                hasEvaluationReservation = true;
            }
            if (try_collapse_forced_wait()) {
                continue;
            }
            break;
        }

        std::optional<MateCandidateHint> mateHint;
        if (SearchParams::internal_mate_probe_bias_enabled(
                runtimeConfig.internalMateProbeMode)
            && mateCandidateTable) {
            const uint64_t positionHash = currentNode->get_hash();
            if (positionHash != 0) {
                mateHint = mateCandidateTable->lookup(positionHash);
            }
        }

        // Grow the large Cartesian joint-action space as the node earns visits.
        const JointActionCandidate* hintAction =
            mateHint ? &mateHint->action : nullptr;
        if (currentNode->should_expand_new_child(runtimeConfig, hintAction)) {
            // Expand first to atomically get the action
            JointActionCandidate expandedAction;
            bool expandedChildReserved = false;
            nextNode = currentNode->expand_next_joint_child(
                nullptr, 0, expandedAction, runtimeConfig, &childIdx, true,
                &expandedChildReserved, true, hintAction);
            
            if (nextNode) {
                const TimeState childTime = time_after_action(
                    *currentNode, expandedAction);
                // Make moves with the actual expanded action
                board.make_moves(expandedAction.moveA, expandedAction.moveB);

                const CanonicalChildResult canonicalResult = canonicalize_child(
                    board, currentNode.get(), childIdx, expandedAction, nextNode,
                    expandedChildReserved, childTime);
                if (canonicalResult.pendingEvaluation) {
                    return {
                        nullptr, false, canonicalResult.pendingEvaluation,
                        canonicalResult.pendingEvaluation};
                }
                if (blockedNodes && blockedNodes->contains(nextNode.get())) {
                    if (expandedChildReserved) {
                        nextNode->release_evaluation_reservation();
                    }
                    currentNode->remove_virtual_loss(childIdx);
                    board.unmake_moves(
                        expandedAction.moveA, expandedAction.moveB);
                    return {nullptr, false, nullptr, nextNode};
                }

                // Update the parent trajectory entry with the selected child index
                trajectoryBuffer.back().selectedChildIdx = childIdx;
                
                trajectoryBuffer.emplace_back(nextNode, expandedAction, -1);
                pathTime = childTime;

                if (canonicalResult.expanded) {
                    currentNode = nextNode;
                    hasEvaluationReservation = false;
                    continue;
                }
                if (pathTime.collapse_wait_nodes() && expandedChildReserved) {
                    currentNode = nextNode;
                    hasEvaluationReservation = true;
                    if (try_collapse_forced_wait()) {
                        continue;
                    }
                }
                
                // Return the newly expanded leaf
                LeafSelection expandedLeaf{nextNode, expandedChildReserved};
                expandedLeaf.time = pathTime;
                return expandedLeaf;
            }
        }

        // Standard PUCT selection among expanded children
        Node::ChildSelection selection =
            currentNode->select_child_and_apply_virtual_loss(
                runtimeConfig, blockedNodes, hintAction);
        if (!selection.child || selection.childIdx < 0) {
            if (!selection.pendingEvaluation
                && currentNode->should_expand_new_child(runtimeConfig, hintAction)) {
                continue;
            }
            return {
                nullptr, false, selection.pendingEvaluation, currentNode};
        }
        nextNode = selection.child;
        childIdx = selection.childIdx;
        hasEvaluationReservation = selection.hasEvaluationReservation;

        JointActionCandidate action = currentNode->get_joint_action(childIdx);
        const TimeState childTime = time_after_action(*currentNode, action);
        board.make_moves(action.moveA, action.moveB);

        const CanonicalChildResult canonicalResult = canonicalize_child(
            board, currentNode.get(), childIdx, action, nextNode,
            hasEvaluationReservation, childTime);
        if (canonicalResult.pendingEvaluation) {
            return {
                nullptr, false, canonicalResult.pendingEvaluation,
                canonicalResult.pendingEvaluation};
        }
        if (blockedNodes && blockedNodes->contains(nextNode.get())) {
            if (hasEvaluationReservation) {
                nextNode->release_evaluation_reservation();
            }
            currentNode->remove_virtual_loss(childIdx);
            board.unmake_moves(action.moveA, action.moveB);
            return {nullptr, false, nullptr, nextNode};
        }

        // Update the parent trajectory entry with the selected child index
        trajectoryBuffer.back().selectedChildIdx = childIdx;
        trajectoryBuffer.emplace_back(nextNode, action, -1);
        currentNode = nextNode;
        pathTime = childTime;
    }

    LeafSelection selected{currentNode, hasEvaluationReservation};
    selected.time = pathTime;
    return selected;
}

/**
 * @brief Expands a leaf node with joint action candidates using lazy priority queue.
 * Thread-safe: Uses atomic try_init_and_expand to prevent race conditions.
 * 
 * MCGS Enhancement: After initializing the leaf node, we register the first child
 * in the transposition table. Note that during leaf expansion, the first child's
 * position hash is not known yet (would require making moves), so we only register
 * the leaf node itself. Child transpositions are handled during select_and_expand.
 * 
 * @param teamHasTimeAdvantage If true, team is up on time and can sit when on turn
 * @param boardAOnTurn True if it's this team's turn on board A
 * @param boardBOnTurn True if it's this team's turn on board B
 * @param positionHash Zobrist hash of the leaf position for transposition table
 */
void SearchThread::expand_leaf_node(Node* leaf,
                                    const vector<Stockfish::Move>& actionsA,
                                    const vector<Stockfish::Move>& actionsB,
                                    const vector<float>& priorsA,
                                    const vector<float>& priorsB,
                                    bool teamHasTimeAdvantage,
                                    bool boardAOnTurn,
                                    bool boardBOnTurn,
                                    const vector<uint8_t>& capturesA,
                                    const vector<uint8_t>& capturesB,
                                    const vector<float>& jointFactorsA,
                                    const vector<float>& jointFactorsB,
                                    size_t jointFactorRank,
                                    uint64_t positionHash,
                                    uint32_t expansionKey,
                                    int plannedBoard,
                                    const vector<uint8_t>& handTypesA,
                                    const vector<uint8_t>& handTypesB,
                                    uint8_t mustMoveBoards,
                                    const vector<float>* networkPriorsA,
                                    const vector<float>* networkPriorsB) {
    // Store the position hash in the node for MCGS
    if (positionHash != 0) {
        leaf->set_hash(positionHash);
    }
    
    // Atomically try to initialize and expand if not already done
    // This is safe for concurrent access from multiple threads
    leaf->try_init_and_expand(actionsA, actionsB, priorsA, priorsB,
                              teamHasTimeAdvantage, boardAOnTurn, boardBOnTurn,
                              runtimeConfig, capturesA, capturesB,
                              jointFactorsA, jointFactorsB, jointFactorRank,
                              expansionKey, plannedBoard, handTypesA, handTypesB,
                              mustMoveBoards, networkPriorsA, networkPriorsB);
    
    // Note: The first child created during try_init_and_expand doesn't have its
    // hash computed yet (would require board access). However, when that child
    // is later traversed through select_and_expand, if it's unexpanded, the
    // transposition lookup will happen at that time based on the board state.
    // This is slightly less efficient than computing the hash during expansion,
    // but avoids complexity of passing the board to try_init_and_expand.
}
