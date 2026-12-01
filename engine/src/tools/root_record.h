#pragma once

#include <cstddef>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "environment/board.h"
#include "search/agent.h"
#include "tools/distill_data.h"

/**
 * @brief The HDST record of one searched decision, shared by self-play
 * (`selfplay --distill-output`) and the UCI engine's RecordSearches option
 * (spec v8 6.1), so a decision recorded in an arena game is exactly the
 * record self-play would write for the same root.
 *
 * A record holds the root's planes (board, team and the TimeState the search
 * rooted on), the root Q as its value, both boards' search policies over every
 * legal move and the pass (empty for a board the team is not on turn on) and
 * the decision's ply. Outcome, WDL and moves-left are set when the game ends
 * (finish_record).
 */
namespace root_record {

/// The policy-map index of `move` on `boardNumber`; throws if the map lacks it.
int policy_index(Board& board, int boardNumber, Stockfish::Move move);

/// A board's search policy over all of its legal moves and the pass (zero for
/// the ones the search did not visit), for distillation. Empty when the board
/// is not on turn.
std::vector<distill::PolicyEntry> distill_search_policy(
    Board& board, int boardNumber, bool onTurn, const std::vector<RootEdgeStats>& edges);

/**
 * The edges a searched decision's record is built from, as self-play filters
 * them: selfplay_policy_edges, or hybrid_policy_edges when the search's hybrid
 * trigger fired (`hybridTriggered`: HybridReport::trigger.mask != 0).
 */
std::vector<RootEdgeStats> record_edges(const std::vector<RootEdgeStats>& edges, NodeType rootType,
                                        const JointActionCandidate& choice, bool certifiedChoice,
                                        bool hybridTriggered);

/**
 * A searched decision's record: planes from `board`, `team` and `clock`, value
 * `rootQ`, policies from `edges` (already filtered by record_edges), `ply`.
 * Outcome unknown, WDL zero, moves-left 0 until finish_record.
 */
distill::Record search_record(Board& board, Stockfish::Color team, const TimeState& clock,
                              const std::vector<RootEdgeStats>& edges, float rootQ, uint16_t ply);

/**
 * The game-end targets: `outcome` (-1, 0, 1 from the record's team) always;
 * when the game `finished` (not cut off at a ply limit) a one-hot WDL and the
 * moves-left `remaining` decisions (capped at 100) / 100, or
 * MOVES_LEFT_UNKNOWN when it was `resigned`.
 */
/**
 * Self-play --record-prior: sets `record`'s prior (HDST v4) from the search
 * root's network priors per board (Agent::root_network_priors), one value per
 * policy entry in the entries' order (policy_actions): the prior of that move
 * at the root, 0 for a move the root had no prior for. Leaves hasPrior false
 * when the root kept no priors or the record has no policy entries.
 */
void attach_prior(distill::Record& record, Board& board,
                  const std::array<std::vector<std::pair<Stockfish::Move, float>>, 2>& priors);

void finish_record(distill::Record& record, int outcome, bool finished, bool resigned, size_t remaining);

}  // namespace root_record
