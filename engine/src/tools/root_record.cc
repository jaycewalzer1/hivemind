#include "tools/root_record.h"

#include <algorithm>
#include <map>
#include <stdexcept>

#include "environment/planes.h"
#include "tools/selfplay_policy.h"

namespace root_record {

int policy_index(Board& board, int boardNumber, Stockfish::Move move) {
    const int idx = get_fast_policy_index(move, board.side_to_move(boardNumber));
    if (idx < 0) {
        throw std::runtime_error("Move is absent from policy map: " + board.uci_move(boardNumber, move));
    }
    return idx;
}

std::vector<distill::PolicyEntry> distill_search_policy(
    Board& board,
    int boardNumber,
    bool onTurn,
    const std::vector<RootEdgeStats>& edges) {
    std::vector<distill::PolicyEntry> entries;
    if (!onTurn) {
        return entries;
    }
    std::map<Stockfish::Move, uint64_t> visitsByMove;
    uint64_t totalVisits = 0;
    for (const RootEdgeStats& edge : edges) {
        if (edge.visits <= 0) {
            continue;
        }
        const Stockfish::Move move = boardNumber == BOARD_A ? edge.action.moveA : edge.action.moveB;
        visitsByMove[move] += static_cast<uint64_t>(edge.visits);
        totalVisits += static_cast<uint64_t>(edge.visits);
    }
    if (totalVisits == 0) {
        throw std::runtime_error("Search returned no visited root edges");
    }
    const std::vector<Stockfish::Move> actions = distill::policy_actions(board, boardNumber);
    entries.reserve(actions.size());
    uint64_t covered = 0;
    for (const Stockfish::Move move : actions) {
        const auto found = visitsByMove.find(move);
        const uint64_t visits = found == visitsByMove.end() ? 0 : found->second;
        covered += visits;
        entries.push_back({static_cast<uint16_t>(policy_index(board, boardNumber, move)),
                           distill::half_bits(__float2half_rn(
                               static_cast<float>(visits) / static_cast<float>(totalVisits)))});
    }
    if (covered != totalVisits) {
        throw std::runtime_error("Search visited a move outside the legal policy moves");
    }
    return entries;
}

std::vector<RootEdgeStats> record_edges(const std::vector<RootEdgeStats>& edges, NodeType rootType,
                                        const JointActionCandidate& choice, bool certifiedChoice,
                                        bool hybridTriggered) {
    return hybridTriggered ? hybrid_policy_edges(edges, rootType, choice, certifiedChoice)
                           : selfplay_policy_edges(edges, rootType, choice, certifiedChoice);
}

distill::Record search_record(Board& board, Stockfish::Color team, const TimeState& clock,
                              const std::vector<RootEdgeStats>& edges, float rootQ, uint16_t ply) {
    std::vector<__half> planes(NB_INPUT_VALUES());
    distill::Record record;
    board_to_planes(board, planes.data(), team, clock);
    distill::pack_planes(planes.data(), record);
    record.value = rootQ;
    record.ply = ply;
    record.policy[0] = distill_search_policy(board, BOARD_A, board.side_to_move(BOARD_A) == team, edges);
    record.policy[1] = distill_search_policy(board, BOARD_B, board.side_to_move(BOARD_B) == ~team, edges);
    return record;
}

void attach_prior(distill::Record& record, Board& board,
                  const std::array<std::vector<std::pair<Stockfish::Move, float>>, 2>& priors) {
    record.hasPrior = false;
    record.prior[0].clear();
    record.prior[1].clear();
    if (priors[0].empty() || priors[1].empty()
        || (record.policy[0].empty() && record.policy[1].empty())) {
        return;
    }
    for (int boardNumber : {BOARD_A, BOARD_B}) {
        const size_t index = static_cast<size_t>(boardNumber);
        if (record.policy[index].empty()) {
            continue;
        }
        const std::vector<Stockfish::Move> actions = distill::policy_actions(board, boardNumber);
        if (actions.size() != record.policy[index].size()) {
            throw std::runtime_error("Record prior: the policy entries are not the board's actions");
        }
        std::vector<uint16_t>& values = record.prior[index];
        values.reserve(actions.size());
        for (const Stockfish::Move move : actions) {
            float prior = 0.0f;
            for (const auto& [rootMove, rootPrior] : priors[index]) {
                if (rootMove == move) {
                    prior = rootPrior;
                    break;
                }
            }
            values.push_back(distill::half_bits(__float2half_rn(prior)));
        }
    }
    record.hasPrior = true;
}

void finish_record(distill::Record& record, int outcome, bool finished, bool resigned, size_t remaining) {
    record.outcome = static_cast<int8_t>(outcome);
    if (finished) {
        record.wdl = {0.0f, 0.0f, 0.0f};
        record.wdl[static_cast<size_t>(outcome + 1)] = 1.0f;
        remaining = std::min<size_t>(remaining, 100);
        record.movesLeft = resigned
            ? distill::MOVES_LEFT_UNKNOWN
            : distill::half_bits(__float2half_rn(static_cast<float>(remaining) / 100.0f));
    }
}

}  // namespace root_record
