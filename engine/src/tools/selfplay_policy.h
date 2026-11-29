#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "search/agent.h"
#include "search/search_params.h"

inline std::vector<RootEdgeStats> selfplay_policy_edges(
    const std::vector<RootEdgeStats>& edges, NodeType rootType,
    const JointActionCandidate& choice, bool certifiedChoice) {
    if (certifiedChoice || rootType == NodeType::LOSS) {
        return {{choice, 1, 0.0f}};
    }
    const bool hasAlternative = std::any_of(edges.begin(), edges.end(), [](const RootEdgeStats& edge) {
        return edge.childType != NodeType::WIN;
    });
    std::vector<RootEdgeStats> eligible;
    for (const RootEdgeStats& edge : edges) {
        if (rootType == NodeType::WIN ? edge.childType == NodeType::LOSS
                                     : !hasAlternative || edge.childType != NodeType::WIN) {
            eligible.push_back(edge);
        }
    }
    if (eligible.empty()) {
        throw std::runtime_error("Solved root has no eligible policy edges");
    }
    if (std::none_of(eligible.begin(), eligible.end(), [](const RootEdgeStats& edge) {
            return edge.visits > 0;
        })) {
        for (RootEdgeStats& edge : eligible) {
            edge.visits = 1;
        }
    }
    return eligible;
}

/**
 * Spec v6 review fix: the policy target of a triggered hybrid search, which
 * never holds the root's hybrid sit (the action passing on both boards; the
 * sit plane says it is illegal here). The sit's edge is dropped before the
 * solved-root filter, and a proof that stood only through the sit (a root
 * WIN with no other lost child, or the sit as the certified or LOSS-root
 * choice) no longer narrows the target: the other edges are read as an
 * unsolved root's.
 */
inline std::vector<RootEdgeStats> hybrid_policy_edges(
    const std::vector<RootEdgeStats>& edges, NodeType rootType,
    const JointActionCandidate& choice, bool certifiedChoice) {
    const auto isSit = [](const JointActionCandidate& action) {
        return action.moveA == Stockfish::MOVE_NONE && action.moveB == Stockfish::MOVE_NONE;
    };
    std::vector<RootEdgeStats> moves;
    for (const RootEdgeStats& edge : edges) {
        if (!isSit(edge.action)) {
            moves.push_back(edge);
        }
    }
    if (moves.empty()) {
        return selfplay_policy_edges(edges, rootType, choice, certifiedChoice);
    }
    const bool sitChoice = isSit(choice);
    if (rootType == NodeType::WIN
        && std::none_of(moves.begin(), moves.end(), [](const RootEdgeStats& edge) {
               return edge.childType == NodeType::LOSS;
           })) {
        rootType = NodeType::UNSOLVED;
    }
    if (sitChoice && rootType == NodeType::LOSS) {
        rootType = NodeType::UNSOLVED;
    }
    return selfplay_policy_edges(moves, rootType, choice, certifiedChoice && !sitChoice);
}

/**
 * Strength plan rank 9: KataGo's policy target pruning (Wu 2019, arXiv
 * 1902.10565 sec. 3.1) of a root searched with forced playouts. c* is the
 * edge with the most visits (the first on a tie). Every other edge that was
 * in the forced-playout scope (RootEdgeStats::forcedScope), visited and
 * unsolved loses up to floor(sqrt(k P N)) visits, as long as its PUCT stays
 * below c*'s: Q + c sqrt(N) P / (1 + n) < PUCT(c*), with c the root's
 * cpuct at N. An edge so reduced to one visit or none is pruned to zero.
 * N is @p rootVisits (the visits of every root edge before any filter).
 * Run on the edges the target is written from (after the solved-root and
 * hybrid filters); k <= 0 or a single edge returns them unchanged.
 */
inline std::vector<RootEdgeStats> prune_policy_target(std::vector<RootEdgeStats> edges, float k,
                                                     float cpuctInit, float cpuctBase,
                                                     uint64_t rootVisits) {
    if (!(k > 0.0f) || edges.size() < 2 || rootVisits == 0) {
        return edges;
    }
    size_t best = 0;
    for (size_t index = 1; index < edges.size(); ++index) {
        if (edges[index].visits > edges[best].visits) {
            best = index;
        }
    }
    const float n = static_cast<float>(rootVisits);
    const float explore = SearchParams::get_cpuct(n, cpuctInit, cpuctBase) * std::sqrt(n);
    const RootEdgeStats& top = edges[best];
    const float bestPuct = top.q + explore * top.prior / (1.0f + static_cast<float>(top.visits));
    for (size_t index = 0; index < edges.size(); ++index) {
        RootEdgeStats& edge = edges[index];
        if (index == best || !edge.forcedScope || edge.visits <= 0
            || edge.childType != NodeType::UNSOLVED) {
            continue;
        }
        const float gap = bestPuct - edge.q;
        if (!(gap > 0.0f)) {
            continue;  // already at or above c*'s PUCT: nothing may go
        }
        // The fewest visits that keep this edge's PUCT below c*'s.
        const float bound = explore * edge.prior / gap - 1.0f;
        const int floorVisits = bound < 0.0f ? 0 : static_cast<int>(std::floor(bound)) + 1;
        const int forced = static_cast<int>(std::floor(SearchParams::forced_playouts(k, edge.prior, n)));
        const int kept = std::min(edge.visits, std::max(edge.visits - forced, floorVisits));
        edge.visits = kept < edge.visits && kept <= 1 ? 0 : kept;
    }
    return edges;
}
