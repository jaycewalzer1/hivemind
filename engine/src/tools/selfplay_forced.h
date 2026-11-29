#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "search/search_params.h"

/**
 * Strength plan rank 9 (docs/strength_plan_2026-11-28.md; KataGo, Wu 2019,
 * arXiv 1902.10565 sec. 3.1): forced playouts at the search root and policy
 * target pruning of the recorded visits, for self-play and reanalyse. All
 * off by default (k = 0), and off nothing changes: no search reads the
 * runtime fields and no target is touched.
 *
 * - k > 0: at each root (learner searches only in league games), an edge in
 *   scope with fewer than sqrt(k P N) visits is selected first (N the root's
 *   visits, P the edge's prior after noise).
 * - scope: SearchParams::FORCED_PLAYOUTS_PASS_DROP (an edge that drops a
 *   piece, or waits on a board with a move, on either board; the default) or
 *   FORCED_PLAYOUTS_ALL (every expanded root edge, as KataGo).
 * - pruning (-1 = on exactly when k > 0): the recorded policy target, and
 *   the visits a played move is sampled from, are pruned as KataGo does
 *   (selfplay_policy.h prune_policy_target).
 *
 * Root edges that progressive widening has not generated get no forced
 * playouts: only expanded children are visible to the selection.
 */
struct ForcedPlayouts {
    float k = 0.0f;
    uint8_t edges = SearchParams::FORCED_PLAYOUTS_PASS_DROP;
    int pruning = -1;

    bool active() const { return k > 0.0f; }
    bool pruning_on() const { return pruning < 0 ? active() : pruning == 1; }

    void validate() const {
        if (!(std::isfinite(k) && k >= 0.0f && k <= 100.0f)) {
            throw std::invalid_argument("--forced-playouts-k must be in [0, 100]");
        }
        if (pruning == 1 && !active()) {
            throw std::invalid_argument("--policy-target-pruning true needs --forced-playouts-k > 0");
        }
        if (edges != SearchParams::FORCED_PLAYOUTS_PASS_DROP && !active()) {
            throw std::invalid_argument("--forced-playouts-edges needs --forced-playouts-k > 0");
        }
    }

    /** The search's runtime fields (left at stock when off). */
    void apply(SearchParams::RuntimeConfig& search) const {
        if (active()) {
            search.forcedPlayoutsK = k;
            search.forcedPlayoutsEdges = edges;
        }
    }

    /** Parses one of the three options into this; false if @p option is not one. */
    bool parse(const std::string& option, const std::string& value) {
        if (option == "--forced-playouts-k") {
            k = std::stof(value);
        } else if (option == "--forced-playouts-edges") {
            if (value == "pass-drop") edges = SearchParams::FORCED_PLAYOUTS_PASS_DROP;
            else if (value == "all") edges = SearchParams::FORCED_PLAYOUTS_ALL;
            else throw std::invalid_argument("--forced-playouts-edges expects pass-drop or all, got: " + value);
        } else if (option == "--policy-target-pruning") {
            if (value == "true" || value == "1" || value == "on") pruning = 1;
            else if (value == "false" || value == "0" || value == "off") pruning = 0;
            else throw std::invalid_argument("--policy-target-pruning expects true or false, got: " + value);
        } else {
            return false;
        }
        return true;
    }
};
