#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "search/search_params.h"

/**
 * @brief Search options that UCI has as setoption names, for the command-line
 * tools (strength plan 2026-11-28 ranks 4, 9, 11, 12 and the wait head; main
 * repo docs/time_strength_runs.md section 8).
 *
 * Every field is unset by default, and apply() only writes the fields that
 * are set, so a tool given none of these options searches exactly as before.
 *
 * - tournament: `--contender-<name> <value>` and `--baseline-<name> <value>`,
 *   every name below (SearchKnobScope::TOURNAMENT).
 * - selfplay and reanalyse: `--<name> <value>` for the strength plan names
 *   (SearchKnobScope::SELFPLAY: cpuct-init, cpuct-base, fpu-reduction,
 *   dynamic-fpu, policy-temperature, variance-scaled-cpuct,
 *   variance-cpuct-scale, enhanced-checks, enhanced-checks-first-visit,
 *   root-epsilon-greedy). Self-play has its own --wait-head, --forced-playouts-*
 *   and mate/scan options, so those stay with it.
 *
 * Values are plain numbers, not UCI permille: --contender-enhanced-checks 0.1
 * is UCI EnhancedChecksPermille 100.
 */
enum class SearchKnobScope { SELFPLAY, TOURNAMENT };

struct SearchKnobs {
    // Rank 4 (UCI CPUCTInitPermille, CPUCTBase, FPUReductionPermille,
    // DynamicFPU, PolicyTemperaturePermille). Selfplay scope only: the
    // tournament has its own --{side}-cpuct-init, -fpu-reduction and
    // -policy-temperature.
    std::optional<float> cpuctInit;
    std::optional<float> fpuReduction;
    std::optional<float> policyTemperature;
    std::optional<float> cpuctBase;
    std::optional<bool> dynamicFpu;
    // Rank 12 (VarianceScaledCpuct, VarianceCpuctScalePermille).
    std::optional<bool> varianceScaledCpuct;
    std::optional<float> varianceCpuctScale;
    // Rank 11 (EnhancedChecksPermille, EnhancedChecksFirstVisit,
    // RootEpsilonGreedyPermille).
    std::optional<float> enhancedChecks;
    std::optional<bool> enhancedChecksFirstVisit;
    std::optional<float> rootEpsilonGreedy;
    // Tournament only: the wait head (UseWaitHead), rank 9 forced playouts
    // (self-play's --forced-playouts-k/-edges), and the other UCI search
    // switches (DrawContemptPermille, MateProbe, FrozenRace,
    // ConditionalMateProbe, CertifySelectedMove, InternalMateProbe,
    // GumbelRootSearch and its RootGumbel* settings).
    std::optional<bool> waitHead;
    std::optional<float> forcedPlayoutsK;
    std::optional<uint8_t> forcedPlayoutsEdges;
    std::optional<float> drawContempt;
    std::optional<bool> mateProbe;
    std::optional<bool> frozenRace;
    std::optional<bool> conditionalMateProbe;
    std::optional<bool> certifySelectedMove;
    std::optional<SearchParams::InternalMateProbeMode> internalMateProbe;
    std::optional<bool> gumbelRootSearch;
    std::optional<int> rootGumbelPoolSize;
    std::optional<int> rootGumbelInitialCandidates;
    std::optional<int> rootGumbelReplenishment;
    std::optional<float> rootGumbelValueScale;
    std::optional<int> rootGumbelMaxRoundVisits;
    std::optional<int> smartPruningPermille;

    /** Writes the set fields into @p search; leaves every other field alone. */
    void apply(SearchParams::RuntimeConfig& search) const {
        if (cpuctInit) search.cpuctInit = *cpuctInit;
        if (fpuReduction) search.fpuReduction = *fpuReduction;
        if (policyTemperature) search.policyTemperature = *policyTemperature;
        if (cpuctBase) search.cpuctBase = *cpuctBase;
        if (dynamicFpu) search.enableDynamicFpu = *dynamicFpu;
        if (varianceScaledCpuct) search.varianceScaledCpuct = *varianceScaledCpuct;
        if (varianceCpuctScale) search.varianceCpuctScale = *varianceCpuctScale;
        if (enhancedChecks) search.enhancedChecksThreshold = *enhancedChecks;
        if (enhancedChecksFirstVisit) search.enhancedChecksFirstVisit = *enhancedChecksFirstVisit;
        if (rootEpsilonGreedy) search.rootEpsilonGreedy = *rootEpsilonGreedy;
        if (waitHead) search.useWaitHead = *waitHead;
        if (forcedPlayoutsK && *forcedPlayoutsK > 0.0f) {
            search.forcedPlayoutsK = *forcedPlayoutsK;
            search.forcedPlayoutsEdges = forcedPlayoutsEdges.value_or(
                SearchParams::FORCED_PLAYOUTS_PASS_DROP);
        }
        if (drawContempt) search.drawContempt = *drawContempt;
        if (mateProbe) search.enableMateProbe = *mateProbe;
        if (frozenRace) search.frozenRace = *frozenRace;
        if (conditionalMateProbe) search.conditionalMateProbe = *conditionalMateProbe;
        if (certifySelectedMove) search.certifySelectedMove = *certifySelectedMove;
        if (internalMateProbe) search.internalMateProbeMode = *internalMateProbe;
        if (gumbelRootSearch) search.enableGumbelRootSearch = *gumbelRootSearch;
        if (rootGumbelPoolSize) search.rootGumbelPoolSize = *rootGumbelPoolSize;
        if (rootGumbelInitialCandidates) search.rootGumbelInitialCandidates = *rootGumbelInitialCandidates;
        if (rootGumbelReplenishment) search.rootGumbelReplenishment = *rootGumbelReplenishment;
        if (rootGumbelValueScale) search.rootGumbelValueScale = *rootGumbelValueScale;
        if (rootGumbelMaxRoundVisits) search.rootGumbelMaxRoundVisits = *rootGumbelMaxRoundVisits;
        if (smartPruningPermille) search.smartPruningPermille = *smartPruningPermille;
    }

    /** The set fields as "name=value ..." (empty when none is set). */
    std::string describe() const {
        std::ostringstream out;
        auto put = [&out](const char* name, const auto& field) {
            if (field) {
                if (out.tellp() > 0) out << ' ';
                using T = std::decay_t<decltype(*field)>;
                if constexpr (std::is_same_v<T, bool>) {
                    out << name << '=' << (*field ? "true" : "false");
                } else if constexpr (std::is_same_v<T, uint8_t>) {
                    out << name << '=' << (*field == SearchParams::FORCED_PLAYOUTS_ALL ? "all" : "pass-drop");
                } else if constexpr (std::is_same_v<T, SearchParams::InternalMateProbeMode>) {
                    out << name << '=' << static_cast<int>(*field);
                } else {
                    out << name << '=' << *field;
                }
            }
        };
        put("cpuct-init", cpuctInit);
        put("fpu-reduction", fpuReduction);
        put("policy-temperature", policyTemperature);
        put("cpuct-base", cpuctBase);
        put("dynamic-fpu", dynamicFpu);
        put("variance-scaled-cpuct", varianceScaledCpuct);
        put("variance-cpuct-scale", varianceCpuctScale);
        put("enhanced-checks", enhancedChecks);
        put("enhanced-checks-first-visit", enhancedChecksFirstVisit);
        put("root-epsilon-greedy", rootEpsilonGreedy);
        put("wait-head", waitHead);
        put("forced-playouts-k", forcedPlayoutsK);
        put("forced-playouts-edges", forcedPlayoutsEdges);
        put("draw-contempt", drawContempt);
        put("mate-probe", mateProbe);
        put("frozen-race", frozenRace);
        put("conditional-mate-probe", conditionalMateProbe);
        put("certify-selected-move", certifySelectedMove);
        put("internal-mate-probe", internalMateProbe);
        put("gumbel-root-search", gumbelRootSearch);
        put("root-gumbel-pool-size", rootGumbelPoolSize);
        put("root-gumbel-initial-candidates", rootGumbelInitialCandidates);
        put("root-gumbel-replenishment", rootGumbelReplenishment);
        put("root-gumbel-value-scale", rootGumbelValueScale);
        put("root-gumbel-max-round-visits", rootGumbelMaxRoundVisits);
        put("smart-pruning-permille", smartPruningPermille);
        return out.str();
    }

    bool empty() const { return describe().empty(); }

    /** Throws when forced-playouts-edges is given without a k > 0. */
    void validate() const {
        if (forcedPlayoutsEdges && !(forcedPlayoutsK && *forcedPlayoutsK > 0.0f)) {
            throw std::invalid_argument("forced-playouts-edges needs forced-playouts-k > 0");
        }
    }
};

namespace search_knobs_detail {

inline bool parse_bool(const std::string& value) {
    if (value == "true" || value == "1" || value == "on") return true;
    if (value == "false" || value == "0" || value == "off") return false;
    throw std::invalid_argument("Expected true/false, got: " + value);
}

inline float parse_float(const std::string& name, const std::string& value, float lo, float hi) {
    size_t used = 0;
    const float parsed = std::stof(value, &used);
    if (used != value.size() || !std::isfinite(parsed) || parsed < lo || parsed > hi) {
        std::ostringstream message;
        message << name << " must be a number in [" << lo << ", " << hi << "], got: " << value;
        throw std::invalid_argument(message.str());
    }
    return parsed;
}

inline int parse_int(const std::string& name, const std::string& value, int lo, int hi) {
    size_t used = 0;
    const int parsed = std::stoi(value, &used);
    if (used != value.size() || parsed < lo || parsed > hi) {
        throw std::invalid_argument(name + " must be an integer in [" + std::to_string(lo) + ", "
                                    + std::to_string(hi) + "], got: " + value);
    }
    return parsed;
}

}  // namespace search_knobs_detail

/**
 * @brief Parses one knob, @p name without its dashes or side prefix (e.g.
 * "enhanced-checks"), into @p knobs. False if @p name is not a knob of
 * @p scope; throws on a bad value. Ranges are the UCI options' ranges.
 */
inline bool parse_search_knob(const std::string& name, const std::string& value,
                              SearchKnobs& knobs, SearchKnobScope scope) {
    using namespace search_knobs_detail;
    const bool tournament = scope == SearchKnobScope::TOURNAMENT;
    // Both scopes.
    if (name == "cpuct-base") knobs.cpuctBase = parse_float(name, value, 1.0f, 1.0e9f);
    else if (name == "dynamic-fpu") knobs.dynamicFpu = parse_bool(value);
    else if (name == "variance-scaled-cpuct") knobs.varianceScaledCpuct = parse_bool(value);
    else if (name == "variance-cpuct-scale") knobs.varianceCpuctScale = parse_float(name, value, 0.0f, 10.0f);
    else if (name == "enhanced-checks") knobs.enhancedChecks = parse_float(name, value, 0.0f, 1.0f);
    else if (name == "enhanced-checks-first-visit") knobs.enhancedChecksFirstVisit = parse_bool(value);
    else if (name == "root-epsilon-greedy") knobs.rootEpsilonGreedy = parse_float(name, value, 0.0f, 1.0f);
    // Self-play only (the tournament has these as its own fields).
    else if (!tournament && name == "cpuct-init") knobs.cpuctInit = parse_float(name, value, 0.001f, 10.0f);
    else if (!tournament && name == "fpu-reduction") knobs.fpuReduction = parse_float(name, value, 0.0f, 10.0f);
    else if (!tournament && name == "policy-temperature")
        knobs.policyTemperature = parse_float(name, value, 0.1f, 10.0f);
    // Tournament only.
    else if (tournament && name == "wait-head") knobs.waitHead = parse_bool(value);
    else if (tournament && name == "forced-playouts-k")
        knobs.forcedPlayoutsK = parse_float(name, value, 0.0f, 100.0f);
    else if (tournament && name == "forced-playouts-edges") {
        if (value != "pass-drop" && value != "all") {
            throw std::invalid_argument("forced-playouts-edges must be pass-drop or all");
        }
        knobs.forcedPlayoutsEdges = value == "all" ? SearchParams::FORCED_PLAYOUTS_ALL
                                                   : SearchParams::FORCED_PLAYOUTS_PASS_DROP;
    }
    else if (tournament && name == "draw-contempt") knobs.drawContempt = parse_float(name, value, 0.0f, 1.0f);
    else if (tournament && name == "mate-probe") knobs.mateProbe = parse_bool(value);
    else if (tournament && name == "frozen-race") knobs.frozenRace = parse_bool(value);
    else if (tournament && name == "conditional-mate-probe") knobs.conditionalMateProbe = parse_bool(value);
    else if (tournament && name == "certify-selected-move") knobs.certifySelectedMove = parse_bool(value);
    else if (tournament && name == "internal-mate-probe") {
        using Mode = SearchParams::InternalMateProbeMode;
        if (value == "off") knobs.internalMateProbe = Mode::OFF;
        else if (value == "telemetry") knobs.internalMateProbe = Mode::TELEMETRY;
        else if (value == "bias") knobs.internalMateProbe = Mode::BIAS;
        else if (value == "certify") knobs.internalMateProbe = Mode::CERTIFY;
        else if (value == "certifyonly") knobs.internalMateProbe = Mode::CERTIFY_ONLY;
        else throw std::invalid_argument("internal-mate-probe must be off, telemetry, bias, certify or certifyonly");
    }
    else if (tournament && name == "gumbel-root-search") knobs.gumbelRootSearch = parse_bool(value);
    else if (tournament && name == "root-gumbel-pool-size")
        knobs.rootGumbelPoolSize = parse_int(name, value, 1, 65536);
    else if (tournament && name == "root-gumbel-initial-candidates")
        knobs.rootGumbelInitialCandidates = parse_int(name, value, 1, 4096);
    else if (tournament && name == "root-gumbel-replenishment")
        knobs.rootGumbelReplenishment = parse_int(name, value, 1, 4096);
    else if (tournament && name == "root-gumbel-value-scale")
        knobs.rootGumbelValueScale = parse_float(name, value, 0.0f, 10.0f);
    else if (tournament && name == "root-gumbel-max-round-visits")
        knobs.rootGumbelMaxRoundVisits = parse_int(name, value, 1, 100000);
    else if (tournament && name == "smart-pruning-permille")
        knobs.smartPruningPermille = parse_int(name, value, 0, 5000);
    else return false;
    return true;
}

/**
 * @brief Tournament form: `--contender-<knob>` or `--baseline-<knob>` into the
 * side's knobs. False if @p option is neither.
 */
inline bool parse_side_search_knob(const std::string& option, const std::string& value,
                                   SearchKnobs& contender, SearchKnobs& baseline) {
    static const std::string contenderPrefix = "--contender-";
    static const std::string baselinePrefix = "--baseline-";
    if (option.rfind(contenderPrefix, 0) == 0) {
        return parse_search_knob(option.substr(contenderPrefix.size()), value, contender,
                                 SearchKnobScope::TOURNAMENT);
    }
    if (option.rfind(baselinePrefix, 0) == 0) {
        return parse_search_knob(option.substr(baselinePrefix.size()), value, baseline,
                                 SearchKnobScope::TOURNAMENT);
    }
    return false;
}

/** Selfplay/reanalyse form: `--<knob>` (SearchKnobScope::SELFPLAY). */
inline bool parse_selfplay_search_knob(const std::string& option, const std::string& value,
                                       SearchKnobs& knobs) {
    return option.rfind("--", 0) == 0
        && parse_search_knob(option.substr(2), value, knobs, SearchKnobScope::SELFPLAY);
}
