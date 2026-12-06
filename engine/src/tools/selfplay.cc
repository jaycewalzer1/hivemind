#include "tools/selfplay.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <atomic>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

#include "search/agent.h"
#include "environment/board.h"
#include "environment/constants.h"
#include "nn/engine.h"
#include "common/globals.h"
#include "environment/planes.h"
#include "common/utils.h"
#include "tools/distill_data.h"
#include "tools/root_record.h"
#include "tools/selfplay_policy.h"
#include "tools/seat_clock_game.h"
// Spec v7 6.3 (WP4): the think_gain head's budget scale. Without the header
// --think-policy true is refused (run_selfplay).
#if __has_include("tools/think_policy.h")
#include "tools/think_policy.h"
#define HIVEMIND_HAS_THINK_POLICY 1
#else
#define HIVEMIND_HAS_THINK_POLICY 0
#endif

namespace {

// HVM6: the clock planes close each board's block, stored as (v + 1) / 2
// since a chunk keeps planes as unsigned bytes.
constexpr std::array<char, 4> CHUNK_MAGIC = {'H', 'V', 'M', '6'};
constexpr uint32_t CHUNK_VERSION = 6;
constexpr uint16_t PASS_POLICY_INDEX = static_cast<uint16_t>(NB_POLICY_VALUES());

struct SparsePolicyEntry {
    uint16_t index;
    float probability;
};

struct SparseJointPolicyEntry {
    uint16_t indexA;
    uint16_t indexB;
    float probability;
};

struct TrainingSample {
    uint64_t gameId = 0;
    uint32_t nodes = 0;
    uint16_t macroPly = 0;
    uint16_t movesLeft = 0;
    uint8_t team = 0;
    uint8_t hasTimeAdvantage = 0;
    int8_t outcome = 0;
    uint8_t wdl = 1;
    float rootQ = 0.0f;
    // League games (spec v7): the searched decisions of both teams from
    // this record's to the game's end, the moves-left count of a game whose
    // opponent records are not written. 0: the records left (decisions_left).
    size_t decisionsLeft = 0;
    std::array<uint8_t, NB_INPUT_VALUES()> planes{};
    std::vector<SparsePolicyEntry> policyA;
    std::vector<SparsePolicyEntry> policyB;
    std::vector<SparseJointPolicyEntry> jointPolicy;
};

/// The moves-left count of record @p index: the game's records from it to the end, or in a
/// league game every searched decision from it (both teams), so the target keeps its scale.
size_t decisions_left(const std::vector<TrainingSample>& samples, size_t index) {
    return samples[index].decisionsLeft > 0 ? samples[index].decisionsLeft : samples.size() - index;
}

struct PgnMove {
    std::string token;
    std::string san;
    float remainingSeconds = 0.0f;
};

template <typename T>
void write_scalar(std::ostream& stream, const T& value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!stream) {
        throw std::runtime_error("Failed to write self-play chunk");
    }
}

class ChunkWriter {
public:
    ChunkWriter(std::filesystem::path directory, size_t samplesPerChunk, uint64_t runId)
        : directory_(std::move(directory)),
          samplesPerChunk_(std::max<size_t>(1, samplesPerChunk)),
          runId_(runId) {
        std::filesystem::create_directories(directory_);
    }

    void append(std::vector<TrainingSample> samples) {
        for (TrainingSample& sample : samples) {
            pending_.push_back(std::move(sample));
            if (pending_.size() >= samplesPerChunk_) {
                flush(samplesPerChunk_);
            }
        }
    }

    void finish() {
        if (!pending_.empty()) {
            flush(pending_.size());
        }
    }

private:
    void write_policy(std::ostream& stream, const std::vector<SparsePolicyEntry>& policy) {
        if (policy.size() > std::numeric_limits<uint16_t>::max()) {
            throw std::runtime_error("Sparse policy is too large for HVM6");
        }
        write_scalar(stream, static_cast<uint16_t>(policy.size()));
        for (const SparsePolicyEntry& entry : policy) {
            write_scalar(stream, entry.index);
            write_scalar(stream, entry.probability);
        }
    }

    void write_joint_policy(
        std::ostream& stream,
        const std::vector<SparseJointPolicyEntry>& policy) {
        if (policy.size() > std::numeric_limits<uint16_t>::max()) {
            throw std::runtime_error("Sparse joint policy is too large for HVM6");
        }
        write_scalar(stream, static_cast<uint16_t>(policy.size()));
        for (const SparseJointPolicyEntry& entry : policy) {
            write_scalar(stream, entry.indexA);
            write_scalar(stream, entry.indexB);
            write_scalar(stream, entry.probability);
        }
    }

    void flush(size_t count) {
        std::ostringstream filename;
        filename << "chunk_" << runId_ << '_' << std::setw(6) << std::setfill('0')
                 << chunkIndex_++ << ".hvm";
        const std::filesystem::path finalPath = directory_ / filename.str();
        const std::filesystem::path temporaryPath = finalPath.string() + ".tmp";

        std::ofstream stream(temporaryPath, std::ios::binary | std::ios::trunc);
        if (!stream) {
            throw std::runtime_error("Unable to create " + temporaryPath.string());
        }
        stream.write(CHUNK_MAGIC.data(), CHUNK_MAGIC.size());
        write_scalar(stream, CHUNK_VERSION);
        write_scalar(stream, static_cast<uint16_t>(NB_INPUT_CHANNELS));
        write_scalar(stream, static_cast<uint16_t>(NB_POLICY_VALUES()));
        write_scalar(stream, static_cast<uint64_t>(count));

        for (size_t index = 0; index < count; ++index) {
            const TrainingSample& sample = pending_[index];
            write_scalar(stream, sample.gameId);
            write_scalar(stream, sample.nodes);
            write_scalar(stream, sample.macroPly);
            write_scalar(stream, sample.movesLeft);
            write_scalar(stream, sample.team);
            write_scalar(stream, sample.hasTimeAdvantage);
            write_scalar(stream, sample.outcome);
            write_scalar(stream, sample.wdl);
            write_scalar(stream, sample.rootQ);
            stream.write(
                reinterpret_cast<const char*>(sample.planes.data()),
                static_cast<std::streamsize>(sample.planes.size()));
            write_policy(stream, sample.policyA);
            write_policy(stream, sample.policyB);
            write_joint_policy(stream, sample.jointPolicy);
        }
        stream.close();
        if (!stream) {
            throw std::runtime_error("Failed to finalize " + temporaryPath.string());
        }

        std::error_code error;
        std::filesystem::rename(temporaryPath, finalPath, error);
        if (error) {
            std::filesystem::remove(temporaryPath);
            throw std::runtime_error("Unable to publish " + finalPath.string() + ": " + error.message());
        }
        pending_.erase(pending_.begin(), pending_.begin() + static_cast<std::ptrdiff_t>(count));
    }

    std::filesystem::path directory_;
    size_t samplesPerChunk_;
    uint64_t runId_;
    size_t chunkIndex_ = 0;
    std::vector<TrainingSample> pending_;
};


void apply_temperature(std::vector<float>& probabilities, double temperature) {
    if (probabilities.empty() || temperature <= 0.0) {
        throw std::invalid_argument("Policy temperature must be positive");
    }
    const double exponent = 1.0 / temperature;
    double total = 0.0;
    for (float& probability : probabilities) {
        probability = static_cast<float>(std::pow(std::max(0.0f, probability), exponent));
        total += probability;
    }
    if (!std::isfinite(total) || total <= 0.0) {
        const float uniform = 1.0f / static_cast<float>(probabilities.size());
        std::fill(probabilities.begin(), probabilities.end(), uniform);
        return;
    }
    for (float& probability : probabilities) {
        probability = static_cast<float>(probability / total);
    }
}

size_t sample_initialization_length(const SelfPlayConfig& config,
                                    std::mt19937_64& randomEngine) {
    if (config.rawPolicyMeanMacroPlies <= 0.0 || config.rawPolicyMaxMacroPlies == 0) {
        return 0;
    }
    std::exponential_distribution<double> distribution(
        1.0 / config.rawPolicyMeanMacroPlies);
    size_t length = static_cast<size_t>(std::llround(distribution(randomEngine)));
    if (length > config.rawPolicyMaxMacroPlies) {
        std::uniform_int_distribution<size_t> clipped(0, config.rawPolicyMaxMacroPlies);
        length = clipped(randomEngine);
    }
    return length;
}

double sample_raw_policy_temperature(const SelfPlayConfig& config,
                                     std::mt19937_64& randomEngine) {
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    if (unit(randomEngine) >= config.rawPolicyHighTemperatureProbability) {
        return 1.0;
    }
    const double choice = unit(randomEngine);
    if (choice < 0.75) {
        return 2.0;
    }
    if (choice < 0.95) {
        return 5.0;
    }
    return 10.0;
}

size_t randomized_node_budget(const SelfPlayConfig& config,
                              std::mt19937_64& randomEngine) {
    std::uniform_real_distribution<double> jitter(
        -config.nodeRandomFactor, config.nodeRandomFactor);
    return std::max<size_t>(1, static_cast<size_t>(std::llround(
        static_cast<double>(config.nodes) * (1.0 + jitter(randomEngine)))));
}

double mcts_temperature(const SelfPlayConfig& config, size_t macroPly) {
    if (config.mctsTemperaturePlies > 0 && macroPly >= config.mctsTemperaturePlies) {
        return 0.0;
    }
    return config.mctsTemperature
        * std::pow(config.mctsTemperatureDecay, static_cast<double>(macroPly / 2));
}

class RawPolicyEvaluator {
public:
    explicit RawPolicyEvaluator(size_t batchSize)
        : batchSize_(batchSize),
          observations_(batchSize * NB_INPUT_VALUES()),
          wideExtras_(batchSize * NB_WIDE_EXTRA_VALUES),
          values_(batchSize),
          policyA_(batchSize * NB_POLICY_VALUES()),
          policyB_(batchSize * NB_POLICY_VALUES()),
          wdl_(batchSize * 3),
          movesLeft_(batchSize) {}

    void evaluate(Engine& engine,
                  Board& board,
                  Stockfish::Color team,
                  const TimeState& time) {
        std::array<float, NB_INPUT_VALUES()> planes{};
        board_to_planes(board, planes.data(), team, time);
        for (size_t batch = 0; batch < batchSize_; ++batch) {
            std::copy(planes.begin(), planes.end(),
                      observations_.begin() + static_cast<std::ptrdiff_t>(batch * planes.size()));
        }
        if (engine.wideInputs()) {
            std::array<float, NB_WIDE_EXTRA_VALUES> extras{};
            wide_extra_planes(board, team, time, extras.data());
            for (size_t batch = 0; batch < batchSize_; ++batch) {
                std::copy(extras.begin(), extras.end(),
                          wideExtras_.begin() + static_cast<std::ptrdiff_t>(batch * extras.size()));
            }
        }
        if (!engine.runInference(
                observations_.data(), values_.data(), policyA_.data(), policyB_.data(),
                wdl_.data(), movesLeft_.data(), 0, wideExtras_.data())) {
            throw std::runtime_error("Raw-policy inference failed");
        }
    }

    float* policy(int boardNumber) {
        return boardNumber == BOARD_A ? policyA_.data() : policyB_.data();
    }

private:
    size_t batchSize_;
    std::vector<float> observations_;
    std::vector<float> wideExtras_;
    std::vector<float> values_;
    std::vector<float> policyA_;
    std::vector<float> policyB_;
    std::vector<float> wdl_;
    std::vector<float> movesLeft_;
};

void prepare_raw_policy(
    Board& board,
    int boardNumber,
    bool boardOnTurn,
    float* policyOutput,
    double temperature,
    std::vector<Stockfish::Move>& actions,
    std::vector<float>& probabilities) {
    if (boardOnTurn) {
        actions = board.legal_moves(boardNumber);
        std::erase_if(actions, [&board, boardNumber](Stockfish::Move move) {
            return !is_policy_move_representable(board, boardNumber, move);
        });
    }
    if (actions.empty()) {
        actions.push_back(Stockfish::MOVE_NONE);
        probabilities.push_back(1.0f);
        return;
    }
    actions.push_back(Stockfish::MOVE_NONE);
    probabilities = get_normalized_probability(
        policyOutput, actions, boardNumber, board);
    apply_temperature(probabilities, temperature);
}

JointActionCandidate sample_raw_policy_action(
    Engine& engine,
    RawPolicyEvaluator& evaluator,
    Board& board,
    Stockfish::Color team,
    const TimeState& time,
    double temperature,
    std::mt19937_64& randomEngine) {
    evaluator.evaluate(engine, board, team, time);
    const bool hasTimeAdvantage = time.can_sit(team);
    const bool boardAOnTurn = board.side_to_move(BOARD_A) == team;
    const bool boardBOnTurn = board.side_to_move(BOARD_B) == ~team;
    std::vector<Stockfish::Move> actionsA;
    std::vector<Stockfish::Move> actionsB;
    std::vector<float> probabilitiesA;
    std::vector<float> probabilitiesB;
    prepare_raw_policy(
        board, BOARD_A, boardAOnTurn, evaluator.policy(BOARD_A), temperature,
        actionsA, probabilitiesA);
    prepare_raw_policy(
        board, BOARD_B, boardBOnTurn, evaluator.policy(BOARD_B), temperature,
        actionsB, probabilitiesB);

    auto capture_flags = [&board](const std::vector<Stockfish::Move>& actions, int boardNumber) {
        std::vector<uint8_t> captures;
        captures.reserve(actions.size());
        for (Stockfish::Move move : actions) {
            captures.push_back(move != Stockfish::MOVE_NONE
                && board.is_capture(boardNumber, move) ? 1 : 0);
        }
        return captures;
    };
    const std::vector<uint8_t> capturesA = capture_flags(actionsA, BOARD_A);
    const std::vector<uint8_t> capturesB = capture_flags(actionsB, BOARD_B);

    JointActionRules rules;
    rules.boardAOnTurn = boardAOnTurn;
    rules.boardBOnTurn = boardBOnTurn;
    rules.teamHasTimeAdvantage = hasTimeAdvantage;
    rules.boardACanMove = boardAOnTurn && actionsA.size() > 1;
    rules.boardBCanMove = boardBOnTurn && actionsB.size() > 1;

    auto make_candidate = [&](size_t iA, size_t iB) {
        return JointActionCandidate(
            actionsA[iA], probabilitiesA[iA], iA,
            actionsB[iB], probabilitiesB[iB], iB,
            rules, capturesA[iA] != 0, capturesB[iB] != 0);
    };

    std::discrete_distribution<size_t> sampleA(probabilitiesA.begin(), probabilitiesA.end());
    std::discrete_distribution<size_t> sampleB(probabilitiesB.begin(), probabilitiesB.end());
    JointActionCandidate candidate = make_candidate(sampleA(randomEngine), sampleB(randomEngine));
    if (candidate.jointPrior >= 0.0f) {
        return candidate;
    }

    // The independent sample produced an illegal joint action, so resample from
    // the legal pairs only.
    std::vector<std::pair<size_t, size_t>> legalPairs;
    std::vector<double> weights;
    for (size_t iA = 0; iA < actionsA.size(); ++iA) {
        for (size_t iB = 0; iB < actionsB.size(); ++iB) {
            if (make_candidate(iA, iB).jointPrior < 0.0f) {
                continue;
            }
            legalPairs.emplace_back(iA, iB);
            weights.push_back(
                static_cast<double>(probabilitiesA[iA]) * static_cast<double>(probabilitiesB[iB]));
        }
    }
    if (legalPairs.empty()) {
        // No legal pair at all: the caller ends raw initialization and searches.
        return candidate;
    }
    if (std::accumulate(weights.begin(), weights.end(), 0.0) <= 0.0) {
        // Every legal pair has zero policy mass (it3 seg04 seed 3004): sample
        // the legal pairs uniformly instead of failing the game.
        std::fill(weights.begin(), weights.end(), 1.0);
    }
    std::discrete_distribution<size_t> legalSample(weights.begin(), weights.end());
    const auto [indexA, indexB] = legalPairs[legalSample(randomEngine)];
    return make_candidate(indexA, indexB);
}

bool action_leads_to_terminal(
    Board& board,
    const JointActionCandidate& action,
    Stockfish::Color team,
    const TimeState& time) {
    TimeState next = time;
    next.advance(team, board.on_turn_on_both_boards(team));
    Board future(board);
    future.make_moves(action.moveA, action.moveB);
    const Stockfish::Color nextTeam = ~team;
    return future.is_checkmate(nextTeam, next.can_sit(nextTeam))
        || future.is_checkmate(team, next.can_sit(team))
        || future.is_draw();
}

// Spec v8: moved to tools/root_record (shared with the UCI RecordSearches option).
using root_record::policy_index;

std::vector<SparsePolicyEntry> marginal_policy(
    Board& board,
    int boardNumber,
    const std::vector<RootEdgeStats>& edges) {
    std::map<uint16_t, uint64_t> visitsByMove;
    uint64_t totalVisits = 0;
    for (const RootEdgeStats& edge : edges) {
        if (edge.visits <= 0) {
            continue;
        }
        const Stockfish::Move move = boardNumber == BOARD_A
            ? edge.action.moveA
            : edge.action.moveB;
        const int index = policy_index(board, boardNumber, move);
        visitsByMove[static_cast<uint16_t>(index)] += static_cast<uint64_t>(edge.visits);
        totalVisits += static_cast<uint64_t>(edge.visits);
    }
    if (totalVisits == 0) {
        throw std::runtime_error("Search returned no visited root edges");
    }

    std::vector<SparsePolicyEntry> policy;
    policy.reserve(visitsByMove.size());
    for (const auto& [index, visits] : visitsByMove) {
        policy.push_back({index, static_cast<float>(visits) / static_cast<float>(totalVisits)});
    }
    return policy;
}

using root_record::distill_search_policy;

uint16_t joint_policy_index(Board& board, int boardNumber,
                            Stockfish::Move move) {
    if (move == Stockfish::MOVE_NONE) {
        return PASS_POLICY_INDEX;
    }
    return static_cast<uint16_t>(policy_index(board, boardNumber, move));
}

std::vector<SparseJointPolicyEntry> joint_policy(
    Board& board, const std::vector<RootEdgeStats>& edges) {
    std::map<std::pair<uint16_t, uint16_t>, uint64_t> visitsByAction;
    uint64_t totalVisits = 0;
    for (const RootEdgeStats& edge : edges) {
        if (edge.visits <= 0) {
            continue;
        }
        const auto key = std::make_pair(
            joint_policy_index(board, BOARD_A, edge.action.moveA),
            joint_policy_index(board, BOARD_B, edge.action.moveB));
        visitsByAction[key] += static_cast<uint64_t>(edge.visits);
        totalVisits += static_cast<uint64_t>(edge.visits);
    }
    if (totalVisits == 0) {
        throw std::runtime_error("Search returned no visited root edges");
    }

    std::vector<SparseJointPolicyEntry> policy;
    policy.reserve(visitsByAction.size());
    for (const auto& [indices, visits] : visitsByAction) {
        policy.push_back({
            indices.first,
            indices.second,
            static_cast<float>(visits) / static_cast<float>(totalVisits),
        });
    }
    return policy;
}

JointActionCandidate select_action(
    const std::vector<RootEdgeStats>& edges,
    double temperature,
    std::mt19937_64& randomEngine) {
    if (edges.empty()) {
        throw std::runtime_error("Cannot select from an empty root");
    }
    if (temperature <= 1e-6) {
        return std::max_element(
            edges.begin(), edges.end(),
            [](const RootEdgeStats& left, const RootEdgeStats& right) {
                return left.visits < right.visits;
            })->action;
    }

    std::vector<double> weights;
    weights.reserve(edges.size());
    const int maxVisits = std::max_element(
        edges.begin(), edges.end(),
        [](const RootEdgeStats& left, const RootEdgeStats& right) {
            return left.visits < right.visits;
        })->visits;
    for (const RootEdgeStats& edge : edges) {
        weights.push_back(edge.visits > 0 && maxVisits > 0
            ? std::exp((std::log(static_cast<double>(edge.visits))
                        - std::log(static_cast<double>(maxVisits))) / temperature)
            : 0.0);
    }
    if (std::accumulate(weights.begin(), weights.end(), 0.0) <= 0.0) {
        return edges.front().action;
    }
    std::discrete_distribution<size_t> distribution(weights.begin(), weights.end());
    return edges[distribution(randomEngine)].action;
}

std::array<uint8_t, NB_INPUT_VALUES()> encode_planes(
    Board& board,
    Stockfish::Color team,
    const TimeState& time) {
    std::array<float, NB_INPUT_VALUES()> raw{};
    std::array<uint8_t, NB_INPUT_VALUES()> encoded{};
    board_to_planes(board, raw.data(), team, time);
    constexpr size_t square = 64;
    constexpr size_t block = NB_INPUT_CHANNELS_PER_BOARD * square;
    constexpr size_t clockStart = NB_LEGACY_INPUT_CHANNELS_PER_BOARD * square;
    for (size_t index = 0; index < raw.size(); ++index) {
        // The clock planes are signed; the chunk keeps them as (v + 1) / 2.
        const bool clockPlane = index % block >= clockStart;
        const float value = clockPlane ? (raw[index] + 1.0f) / 2.0f : raw[index];
        encoded[index] = static_cast<uint8_t>(std::lround(
            std::clamp(value, 0.0f, 1.0f) * 255.0f));
    }
    return encoded;
}

std::string current_date() {
    const std::time_t now = std::time(nullptr);
    std::tm localTime{};
#if defined(_WIN32)
    localtime_s(&localTime, &now);
#else
    localtime_r(&now, &localTime);
#endif
    std::ostringstream date;
    date << std::put_time(&localTime, "%Y.%m.%d");
    return date.str();
}

// Wave 2 seat-clock games (--base-mix): the clocks a game started and ended
// on, and per searched record the clocks the search saw.
struct SeatClockRow {
    size_t sample = 0;
    int team = 0;
    int64_t timeMs = 0;
    uint32_t nodes = 0;
    std::array<int32_t, 4> clocks{};
    std::array<int32_t, 4> elapsed{};
    std::array<int32_t, 4> paces{};
    // Wave 2b: ms since the last landing on A and B; pieces landed in the
    // last 5 s and (written at game end) in the next 5 s, both in the
    // arrivals head's order from the record team's view (pocket_landing_counts).
    std::array<int32_t, 2> boardElapsed{};
    std::array<int, 20> recent{};
    std::array<int, 20> arrivals{};
    // Spec v7 (pace / league / think policy runs only): the record team's
    // pace k (0 without pace mode) and the search's think scale.
    double k = 0.0;
    double thinkScale = 1.0;
};

struct SeatClockSummary {
    SeatClockGame::Start start;
    std::array<int32_t, 4> finalClocks{};
    int32_t finalWhiteLeadMs = 0;
    int64_t gameMs = 0;
    int flagSeat = -1;
    std::vector<SeatClockRow> rows;
    // Spec v6 (--hybrid-mode): what the hybrid did in this game.
    HybridGameStats hybrid;
    // Spec v7: the teams' paces (white, black; 0 without pace mode), the
    // learner team of a league game (-1: none), and the think scales of the
    // searches whose records were written (with --think-policy; searches of
    // a network without the head count as missing, at scale 1).
    std::array<double, 2> teamK{0.0, 0.0};
    int learnerTeam = -1;
    double thinkScaleSum = 0.0;
    uint64_t thinkSearches = 0;
    uint64_t thinkMissing = 0;

    double mean_think_scale() const {
        return thinkSearches > 0 ? thinkScaleSum / static_cast<double>(thinkSearches) : 1.0;
    }
};

const char* team_name(int team) {
    return team == 0 ? "white" : "black";
}

const char* seat_name(int seat) {
    static const char* const names[4] = {"Aw", "Ab", "Bw", "Bb"};
    return names[seat];
}

template <typename Values>
std::string four(const Values& values) {
    std::ostringstream text;
    for (size_t seat = 0; seat < 4; ++seat) {
        text << (seat ? " " : "") << values[seat];
    }
    return text.str();
}

void write_seat_tags(std::ostream& stream, const SeatClockSummary& seats, bool spec7) {
    stream << "[BaseMs \"" << seats.start.baseMs << "\"]\n"
           << "[StartClocksMs \"" << four(seats.start.clocksMs) << "\"]\n"
           << "[SeatMoveTimesMs \"" << four(seats.start.moveTimesMs) << "\"]\n"
           << "[FinalClocksMs \"" << four(seats.finalClocks) << "\"]\n"
           << "[GameMs \"" << seats.gameMs << "\"]\n";
    if (spec7) {
        // Spec v7: the teams' paces, the league's learner team, the mean think scale.
        stream << "[KWhiteTeam \"" << std::llround(seats.teamK[0]) << "\"]\n"
               << "[KBlackTeam \"" << std::llround(seats.teamK[1]) << "\"]\n"
               << "[LearnerTeam \"" << (seats.learnerTeam < 0 ? "none" : team_name(seats.learnerTeam))
               << "\"]\n"
               << "[MeanThinkScale \"" << std::fixed << std::setprecision(3)
               << seats.mean_think_scale() << "\"]\n" << std::defaultfloat;
    }
}

/**
 * One line per searched record of a seat-clock game, in record order (HVM6
 * and HDST have no room for them): game, record index in the game, team,
 * game time, nodes, then the four seat clocks, the elapsed thinking of the
 * seats on turn (0 for the others) and the observed paces, Aw Ab Bw Bb;
 * then (wave 2b) ms since the last landing on A and B, and 20 recent and 20
 * arrivals counts, pockets ours A, theirs A, ours B, theirs B from the
 * record team's view, each P N B R Q (SeatClockRow).
 */
void write_seat_rows(const std::filesystem::path& path, size_t gameNumber,
                     const SeatClockSummary& seats, bool spec7) {
    const bool fresh = !std::filesystem::exists(path);
    std::ofstream stream(path, std::ios::app);
    if (!stream) {
        throw std::runtime_error("Unable to append " + path.string());
    }
    if (fresh) {
        stream << "game\trecord\tteam\ttime_ms\tnodes"
                  "\tclock_aw\tclock_ab\tclock_bw\tclock_bb"
                  "\telapsed_aw\telapsed_ab\telapsed_bw\telapsed_bb"
                  "\tpace_aw\tpace_ab\tpace_bw\tpace_bb"
                  "\tboard_elapsed_a\tboard_elapsed_b";
        for (const char* kind : {"recent", "arrivals"}) {
            for (const char* pocket : {"ours_a", "theirs_a", "ours_b", "theirs_b"}) {
                for (const char* piece : {"p", "n", "b", "r", "q"}) {
                    stream << '\t' << kind << '_' << pocket << '_' << piece;
                }
            }
        }
        if (spec7) {
            stream << "\tk_team\tthink_scale";
        }
        stream << '\n';
    }
    for (const SeatClockRow& row : seats.rows) {
        stream << gameNumber + 1 << '\t' << row.sample << '\t' << row.team << '\t'
               << row.timeMs << '\t' << row.nodes;
        for (const auto* values : {&row.clocks, &row.elapsed, &row.paces}) {
            for (int32_t value : *values) {
                stream << '\t' << value;
            }
        }
        stream << '\t' << row.boardElapsed[0] << '\t' << row.boardElapsed[1];
        for (const auto* counts : {&row.recent, &row.arrivals}) {
            for (int count : *counts) {
                stream << '\t' << count;
            }
        }
        if (spec7) {
            stream << '\t' << std::llround(row.k) << '\t' << std::fixed << std::setprecision(4) << row.thinkScale
                   << std::defaultfloat;
        }
        stream << '\n';
    }
}

void append_pgn(
    const std::filesystem::path& path,
    size_t round,
    const std::vector<PgnMove>& moves,
    int winner,
    int startingTeam,
    size_t rawPolicyMacroPlies,
    size_t rawPolicyEvents,
    float initialClockSeconds,
    const std::string& termination,
    const TimeState& initialTime,
    const TimeState& finalTime,
    const SeatClockSummary* seats = nullptr,
    bool spec7 = false) {
    std::ofstream stream(path, std::ios::app);
    if (!stream) {
        throw std::runtime_error("Unable to append " + path.string());
    }
    const std::string result = winner == 0 ? "1-0" : winner == 1 ? "0-1" : "1/2-1/2";
    const std::string winnerName = winner == 0 ? "Hivemind-A" : winner == 1 ? "Hivemind-B" : "Draw";
    stream << "[Event \"Hivemind Self-Play\"]\n"
           << "[Site \"Hivemind Engine\"]\n"
           << "[Date \"" << current_date() << "\"]\n"
           << "[Round \"" << round << "\"]\n"
           << "[Variant \"bughouse\"]\n"
           << "[TimeControl \"" << static_cast<int>(initialClockSeconds) << "\"]\n"
           << "[WhiteTeam \"Hivemind-A\"]\n"
           << "[BlackTeam \"Hivemind-B\"]\n"
           << "[WhiteA \"Hivemind-A1\"]\n"
           << "[BlackA \"Hivemind-B2\"]\n"
           << "[WhiteB \"Hivemind-B1\"]\n"
           << "[BlackB \"Hivemind-A2\"]\n";
    if (initialTime.is_clocked()) {
        // Leads are Hivemind-A's (the white team's) over its diagonal opponents.
        stream << "[TimeModel \"clock\"]\n"
               << "[TimeLeadMs \"" << initialTime.lead_ms(Stockfish::WHITE) << "\"]\n"
               << "[FinalTimeLeadMs \"" << finalTime.lead_ms(Stockfish::WHITE) << "\"]\n"
               << "[WhiteTeamMoveTimeMs \"" << initialTime.move_time_ms(Stockfish::WHITE) << "\"]\n"
               << "[BlackTeamMoveTimeMs \"" << initialTime.move_time_ms(Stockfish::BLACK) << "\"]\n";
    } else {
        stream << "[TimeAdvantage \"" << (startingTeam == 0 ? "Hivemind-B" : "Hivemind-A") << "\"]\n";
    }
    if (seats) {
        write_seat_tags(stream, *seats, spec7);
    }
    stream << "[RawPolicyMacroPlies \"" << rawPolicyMacroPlies << "\"]\n"
           << "[RawPolicyEvents \"" << rawPolicyEvents << "\"]\n"
           << "[PlyCount \"" << moves.size() << "\"]\n"
           << "[Result \"" << result << "\"]\n"
           << "[Termination \"" << termination << "\"]\n\n";

    stream << std::fixed << std::setprecision(1);
    for (const PgnMove& move : moves) {
        stream << move.token << ". " << move.san << " {" << move.remainingSeconds << "} ";
    }
    stream << "{C:" << termination << ' ' << result << "}\n"
           << '{' << winnerName << (winner < 0 ? " game" : " won") << " by " << termination << "} *\n\n";
}

// Playout cap counts (cap_counts.json): records written, deep searches,
// records written without a policy, and root visits of deep and other searches.
struct CapCounts {
    uint64_t records = 0;
    uint64_t deep = 0;
    uint64_t masked = 0;
    uint64_t deepVisits = 0;
    uint64_t fastVisits = 0;

    void add(const CapCounts& other) {
        records += other.records;
        deep += other.deep;
        masked += other.masked;
        deepVisits += other.deepVisits;
        fastVisits += other.fastVisits;
    }
};

void write_cap_counts(const std::filesystem::path& path, const CapCounts& counts) {
    const std::filesystem::path temporaryPath = path.string() + ".tmp";
    {
        std::ofstream stream(temporaryPath, std::ios::trunc);
        stream << "{\"records\": " << counts.records << ", \"deep\": " << counts.deep
               << ", \"masked\": " << counts.masked << ", \"deep_visits\": " << counts.deepVisits
               << ", \"fast_visits\": " << counts.fastVisits << "}\n";
        if (!stream) {
            throw std::runtime_error("Failed to write " + temporaryPath.string());
        }
    }
    std::filesystem::rename(temporaryPath, path);
}

static_assert(std::is_trivially_copyable_v<TimeState>,
              "--record-state-output dumps TimeState bytes; it must stay trivially copyable");

// --record-state-output: the root of one searched record, enough for
// `hivemind reanalyse` to rebuild it exactly (with the game's moves).
struct StateLine {
    size_t prefix = 0;  // moves of the game played before this search
    uint16_t ply = 0;   // the record's ply (decision index)
    int team = 0;
    bool hasTimeAdvantage = false;
    TimeState clock;
    bool clockSet = false;  // the search had a clock (searchOptions.clock)
    std::optional<TimeState> hybridClock;
    uint64_t noiseSeed = 0;
    size_t baseNodes = 0;    // the jittered base budget
    size_t targetNodes = 0;  // what the search was given
    // --think-policy only: the budget at think scale 1 (pace, clock and cap
    // as for targetNodes). The think labels compare a search at it with one
    // at 4x it, so they do not depend on the scale the head itself chose.
    std::optional<size_t> thinkRefNodes;
    size_t minNewNodes = 1;
    float epsilon = 0.0f;
    bool deep = false;
    bool masked = false;
    uint32_t visits = 0;
};

// What the cap and the state dump keep per game.
struct CapGameData {
    CapCounts counts;
    std::vector<std::pair<int, int>> moves;  // (board, Stockfish::Move) in push order
    std::vector<StateLine> states;
};

std::string hex_bytes(const void* data, size_t size);

// TimeState's padding bytes: those whose change leaves the state equal under
// its member-wise operator== (the low bit of each byte of a default state is
// flipped in turn). The state dump zeroes them, so the file is a function of the game
// alone and a resumed run writes the same bytes.
const std::array<bool, sizeof(TimeState)>& time_state_padding() {
    static const std::array<bool, sizeof(TimeState)> padding = [] {
        const TimeState reference;
        std::array<bool, sizeof(TimeState)> mask{};
        for (size_t index = 0; index < sizeof(TimeState); ++index) {
            TimeState probe = reference;
            unsigned char* bytes = reinterpret_cast<unsigned char*>(&probe);
            // Only the low bit: a bool member stays a valid bool (0 <-> 1),
            // so its change is seen; inverting the byte would make it an
            // invalid bool, which an optimised operator== may misread.
            bytes[index] = static_cast<unsigned char>(bytes[index] ^ 1u);
            mask[index] = probe == reference;
        }
        return mask;
    }();
    return padding;
}

std::string time_state_hex(const TimeState& state) {
    unsigned char bytes[sizeof(TimeState)];
    std::memcpy(bytes, &state, sizeof(TimeState));
    const auto& padding = time_state_padding();
    for (size_t index = 0; index < sizeof(TimeState); ++index) {
        bytes[index] = padding[index] ? 0 : bytes[index];
    }
    return hex_bytes(bytes, sizeof(TimeState));
}

std::string hex_bytes(const void* data, size_t size) {
    static const char* const digits = "0123456789abcdef";
    std::string text;
    text.reserve(size * 2);
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (size_t index = 0; index < size; ++index) {
        text.push_back(digits[bytes[index] >> 4]);
        text.push_back(digits[bytes[index] & 15]);
    }
    return text;
}

/**
 * --record-state-output: one "game" line (the moves pushed on both boards in
 * order, as (board, Stockfish::Move) pairs) and then one "record" line per
 * searched record, in record order, holding the search's root: the move
 * prefix played before it, the team, the clock it searched on and the
 * hybrid's durative clock (TimeState bytes in hex; same build only), the
 * root noise seed and epsilon, the budgets, the cap's choice, and the
 * targets the record got at game end (outcome, WDL loss/draw/win, moves-left
 * half bits, exactly as writeGame gives the HDST record).
 */
void write_state_lines(const std::filesystem::path& path, size_t gameNumber,
                       const CapGameData& data, const std::vector<TrainingSample>& samples,
                       int winner, const std::string& termination) {
    if (data.states.size() != samples.size()) {
        throw std::runtime_error("State dump lost alignment with the game's records");
    }
    std::ofstream stream(path, std::ios::app);
    if (!stream) {
        throw std::runtime_error("Unable to append " + path.string());
    }
    stream << "{\"type\": \"game\", \"game\": " << gameNumber << ", \"winner\": " << winner
           << ", \"termination\": \"" << termination << "\", \"moves\": [";
    for (size_t index = 0; index < data.moves.size(); ++index) {
        stream << (index ? ", " : "") << '[' << data.moves[index].first << ", "
               << data.moves[index].second << ']';
    }
    stream << "]}\n";
    const bool finished = termination != "macro-ply limit";
    const bool resigned = termination == "resignation";
    for (size_t index = 0; index < data.states.size(); ++index) {
        const StateLine& state = data.states[index];
        const int outcome = samples[index].outcome;
        std::array<int, 3> wdl{0, 0, 0};
        uint16_t movesLeft = 0;
        if (finished) {
            wdl[static_cast<size_t>(outcome + 1)] = 1;
            const size_t remaining = std::min<size_t>(decisions_left(samples, index), 100);
            movesLeft = resigned ? distill::MOVES_LEFT_UNKNOWN
                                 : distill::half_bits(__float2half_rn(
                                       static_cast<float>(remaining) / 100.0f));
        }
        stream << "{\"type\": \"record\", \"game\": " << gameNumber << ", \"record\": " << index
               << ", \"prefix\": " << state.prefix << ", \"ply\": " << state.ply
               << ", \"team\": " << state.team
               << ", \"time_advantage\": " << (state.hasTimeAdvantage ? 1 : 0)
               << ", \"clock_set\": " << (state.clockSet ? 1 : 0)
               << ", \"clock\": \"" << time_state_hex(state.clock) << '"'
               << ", \"hybrid_clock\": ";
        if (state.hybridClock) {
            stream << '"' << time_state_hex(*state.hybridClock) << '"';
        } else {
            stream << "null";
        }
        uint32_t epsilonBits = 0;
        std::memcpy(&epsilonBits, &state.epsilon, sizeof(epsilonBits));
        stream << ", \"noise_seed\": " << state.noiseSeed << ", \"base_nodes\": " << state.baseNodes
               << ", \"target_nodes\": " << state.targetNodes;
        if (state.thinkRefNodes) {
            stream << ", \"think_ref_nodes\": " << *state.thinkRefNodes;
        }
        stream
               << ", \"min_new_nodes\": " << state.minNewNodes
               << ", \"epsilon_bits\": " << epsilonBits
               << ", \"deep\": " << (state.deep ? 1 : 0) << ", \"masked\": " << (state.masked ? 1 : 0)
               << ", \"visits\": " << state.visits << ", \"outcome\": " << outcome
               << ", \"wdl\": [" << wdl[0] << ", " << wdl[1] << ", " << wdl[2] << ']'
               << ", \"moves_left\": " << movesLeft << "}\n";
    }
    if (!stream) {
        throw std::runtime_error("Failed to append " + path.string());
    }
}

// How far a checkpointed run got; see run_selfplay.
struct SelfPlayProgress {
    uint64_t seed = 0;
    size_t games = 0;         // the run's game count
    size_t done = 0;          // games saved, in game order
    size_t flushedGames = 0;  // of those, the games in finished chunks
    size_t chunks = 0;        // distillation chunks written
    uintmax_t pgnBytes = 0;   // PGN size after the saved games
    // Written only when the playout cap / state dump is on, so a stock
    // checkpoint is unchanged.
    std::optional<CapCounts> cap;
    std::optional<uintmax_t> stateBytes;
};

void write_progress(const std::filesystem::path& path, const SelfPlayProgress& progress) {
    const std::filesystem::path temporaryPath = path.string() + ".tmp";
    {
        std::ofstream stream(temporaryPath, std::ios::trunc);
        stream << "seed " << progress.seed << '\n'
               << "games " << progress.games << '\n'
               << "done " << progress.done << '\n'
               << "flushed_games " << progress.flushedGames << '\n'
               << "chunks " << progress.chunks << '\n'
               << "pgn_bytes " << progress.pgnBytes << '\n';
        if (progress.cap) {
            stream << "cap_records " << progress.cap->records << '\n'
                   << "cap_deep " << progress.cap->deep << '\n'
                   << "cap_masked " << progress.cap->masked << '\n'
                   << "cap_deep_visits " << progress.cap->deepVisits << '\n'
                   << "cap_fast_visits " << progress.cap->fastVisits << '\n';
        }
        if (progress.stateBytes) {
            stream << "state_bytes " << *progress.stateBytes << '\n';
        }
        if (!stream) {
            throw std::runtime_error("Failed to write " + temporaryPath.string());
        }
    }
    std::filesystem::rename(temporaryPath, path);
}

SelfPlayProgress read_progress(const std::filesystem::path& path) {
    std::ifstream stream(path);
    SelfPlayProgress progress;
    std::string key;
    std::map<std::string, uintmax_t> values;
    uintmax_t value = 0;
    while (stream >> key >> value) {
        values[key] = value;
    }
    for (const char* required : {"seed", "games", "done", "flushed_games", "chunks", "pgn_bytes"}) {
        if (!values.contains(required)) {
            throw std::runtime_error("Self-play checkpoint " + path.string() + " lacks " + required);
        }
    }
    progress.seed = values["seed"];
    progress.games = values["games"];
    progress.done = values["done"];
    progress.flushedGames = values["flushed_games"];
    progress.chunks = values["chunks"];
    progress.pgnBytes = values["pgn_bytes"];
    if (values.contains("cap_records")) {
        CapCounts cap;
        cap.records = values["cap_records"];
        cap.deep = values["cap_deep"];
        cap.masked = values["cap_masked"];
        cap.deepVisits = values["cap_deep_visits"];
        cap.fastVisits = values["cap_fast_visits"];
        progress.cap = cap;
    }
    if (values.contains("state_bytes")) {
        progress.stateBytes = values["state_bytes"];
    }
    return progress;
}

// distill::ChunkWriter's name for chunk `index`.
std::string distill_chunk_name(const std::string& prefix, size_t index) {
    std::ostringstream name;
    name << prefix << '_' << std::setw(5) << std::setfill('0') << index << ".dst";
    return name.str();
}

std::string checkpoint_file_name(size_t firstGame) {
    std::ostringstream name;
    name << "games_" << std::setw(8) << std::setfill('0') << firstGame << ".dst";
    return name.str();
}

// Checkpoint files by the first game each holds, in game order.
std::map<size_t, std::filesystem::path> checkpoint_files(const std::filesystem::path& directory) {
    std::map<size_t, std::filesystem::path> files;
    if (!std::filesystem::is_directory(directory)) {
        return files;
    }
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        const std::string name = entry.path().filename().string();
        if (name.size() == 18 && name.starts_with("games_") && name.ends_with(".dst")) {
            files.emplace(std::stoull(name.substr(6, 8)), entry.path());
        }
    }
    return files;
}

void append_pgn_move(
    Board& board,
    int boardNumber,
    Stockfish::Move move,
    std::array<int, 2>& moveNumbers,
    size_t eventIndex,
    float initialClockSeconds,
    std::vector<PgnMove>& pgnMoves,
    float remainingSeconds = -1.0f) {
    if (move == Stockfish::MOVE_NONE) {
        return;
    }
    const bool whiteToMove = board.side_to_move(boardNumber) == Stockfish::WHITE;
    const char boardLetter = boardNumber == BOARD_A
        ? (whiteToMove ? 'A' : 'a')
        : (whiteToMove ? 'B' : 'b');
    PgnMove pgnMove;
    pgnMove.token = std::to_string(moveNumbers[boardNumber]) + boardLetter;
    pgnMove.san = board.san_move(boardNumber, move);
    // Seat-clock games give the mover's real clock; otherwise a placeholder.
    pgnMove.remainingSeconds = remainingSeconds >= 0.0f
        ? remainingSeconds
        : std::max(0.0f, initialClockSeconds - 0.1f * static_cast<float>(eventIndex + 1));
    pgnMoves.push_back(std::move(pgnMove));
    if (!whiteToMove) {
        moveNumbers[boardNumber]++;
    }
}

/// What one seat-clock game produced (see play_seat_clock_game).
struct SeatClockGameResult {
    CapGameData cap;
    std::vector<TrainingSample> samples;
    std::vector<distill::Record> distillRecords;
    std::vector<PgnMove> pgnMoves;
    int winner = -1;
    std::string termination = "macro-ply limit";
    size_t rawPolicyMacroPlies = 0;
    size_t rawPolicyEvents = 0;
    int wouldResignTeam = -1;
    SeatClockSummary seats;
    // Fix 1 (--team-tree-reuse): searches, those that adopted a retained
    // node, the visits they recovered, and adoptions per deciding seat.
    uint64_t teamTreeSearches = 0;
    uint64_t teamTreeHits = 0;
    uint64_t teamTreeVisits = 0;
    std::array<uint64_t, 4> teamTreeSeatHits{};
    // Why the other searches adopted nothing (TeamTreeReuseReport::reason).
    std::map<std::string, uint64_t> teamTreeRefusals;
    // Fix 3 (--plan-carry): searches, those that mixed a carried move into
    // their root, decisions that recorded a plan for a seat still to
    // decide, and why carried plans were dropped (PlanCarryReport::reason).
    uint64_t planCarrySearches = 0;
    uint64_t planCarryApplied = 0;
    uint64_t planCarryRecorded = 0;
    std::map<std::string, uint64_t> planCarryDrops;
    // Spec v7: every search of the game (both teams), and the league's
    // opponent searches (not written).
    uint64_t searches = 0;
    uint64_t opponentSearches = 0;
};

/**
 * @brief Spec v7 think policy: the budget scale of @p team's decision, the
 * largest think_scale over the boards whose seats decide now. False (scale
 * 1) when the network has no think_gain head.
 */
bool think_policy_scale(Engine& engine, Board& board, Stockfish::Color team, const TimeState& clock,
                        const std::array<bool, 4>& deciding, double& scale) {
    scale = 1.0;
#if HIVEMIND_HAS_THINK_POLICY
    std::array<float, 2> gain{};
    if (!evaluate_think_gain(engine, board, team, clock, gain)) {
        return false;
    }
    const ThinkPolicy policy;
    double best = 0.0;
    bool any = false;
    for (int seat = 0; seat < 4; ++seat) {
        if (deciding[seat]) {
            best = std::max(best, think_scale(policy, gain[seat / 2]));
            any = true;
        }
    }
    scale = any ? best : 1.0;
    return true;
#else
    (void)engine;
    (void)board;
    (void)team;
    (void)clock;
    (void)deciding;
    return false;
#endif
}

/**
 * @brief A wave 2 self-play game on four real seat clocks (--base-mix).
 *
 * SeatClockGame drives it: each decision is one search by the deciding
 * seat's team (one record), rooted at that moment with the seat clocks,
 * observed paces, the other team's elapsed thinking and the wave 2 tree
 * options; only the deciding seats' boards of the chosen action are played,
 * when they land. A flag (FlagLoss), a double flag, a sit-off, a mate or a
 * draw on landing ends the game; config.maxMacroPlies caps the decisions.
 * The exact-hash tree reuse (--tree-reuse) is not used: a durative tree's
 * keys hold the seat clocks, which never repeat. With --team-tree-reuse
 * (wave 2c, fix 1) each team's agent instead keeps its whole tree between
 * its decisions, whichever of its seats decides, and adopts the node the
 * game reached, re-timed to the real clocks; the search then tops the root
 * up to its budget.
 */
SeatClockGameResult play_seat_clock_game(
    const SelfPlayConfig& config,
    const std::vector<Engine*>& threadEngines,
    const std::vector<Engine*>& opponentEngines,
    Agent (&agents)[2],
    RawPolicyEvaluator& rawPolicyEvaluator,
    std::vector<__half>& distillPlanes,
    bool writeDistill,
    uint64_t runId,
    size_t gameIndex,
    std::mt19937_64& randomEngine) {
    SeatClockGameResult result;
    Engine& rawPolicyEngine = *threadEngines.front();
    Board board;
    config.wave2.apply_board_rules(board);
    SeatClockGame game(config.wave2,
                       SeatClockGame::sample_start(config.wave2, config.clock, randomEngine));
    result.seats.start = game.start();
    game.set_wide_inputs(rawPolicyEngine.wideInputs());
    std::array<Stockfish::Move, 4> committed{};
    std::array<int, 2> moveNumbers = {1, 1};
    const size_t initializationLength = sample_initialization_length(config, randomEngine);
    bool rawInitializationActive = initializationLength > 0;
    const bool canResign = config.resignThreshold < 0.0f
        && (config.resignDisableFraction <= 0.0
            || std::uniform_real_distribution<double>(0.0, 1.0)(randomEngine) >= config.resignDisableFraction);
    const bool checksResign = !canResign && config.resignThreshold < 0.0f;
    // Spec v7, drawn after everything above and only when on, so a run
    // without these options draws exactly what it always did. League: the
    // learner team; pace mode: each team's k (white, then black).
    const bool league = !opponentEngines.empty();
    const bool pace = config.pace.active();
    int learner = -1;
    if (league) {
        learner = config.learnerTeam >= 0
            ? config.learnerTeam : (std::bernoulli_distribution(0.5)(randomEngine) ? 1 : 0);
        result.seats.learnerTeam = learner;
    }
    std::array<double, 2> teamK{0.0, 0.0};
    if (pace) {
        for (double& k : teamK) {
            k = sample_log_uniform(config.pace.kMin, config.pace.kMax, randomEngine);
        }
        if (league && config.opponentK > 0) {
            teamK[1 - learner] = config.opponentK;
        }
        game.apply_pace(teamK);
        result.seats.start = game.start();
        result.seats.teamK = teamK;
    }
    // The league's learner keeps agents[0], its opponent agents[1] (each
    // agent always searches on the same network); else one agent per team.
    auto agent_index = [league, learner](Stockfish::Color team) -> size_t {
        const int index = team == Stockfish::WHITE ? 0 : 1;
        return league ? (index == learner ? 0 : 1) : static_cast<size_t>(index);
    };
    std::array<size_t, 2> consecutiveResignPlies = {0, 0};
    size_t decisions = 0;
    for (Agent& teamAgent : agents) {
        teamAgent.reset_search_state();
        // Fix 3's plans live outside the tree: the last game's go too.
        teamAgent.clear_plans();
    }

    auto sides_now = [&board]() {
        return std::array<Stockfish::Color, 2>{
            board.side_to_move(BOARD_A), board.side_to_move(BOARD_B)};
    };
    for (;;) {
        const std::array<Stockfish::Color, 2> sides = sides_now();
        const SeatClockGame::Event event = game.next(sides);
        if (event.type == SeatClockGame::EventType::FLAG) {
            result.winner = event.loser == 0 ? 1 : 0;
            result.termination = "flag";
            for (int seat = 0; seat < 4; ++seat) {
                result.seats.flagSeat = event.seats[seat] ? seat : result.seats.flagSeat;
            }
            break;
        }
        if (event.type == SeatClockGame::EventType::DOUBLE_FLAG) {
            result.winner = -1;
            result.termination = "double_flag";
            break;
        }
        if (event.type == SeatClockGame::EventType::SITOFF) {
            result.winner = event.loser < 0 ? -1 : 1 - event.loser;
            result.termination = "sitoff_adjudicated";
            break;
        }
        const Stockfish::Color team = event.team;
        if (event.type == SeatClockGame::EventType::LAND) {
            for (int seat = 0; seat < 4; ++seat) {
                if (!event.seats[seat]) {
                    continue;
                }
                const int boardNumber = seat / 2;
                const Stockfish::Move move = committed[seat];
                if (!board.is_legal_move(boardNumber, move)) {
                    throw std::runtime_error("A committed seat-clock move is no longer legal");
                }
                append_pgn_move(board, boardNumber, move, moveNumbers, result.pgnMoves.size(),
                                config.initialClockSeconds, result.pgnMoves,
                                static_cast<float>(game.clock_ms(seat)) / 1000.0f);
                const bool capture = board.is_capture(boardNumber, move);
                const Stockfish::PieceType hand = board.hand_piece_type(boardNumber, move);
                board.push_move(boardNumber, move);
                if (!config.recordStateOutput.empty()) {
                    result.cap.moves.emplace_back(boardNumber, static_cast<int>(move));
                }
                game.landed(seat, capture, hand);
            }
            if (rawInitializationActive) {
                result.rawPolicyEvents = result.pgnMoves.size();
            }
            // A mate ends the game when it lands, whichever board.
            if (board.is_checkmate(~team, true)) {
                result.winner = static_cast<int>(team);
                result.termination = "checkmate";
                break;
            }
            if (board.is_checkmate(team, true)) {
                result.winner = static_cast<int>(~team);
                result.termination = "checkmate";
                break;
            }
            if (board.is_draw()) {
                result.termination = "draw";
                break;
            }
            continue;
        }

        // A decision: the seats in event.seats start thinking now.
        if (decisions >= config.maxMacroPlies) {
            break;
        }
        const double k = teamK[team == Stockfish::WHITE ? 0 : 1];
        for (int seat = 0; seat < 4; ++seat) {
            if (event.seats[seat]) {
                if (pace) {
                    game.plan_pace_cost(seat, k, 1.0, randomEngine);
                } else {
                    game.plan_cost(seat, randomEngine);
                }
            }
        }
        TimeState clock = game.search_clock(team, sides, event.seats);
        bool hasTimeAdvantage = clock.can_sit(team);
        JointActionCandidate action;
        bool searched = false;
        bool hybridSit = false;
        int32_t hybridEventMs = 0;
        if (rawInitializationActive && decisions < initializationLength) {
            const JointActionCandidate rawAction = sample_raw_policy_action(
                rawPolicyEngine, rawPolicyEvaluator, board, team, clock,
                sample_raw_policy_temperature(config, randomEngine), randomEngine);
            if (rawAction.jointPrior >= 0.0f
                && !action_leads_to_terminal(board, rawAction, team, clock)) {
                action = rawAction;
                ++result.rawPolicyMacroPlies;
            } else {
                rawInitializationActive = false;
            }
        } else {
            rawInitializationActive = false;
        }
        if (!rawInitializationActive) {
            // Spec v7: the league's opponent searches on its own engines,
            // and only the learner's searches are written.
            const bool opponent = league && static_cast<int>(team) != learner;
            const bool stockOpponent = opponent && config.opponentStockV3;
            const std::vector<Engine*>& teamEngines = opponent ? opponentEngines : threadEngines;
            double thinkScale = 1.0;
            bool thinkMissing = false;
            if (config.thinkPolicy && !stockOpponent) {
                thinkMissing = !think_policy_scale(*teamEngines.front(), board, team, clock,
                                                   event.seats, thinkScale);
                if (pace && thinkScale != 1.0) {
                    // The scale moves the cost: re-cost with this decision's
                    // draws; the search's clock follows.
                    for (int seat = 0; seat < 4; ++seat) {
                        if (event.seats[seat]) {
                            game.rescale_pace_cost(seat, k, thinkScale);
                        }
                    }
                    clock = game.search_clock(team, sides, event.seats);
                    hasTimeAdvantage = clock.can_sit(team);
                }
            }
            const GameStatus status = adjudicate_game(board, team, clock);
            if (status != GameStatus::ONGOING) {
                result.winner = adjudicated_winner(status, team);
                result.termination = adjudicated_termination(status);
                break;
            }
            TrainingSample sample;
            sample.gameId = gameIndex;
            sample.macroPly = static_cast<uint16_t>(std::min<size_t>(
                decisions, std::numeric_limits<uint16_t>::max()));
            sample.team = team == Stockfish::WHITE ? 0 : 1;
            sample.hasTimeAdvantage = hasTimeAdvantage ? 1 : 0;
            if (config.writeTrainingChunks) {
                sample.planes = encode_planes(board, team, clock);
            }
            const size_t teamIndex = team == Stockfish::WHITE ? 0 : 1;
            Agent& agent = agents[agent_index(team)];
            const bool teamTreeReuse = config.wave2.teamTreeReuse && !stockOpponent;
            if (!teamTreeReuse) {
                agent.reset_search_state();
            }
            SearchOptions searchOptions;
            const size_t jitteredNodes = randomized_node_budget(config, randomEngine);
            size_t baseNodes = jitteredNodes;
            if (pace) {
                // Spec v7: the budget follows the pace and the clock left
                // (the deciding seats' larger clock, as the cost does).
                int32_t clockNow = 0;
                for (int seat = 0; seat < 4; ++seat) {
                    clockNow = event.seats[seat] ? std::max(clockNow, game.clock_ms(seat)) : clockNow;
                }
                baseNodes = pace_node_budget(config.pace, baseNodes, k, thinkScale, clockNow,
                                             game.start().baseMs);
            } else if (config.thinkPolicy) {
                baseNodes = std::max<size_t>(1, static_cast<size_t>(std::llround(
                    static_cast<double>(baseNodes) * thinkScale)));
            }
            // Playout cap: with it off, the base budget and configured noise.
            const CapDecision cap = cap_decision(config, runId, gameIndex, decisions, baseNodes);
            searchOptions.targetNodes = cap.targetNodes;
            size_t thinkRefNodes = cap.targetNodes;
            if (config.thinkPolicy && thinkScale != 1.0) {
                // The same budget at scale 1 (cap_decision draws from its own
                // stream, so a second call changes nothing).
                size_t refBase = jitteredNodes;
                if (pace) {
                    int32_t clockNow = 0;
                    for (int seat = 0; seat < 4; ++seat) {
                        clockNow = event.seats[seat] ? std::max(clockNow, game.clock_ms(seat)) : clockNow;
                    }
                    refBase = pace_node_budget(config.pace, refBase, k, 1.0, clockNow, game.start().baseMs);
                }
                thinkRefNodes = cap_decision(config, runId, gameIndex, decisions, refBase).targetNodes;
            }
            searchOptions.retainForReuse = false;
            if (teamTreeReuse) {
                // Fix 1: the adopted visits count toward the budget, as
                // --tree-reuse's do; at least a share is searched anew.
                searchOptions.teamTreeReuse = true;
                searchOptions.teamTreeReuseToleranceMs = config.wave2.teamTreeReuseToleranceMs;
                searchOptions.reusedVisitsCount = true;
                searchOptions.minNewNodes = std::max<size_t>(1, static_cast<size_t>(std::ceil(
                    config.treeReuseMinNewFraction
                    * static_cast<double>(searchOptions.targetNodes))));
            }
            if (config.wave2.planCarry && !stockOpponent) {
                // Fix 3: the partner's remembered half biases this root.
                searchOptions.planCarry = true;
                searchOptions.planCarryPermille = config.wave2.planCarryPermille;
            }
            searchOptions.search.enableMateProbe = config.fairyStockfishMateNodes > 0;
            searchOptions.mateProbeNodes = config.fairyStockfishMateNodes;
            searchOptions.completeMateProbe = config.fairyStockfishMateNodes > 0;
            searchOptions.search.enableGumbelRootSearch = false;
            if (!config.rootScans) {
                searchOptions.search.enableRootMateSearch = false;
                searchOptions.search.certifySelectedMove = false;
            }
            searchOptions.search.rootDirichletAlpha = config.dirichletAlpha;
            searchOptions.search.rootDirichletEpsilon = cap.dirichletEpsilon;
            searchOptions.search.rootNoiseSeed = selfplay_seed(
                runId, gameIndex * config.maxMacroPlies + decisions);
            if (!opponent) {
                // Rank 9: forced playouts (off unless --forced-playouts-k).
                config.forced.apply(searchOptions.search);
                // Ranks 4, 11, 12 (unset: nothing changes) and --record-prior.
                config.search.apply(searchOptions.search);
                searchOptions.search.keepNetworkPriors = config.recordPrior;
            }
            // Wait head (off unless --wait-head): both teams; an opponent
            // network without the output (it13) adds nothing.
            searchOptions.search.useWaitHead = config.waitHead && !stockOpponent;
            const TimeState searchClock = stockOpponent
                ? game.stock_v3_clock(team, event.seats) : clock;
            const bool searchTimeAdvantage = searchClock.can_sit(team);
            searchOptions.clock = searchClock;
            if (config.wave2.hybrid.mode != HybridMode::OFF && !stockOpponent) {
                // Spec v6: the trigger reads this decision's durative clock.
                searchOptions.hybrid.knobs = config.wave2.hybrid;
                searchOptions.hybrid.clock = game.hybrid_clock(team, sides, event.seats);
            }
            StateLine state;
            if (!config.recordStateOutput.empty()) {
                state.prefix = result.cap.moves.size();
                state.ply = sample.macroPly;
                state.team = sample.team;
                state.hasTimeAdvantage = hasTimeAdvantage;
                state.clock = clock;
                state.clockSet = true;
                state.hybridClock = searchOptions.hybrid.clock;
                state.noiseSeed = searchOptions.search.rootNoiseSeed;
                state.baseNodes = baseNodes;
                state.targetNodes = searchOptions.targetNodes;
                if (config.thinkPolicy) {
                    state.thinkRefNodes = thinkRefNodes;
                }
                state.minNewNodes = searchOptions.minNewNodes;
                state.epsilon = searchOptions.search.rootDirichletEpsilon;
                state.deep = cap.deep;
                state.masked = cap.masked;
            }
            JointActionCandidate choice;
            {
                struct StockBoardRuleGuard {
                    Board& target;
                    const Wave2GameOptions& wave2;
                    bool active;
                    StockBoardRuleGuard(Board& b, const Wave2GameOptions& w, bool on)
                        : target(b), wave2(w), active(on) {
                        if (active) {
                            target.set_blockable_check_not_mate(false);
                            target.set_fifty_move_draw(true);
                        }
                    }
                    ~StockBoardRuleGuard() {
                        if (active) {
                            wave2.apply_board_rules(target);
                        }
                    }
                } ruleGuard(board, config.wave2, stockOpponent);
                choice = agent.run_search(
                    board, teamEngines, team, searchTimeAdvantage, searchOptions);
            }
            if (stockOpponent && agent.search_status() != GameStatus::ONGOING) {
                // Under v3's mate/50-move rules the root looked terminal (e.g.
                // a drop-blockable check when SitGate barred sitting), while
                // adjudicate_game above said the real-rules game is ONGOING.
                // Re-search with the game's real board rules and sit right so
                // the opponent produces a legal real-rules action/wait.
                agent.reset_search_state();
                SearchOptions fallbackOptions = searchOptions;
                fallbackOptions.clock = searchClock.with_sit_gate(false);
                choice = agent.run_search(
                    board, teamEngines, team, true, fallbackOptions);
            }
            ++result.searches;
            result.opponentSearches += opponent ? 1 : 0;
            if (!opponent && config.thinkPolicy) {
                result.seats.thinkScaleSum += thinkScale;
                ++result.seats.thinkSearches;
                result.seats.thinkMissing += thinkMissing ? 1 : 0;
            }
            if (teamTreeReuse && agent.team_tree_reuse().attempted) {
                ++result.teamTreeSearches;
                if (agent.team_tree_reuse().adopted) {
                    ++result.teamTreeHits;
                    result.teamTreeVisits += static_cast<uint64_t>(
                        std::max(0, agent.team_tree_reuse().visits));
                    for (int seat = 0; seat < 4; ++seat) {
                        result.teamTreeSeatHits[seat] += event.seats[seat] ? 1 : 0;
                    }
                } else {
                    ++result.teamTreeRefusals[agent.team_tree_reuse().reason];
                }
            }
            if (config.wave2.planCarry && agent.plan_carry().attempted) {
                const PlanCarryReport& carry = agent.plan_carry();
                ++result.planCarrySearches;
                result.planCarryApplied += carry.any_applied() ? 1 : 0;
                for (int boardNumber : {BOARD_A, BOARD_B}) {
                    if (carry.move[boardNumber] != Stockfish::MOVE_NONE
                        && !carry.applied[boardNumber]) {
                        ++result.planCarryDrops[carry.reason[boardNumber]];
                    }
                }
            }
            if (agent.search_status() != GameStatus::ONGOING) {
                result.winner = adjudicated_winner(agent.search_status(), team);
                result.termination = adjudicated_termination(agent.search_status());
                break;
            }
            // Tests: every search that decided (and so wrote a record, unless
            // it was the league opponent's).
            if (config.searchObserver) {
                SearchObservation seen;
                seen.team = static_cast<int>(teamIndex);
                seen.opponent = opponent;
                seen.opponentStockV3 = stockOpponent;
                seen.jitteredNodes = jitteredNodes;
                seen.targetNodes = searchOptions.targetNodes;
                seen.k = k;
                seen.thinkScale = thinkScale;
                seen.baseMs = game.start().baseMs;
                seen.deciding = event.seats;
                seen.clocksMs = game.clocks_ms();
                for (int seat = 0; seat < 4; ++seat) {
                    seen.plannedMs[seat] = game.planned_ms(seat);
                    seen.moveTimesMs[seat] = game.move_time_ms(seat);
                }
                config.searchObserver(seen);
            }
            std::vector<RootEdgeStats> edges = agent.root_edge_stats();
            if (edges.empty()) {
                throw std::runtime_error("Ongoing search returned no root edges");
            }
            const uint64_t actualVisits = std::accumulate(
                edges.begin(), edges.end(), uint64_t{0},
                [](uint64_t total, const RootEdgeStats& edge) {
                    return total + static_cast<uint64_t>(std::max(0, edge.visits));
                });
            sample.nodes = static_cast<uint32_t>(std::min<uint64_t>(
                actualVisits, std::numeric_limits<uint32_t>::max()));
            // Spec v6: the root's hybrid sit (the action passing on both
            // boards of a triggered search) is the game's action at most,
            // never a policy target; it is sampled only if it qualified.
            // Review fix: the sit is dropped before the solved-root filter
            // (hybrid_policy_edges), so a root proven only through the sit
            // cannot leave the sit as the whole target.
            const HybridReport& hybrid = agent.hybrid_report();
            std::vector<RootEdgeStats> sampleEdges = selfplay_policy_edges(
                edges, agent.root_type(), choice, agent.certified_choice());
            if (hybrid.trigger.mask != 0) {
                edges = hybrid_policy_edges(
                    edges, agent.root_type(), choice, agent.certified_choice());
                if (!hybrid.qualifies) {
                    sampleEdges = edges;
                }
            } else {
                edges = sampleEdges;
            }
            if (!opponent && config.forced.active() && config.forced.pruning_on()) {
                // Rank 9: the forced visits leave the target and the move draw.
                edges = prune_policy_target(edges, config.forced.k, searchOptions.search.cpuctInit,
                                            searchOptions.search.cpuctBase, actualVisits);
                sampleEdges = prune_policy_target(sampleEdges, config.forced.k,
                                                  searchOptions.search.cpuctInit,
                                                  searchOptions.search.cpuctBase, actualVisits);
            }
            const float rootQ = agent.root_q();
            sample.rootQ = rootQ;
            if (config.writeTrainingChunks) {
                sample.policyA = marginal_policy(board, BOARD_A, edges);
                sample.policyB = marginal_policy(board, BOARD_B, edges);
                sample.jointPolicy = joint_policy(board, edges);
            }
            if (writeDistill) {
                distill::Record record = root_record::search_record(
                    board, team, clock, edges, rootQ, sample.macroPly);
                if (cap.masked) {
                    // Fast record: value, WDL and moves-left targets only.
                    record.policy[0].clear();
                    record.policy[1].clear();
                }
                if (config.recordPrior && !opponent) {
                    root_record::attach_prior(record, board, agent.root_network_priors());
                }
                if (!opponent) {
                    result.distillRecords.push_back(std::move(record));
                }
            }
            if (config.cap_active() && !opponent) {
                ++result.cap.counts.records;
                result.cap.counts.deep += cap.deep ? 1 : 0;
                result.cap.counts.masked += cap.masked ? 1 : 0;
                (cap.deep ? result.cap.counts.deepVisits : result.cap.counts.fastVisits) += actualVisits;
            }
            if (!config.recordStateOutput.empty() && !opponent) {
                state.visits = sample.nodes;
                result.cap.states.push_back(state);
            }
            if (league) {
                // Turned into the decisions left at the game's end.
                sample.decisionsLeft = static_cast<size_t>(result.searches - 1);
            }
            SeatClockRow row;
            row.sample = result.samples.size();
            row.team = sample.team;
            row.timeMs = game.now_ms();
            row.nodes = sample.nodes;
            row.clocks = game.clocks_ms();
            row.paces = game.paces_ms();
            for (int board_ = 0; board_ < 2; ++board_) {
                const int seat = TimeState::seat_of(board_, sides[board_]);
                row.elapsed[seat] = game.elapsed_ms(seat);
                row.boardElapsed[board_] = game.board_elapsed_ms(board_);
            }
            row.recent = pocket_landing_counts(game.landings(), team,
                                               game.now_ms() - RECENT_LANDING_WINDOW_MS,
                                               game.now_ms(), MAX_RECENT_LANDINGS);
            row.k = k;
            row.thinkScale = thinkScale;
            if (!opponent) {
                result.seats.rows.push_back(row);
                result.samples.push_back(std::move(sample));
            }

            // Playout cap: only full-budget searches judge resigning.
            if (cap.feedsResign && checksResign && result.wouldResignTeam < 0) {
                consecutiveResignPlies[teamIndex] = rootQ <= config.resignThreshold
                    ? consecutiveResignPlies[teamIndex] + 1 : 0;
                if (consecutiveResignPlies[teamIndex] >= config.resignConsecutivePlies) {
                    result.wouldResignTeam = static_cast<int>(teamIndex);
                }
            }
            if (canResign && cap.feedsResign) {
                if (rootQ <= config.resignThreshold) {
                    if (++consecutiveResignPlies[teamIndex] >= config.resignConsecutivePlies) {
                        result.winner = 1 - static_cast<int>(teamIndex);
                        result.termination = "resignation";
                        break;
                    }
                } else {
                    consecutiveResignPlies[teamIndex] = 0;
                }
            }
            action = select_action(sampleEdges, mcts_temperature(config, decisions), randomEngine);
            searched = true;
            if (hybrid.active) {
                hybridSit = hybrid.trigger.mask != 0 && action.moveA == Stockfish::MOVE_NONE
                    && action.moveB == Stockfish::MOVE_NONE;
                result.seats.hybrid.record(hybrid, team, hybridSit);
                if (hybridSit) {
                    hybridEventMs = hybrid.trigger.eventMs;
                }
            }
            if (config.wave2.planCarry) {
                // Fix 3: only the deciding seats' halves are played. The
                // half for the team's other on-turn seat is remembered for
                // that seat's own decision, unless its move is already in
                // flight (it lands and changes the board: the plan is moot).
                // The deciding seats' slots are cleared: their halves land.
                std::array<bool, 2> undecided{false, false};
                for (int boardNumber : {BOARD_A, BOARD_B}) {
                    const int seat = TimeState::seat_of(boardNumber, sides[boardNumber]);
                    undecided[boardNumber] = TimeState::team_of_seat(seat) == team
                        && !event.seats[seat] && !game.in_flight(seat);
                }
                agent.record_plans(board, team, action, undecided);
                const std::array<CarriedPlan, 2>& plans = agent.carried_plans();
                result.planCarryRecorded += plans[BOARD_A].move != Stockfish::MOVE_NONE
                        || plans[BOARD_B].move != Stockfish::MOVE_NONE
                    ? 1 : 0;
            }
        }
        (void)searched;
        ++decisions;
        // Only the seats deciding now act; the team's other seat (if on
        // turn) is still on a decision of its own.
        for (int seat = 0; seat < 4; ++seat) {
            if (!event.seats[seat]) {
                continue;
            }
            const Stockfish::Move move = seat / 2 == BOARD_A ? action.moveA : action.moveB;
            if (move == Stockfish::MOVE_NONE) {
                // Spec v6: a hybrid sit also ends at the arena's wake.
                game.commit_pass(seat, sides,
                                 hybridSit ? game.hybrid_pass_cap_ms(seat, hybridEventMs) : -1);
            } else {
                committed[seat] = move;
                game.commit_move(seat);
            }
        }
    }
    // Wave 2b arrivals labels: what landed in each pocket in the 5 s after
    // each record's search started (the game's end cuts the window short).
    for (SeatClockRow& row : result.seats.rows) {
        row.arrivals = pocket_landing_counts(
            game.landings(), row.team == 0 ? Stockfish::WHITE : Stockfish::BLACK,
            row.timeMs, row.timeMs + RECENT_LANDING_WINDOW_MS);
    }
    if (league) {
        // Each record's moves-left count: every search from its own on.
        for (TrainingSample& sample : result.samples) {
            sample.decisionsLeft = static_cast<size_t>(result.searches) - sample.decisionsLeft;
        }
    }
    result.seats.finalClocks = game.clocks_ms();
    result.seats.finalWhiteLeadMs = game.white_lead_ms();
    result.seats.gameMs = game.now_ms();
    return result;
}

} // namespace

CapDecision cap_decision(const SelfPlayConfig& config, uint64_t runId, size_t gameIndex,
                         size_t decision, size_t baseNodes) {
    CapDecision cap;
    cap.targetNodes = baseNodes;
    cap.dirichletEpsilon = config.dirichletEpsilon;
    if (!config.cap_active()) {
        return cap;
    }
    // Its own stream, never the game's: both arms of a twin pair draw the
    // same openings, raw-policy plies and noise seeds.
    const uint64_t bits = selfplay_seed(
        0, selfplay_seed(runId ^ config.capSeedSalt, gameIndex * config.maxMacroPlies + decision));
    const double unit = static_cast<double>(bits >> 11) * 0x1.0p-53;
    const size_t fast = config.fast_nodes();
    const bool reduced = fast < config.nodes;
    cap.deep = unit < config.deepFraction;
    if (cap.deep) {
        cap.targetNodes = baseNodes * std::max<size_t>(1, config.deepMultiplier);
        cap.dirichletEpsilon = config.deepDirichlet ? config.dirichletEpsilon : 0.0f;
    } else {
        if (fast != config.nodes) {
            cap.targetNodes = std::max<size_t>(1, static_cast<size_t>(std::llround(
                static_cast<double>(baseNodes) * static_cast<double>(fast)
                / static_cast<double>(config.nodes))));
        }
        if (reduced && !config.fastDirichlet) {
            cap.dirichletEpsilon = 0.0f;
        }
        cap.masked = config.fast_policy_masked();
    }
    cap.feedsResign = cap.deep || !reduced;
    return cap;
}

std::vector<distill::PolicyEntry> selfplay_distill_policy(
    Board& board, int boardNumber, bool onTurn, const std::vector<RootEdgeStats>& edges) {
    return distill_search_policy(board, boardNumber, onTurn, edges);
}

int run_selfplay(const std::vector<Engine*>& engines, const SelfPlayConfig& config,
                 const std::vector<Engine*>& opponentEngines) {
    if (config.games == 0 || config.nodes == 0 || config.maxMacroPlies == 0) {
        throw std::invalid_argument("games, nodes, and max-macro-plies must be positive");
    }
    if (engines.empty()) {
        throw std::invalid_argument("Self-play requires at least one inference engine");
    }
    if (config.rawPolicyMeanMacroPlies < 0.0
        || config.rawPolicyHighTemperatureProbability < 0.0
        || config.rawPolicyHighTemperatureProbability > 1.0
        || config.mctsTemperature <= 0.0
        || config.mctsTemperatureDecay <= 0.0
        || config.mctsTemperatureDecay > 1.0
        || config.nodeRandomFactor < 0.0
        || config.nodeRandomFactor >= 1.0
        || !(config.treeReuseMinNewFraction >= 0.0 && config.treeReuseMinNewFraction <= 1.0)) {
        throw std::invalid_argument("Invalid self-play exploration configuration");
    }
    if (!(config.deepFraction >= 0.0 && config.deepFraction <= 1.0)
        || config.deepMultiplier == 0 || config.deepMultiplier > 64
        || config.fastNodes > config.nodes * 64
        || config.fastPolicyMask < -1 || config.fastPolicyMask > 1) {
        throw std::invalid_argument("Invalid playout cap configuration");
    }
    // Spec v7: pace mode, league games and the think policy.
    const bool league = !opponentEngines.empty();
    if (config.pace.active()) {
        if (config.pace.kMin < 1 || config.pace.kMax < config.pace.kMin || config.pace.kMax > 100000
            || !(config.pace.refK > 0.0) || config.pace.minNodes < 1
            || config.pace.maxNodes < config.pace.minNodes) {
            throw std::invalid_argument("Pace mode needs 1 <= --pace-k-min <= --pace-k-max, --pace-ref-k > 0"
                                        " and 1 <= --pace-min-nodes <= --pace-max-nodes");
        }
    } else if (config.pace.kMax != 0) {
        throw std::invalid_argument("--pace-k-max needs --pace-k-min");
    }
    if ((config.pace.active() || league) && !config.wave2.seat_clocks()) {
        throw std::invalid_argument("--pace-k-min and --opponent-model need seat clocks (--base-mix)");
    }
    if (!league && (config.learnerTeam != -1 || config.opponentK != 0 || config.opponentStockV3)) {
        throw std::invalid_argument(
            "--learner-team, --opponent-k and --opponent-stock-v3 need --opponent-model");
    }
    if (config.learnerTeam < -1 || config.learnerTeam > 1 || config.opponentK < 0) {
        throw std::invalid_argument("Invalid --learner-team or --opponent-k");
    }
    if (config.opponentK != 0 && !config.pace.active()) {
        throw std::invalid_argument("--opponent-k needs pace mode (--pace-k-min)");
    }
    if (config.thinkPolicy && !HIVEMIND_HAS_THINK_POLICY) {
        throw std::invalid_argument(
            "--think-policy true needs tools/think_policy.h (spec v7 WP4), which this build lacks");
    }
    if (league) {
        std::set<Engine*> all(engines.begin(), engines.end());
        all.insert(opponentEngines.begin(), opponentEngines.end());
        if (opponentEngines.size() != engines.size() || all.count(nullptr)
            || all.size() != engines.size() + opponentEngines.size()) {
            throw std::invalid_argument("League self-play needs one distinct opponent engine per engine");
        }
        if (opponentEngines.front()->wideInputs() != engines.front()->wideInputs()
            && !(config.opponentStockV3 && !opponentEngines.front()->wideInputs())) {
            // The game hands both teams the same clock planes unless the
            // opponent explicitly plays narrow stock v3 (--opponent-stock-v3).
            throw std::invalid_argument("The opponent network must match the learner's inputs (wide or not)");
        }
    }
    if (config.recordPrior && config.distillOutputDirectory.empty()) {
        throw std::invalid_argument("--record-prior needs --distill-output (it is an HDST field)");
    }
    config.search.validate();
    const bool spec7 = config.pace.active() || league || config.thinkPolicy;
    const bool checkpointing = config.checkpointGames > 0;
    if ((checkpointing || config.resume) && config.writeTrainingChunks) {
        throw std::invalid_argument("Self-play checkpoints need --training-chunks false");
    }
    if (config.resume && (config.seed == 0 || !checkpointing)) {
        throw std::invalid_argument("Resuming self-play needs a fixed --seed and --checkpoint-games");
    }
    const size_t gameThreads = std::max<size_t>(1, config.parallelGames);
    std::set<Engine*> uniqueEngines(engines.begin(), engines.end());
    if (uniqueEngines.size() != engines.size() || uniqueEngines.count(nullptr)
        || engines.size() < gameThreads) {
        throw std::invalid_argument("Self-play requires a distinct engine per game thread");
    }
    const uint64_t runId = config.seed != 0
        ? config.seed
        : static_cast<uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());
    // Checkpoints: every checkpointGames finished games, in game order, the
    // games not yet in a chunk go to checkpoint/games_<first game>.dst, and
    // checkpoint/progress records how far the chunks, those files and the PGN
    // reach. A resumed run cuts the PGN back to there, reloads the games not
    // yet in a chunk and plays on from the first game missing, each game on
    // the seed it always had.
    const std::filesystem::path checkpointDirectory = config.outputDirectory / "checkpoint";
    const std::filesystem::path progressPath = checkpointDirectory / "progress";
    const std::filesystem::path pgnPath = config.outputDirectory / "games.pgn";
    // Seat-clock games: the clocks behind every record (see write_seat_rows).
    const std::filesystem::path seatRowsPath = config.outputDirectory / "seat_clocks.tsv";
    const std::string distillPrefix = "search_" + std::to_string(runId);
    std::optional<SelfPlayProgress> resumed;
    if (config.resume && std::filesystem::exists(progressPath)) {
        resumed = read_progress(progressPath);
        if (resumed->seed != runId || resumed->games != config.games) {
            throw std::invalid_argument(
                "Self-play checkpoint is for another seed or game count");
        }
    }
    if (!resumed) {
        if (std::filesystem::exists(config.outputDirectory)
            && !std::filesystem::is_empty(config.outputDirectory)) {
            throw std::invalid_argument("Self-play output directory must be fresh");
        }
        if (!config.distillOutputDirectory.empty()
            && std::filesystem::exists(config.distillOutputDirectory)
            && !std::filesystem::is_empty(config.distillOutputDirectory)) {
            throw std::invalid_argument("Self-play distillation directory must be fresh");
        }
    }
    const std::filesystem::path trainingDirectory = config.outputDirectory / "training_data";
    std::filesystem::create_directories(config.outputDirectory);
    ChunkWriter chunkWriter(trainingDirectory, config.chunkSamples, runId);
    std::unique_ptr<distill::ChunkWriter> distillWriter;
    if (resumed) {
        std::filesystem::resize_file(pgnPath, resumed->pgnBytes);
        if (!config.distillOutputDirectory.empty()) {
            // A chunk written after the last progress record holds games the
            // checkpoint files hold too.
            for (size_t index = resumed->chunks;
                 std::filesystem::remove(config.distillOutputDirectory
                     / distill_chunk_name(distillPrefix, index));
                 ++index) {}
        }
    }
    if (!config.distillOutputDirectory.empty()) {
        distillWriter = std::make_unique<distill::ChunkWriter>(
            config.distillOutputDirectory, distillPrefix,
            config.distillChunkPositions, resumed.has_value());
    }
    // Playout cap counts (cap_counts.json, next to the distillation chunks)
    // and the state dump, both restored from the progress record on resume.
    const bool capActive = config.cap_active();
    const std::filesystem::path capCountsPath =
        (config.distillOutputDirectory.empty() ? config.outputDirectory
                                               : config.distillOutputDirectory)
        / "cap_counts.json";
    CapCounts capTotals;
    const bool recordStates = !config.recordStateOutput.empty();
    if (resumed && capActive) {
        if (!resumed->cap) {
            throw std::invalid_argument(
                "Self-play checkpoint was written without the playout cap options");
        }
        capTotals = *resumed->cap;
    }
    if (recordStates) {
        if (resumed) {
            if (!resumed->stateBytes) {
                throw std::invalid_argument(
                    "Self-play checkpoint was written without --record-state-output");
            }
            std::filesystem::resize_file(config.recordStateOutput, *resumed->stateBytes);
        } else {
            if (std::filesystem::exists(config.recordStateOutput)) {
                throw std::invalid_argument("--record-state-output must not exist yet");
            }
            if (config.recordStateOutput.has_parent_path()) {
                std::filesystem::create_directories(config.recordStateOutput.parent_path());
            }
            std::ofstream stream(config.recordStateOutput, std::ios::trunc);
            stream << "{\"type\": \"header\", \"version\": 1, \"seed\": " << runId
                   << ", \"nodes\": " << config.nodes
                   << ", \"max_macro_plies\": " << config.maxMacroPlies
                   << ", \"seat_clocks\": " << (config.wave2.seat_clocks() ? "true" : "false")
                   << ", \"input_channels\": " << NB_INPUT_CHANNELS
                   << ", \"time_state_bytes\": " << sizeof(TimeState) << "}\n";
            if (!stream) {
                throw std::runtime_error("Unable to write " + config.recordStateOutput.string());
            }
        }
    }
    std::vector<distill::Record> unchunked;  // since the last chunk or checkpoint file
    size_t unchunkedFirst = 0;
    size_t flushedGames = 0;
    if (resumed) {
        flushedGames = resumed->flushedGames;
        unchunkedFirst = resumed->done;
        for (const auto& [first, path] : checkpoint_files(checkpointDirectory)) {
            if (first < resumed->flushedGames || first >= resumed->done) {
                std::filesystem::remove(path);
                continue;
            }
            for (distill::Record& record : distill::read_chunk(path)) {
                if (distillWriter) {
                    distillWriter->append_unflushed(std::move(record));
                }
            }
        }
        std::cout << "selfplay resumed after " << resumed->done << '/' << config.games
                  << " games" << std::endl;
    }
    if (checkpointing) {
        std::filesystem::create_directories(checkpointDirectory);
    }
    const auto save_progress = [&](size_t done) {
        SelfPlayProgress progress;
        progress.seed = runId;
        progress.games = config.games;
        progress.done = done;
        progress.flushedGames = flushedGames;
        progress.chunks = distillWriter ? distillWriter->chunks_written() : 0;
        progress.pgnBytes = std::filesystem::exists(pgnPath)
            ? std::filesystem::file_size(pgnPath) : 0;
        if (capActive) {
            progress.cap = capTotals;
            write_cap_counts(capCountsPath, capTotals);
        }
        if (recordStates) {
            progress.stateBytes = std::filesystem::file_size(config.recordStateOutput);
        }
        write_progress(progressPath, progress);
    };
    // Games run in `parallelGames` threads, each with its own engine, so the
    // GPU overlaps many small searches; outputs are serialised.
    const size_t firstGame = resumed ? resumed->done : 0;
    std::atomic<size_t> nextGame{firstGame};
    std::mutex outputMutex;
    std::exception_ptr failure;
    // Finished games waiting for every earlier game to be written (guarded by
    // outputMutex), so the corpus order depends only on the seed.
    struct FinishedGame {
        std::vector<TrainingSample> samples;
        std::vector<distill::Record> distillRecords;
        std::vector<PgnMove> pgnMoves;
        int winner;
        int startingTeam;
        size_t rawPolicyMacroPlies;
        size_t rawPolicyEvents;
        std::string termination;
        TimeState initialTime;
        TimeState finalTime;
        // In a game exempt from resigning, the team the rule would have
        // resigned for (-1: none): what the resignation threshold is checked by.
        int wouldResignTeam;
        // Seat-clock games (--base-mix) only.
        std::optional<SeatClockSummary> seats;
        // Playout cap counts and --record-state-output lines.
        CapGameData cap;
    };
    std::map<size_t, FinishedGame> finishedGames;
    size_t nextOutput = firstGame;
    // Guarded by outputMutex.
    size_t resignChecks = 0;
    size_t wrongResignations = 0;
    std::atomic<uint64_t> searches{0};
    std::atomic<uint64_t> retainedVisits{0};
    std::atomic<uint64_t> searchedVisits{0};
    // Fix 1 (--team-tree-reuse), summed over the seat-clock games.
    std::atomic<uint64_t> teamTreeSearches{0};
    std::atomic<uint64_t> teamTreeHits{0};
    std::atomic<uint64_t> teamTreeVisits{0};
    std::array<std::atomic<uint64_t>, 4> teamTreeSeatHits{};
    std::map<std::string, uint64_t> teamTreeRefusals;  // guarded by outputMutex
    // Fix 3 (--plan-carry), summed over the seat-clock games.
    std::atomic<uint64_t> planCarrySearches{0};
    std::atomic<uint64_t> planCarryApplied{0};
    std::atomic<uint64_t> planCarryRecorded{0};
    std::map<std::string, uint64_t> planCarryDrops;  // guarded by outputMutex
    // Spec v6 (--hybrid-mode): what the hybrid did, over all games.
    std::mutex hybridMutex;
    HybridGameStats hybridTotals;
    // Spec v7 --think-policy, over the written searches (guarded by hybridMutex).
    double thinkScaleTotal = 0.0;
    uint64_t thinkSearchTotal = 0;
    uint64_t thinkMissingTotal = 0;
    std::atomic<uint64_t> opponentSearches{0};
    const auto writeGame = [&](size_t gameNumber, FinishedGame& game) {
        if (distillWriter) {
            // Finished games give WDL (loss, draw, win) and moves-left targets
            // (remaining team decisions, capped at 100, over 100, the scale
            // the search assumes). A game cut off at the macro-ply limit has
            // no real result: its WDL stays zero, which the trainer masks.
            // A resignation ends the game early, so the decisions left in it
            // say nothing about how long the position had to go: its records
            // keep the result and drop the moves-left target.
            const bool finished = game.termination != "macro-ply limit";
            const bool resigned = game.termination == "resignation";
            for (size_t index = 0; index < game.distillRecords.size(); ++index) {
                distill::Record& record = game.distillRecords[index];
                root_record::finish_record(record, game.samples[index].outcome, finished, resigned,
                                           decisions_left(game.samples, index));
                if (checkpointing) {
                    // A game stays in one chunk, so a checkpoint never splits it.
                    unchunked.push_back(record);
                    distillWriter->append_unflushed(std::move(record));
                } else {
                    distillWriter->append(std::move(record));
                }
            }
        }
        const size_t sampleCount = game.samples.size();
        if (capActive) {
            capTotals.add(game.cap.counts);
        }
        if (recordStates) {
            write_state_lines(config.recordStateOutput, gameNumber, game.cap,
                              game.samples, game.winner, game.termination);
        }
        if (config.writeTrainingChunks) {
            chunkWriter.append(std::move(game.samples));
        }
        append_pgn(
            pgnPath, gameNumber + 1, game.pgnMoves, game.winner, game.startingTeam,
            game.rawPolicyMacroPlies, game.rawPolicyEvents,
            config.initialClockSeconds, game.termination,
            game.initialTime, game.finalTime, game.seats ? &*game.seats : nullptr, spec7);
        if (game.seats) {
            write_seat_rows(seatRowsPath, gameNumber, *game.seats, spec7);
        }
        if (checkpointing) {
            const size_t done = gameNumber + 1;
            if (distillWriter && distillWriter->full()) {
                distillWriter->flush();
                flushedGames = done;
                unchunked.clear();
                unchunkedFirst = done;
                save_progress(done);
                for (const auto& [first, path] : checkpoint_files(checkpointDirectory)) {
                    std::filesystem::remove(path);
                }
            } else if (done % config.checkpointGames == 0) {
                if (!unchunked.empty()) {
                    distill::write_chunk(
                        checkpointDirectory / checkpoint_file_name(unchunkedFirst), unchunked);
                }
                unchunked.clear();
                unchunkedFirst = done;
                save_progress(done);
            }
        }
        std::cout << "selfplay game " << (gameNumber + 1) << '/' << config.games
                  << " raw " << game.rawPolicyMacroPlies
                  << " samples " << sampleCount
                  << " events " << game.pgnMoves.size()
                  << " termination " << game.termination;
        if (game.seats) {
            const SeatClockSummary& seats = *game.seats;
            std::cout << " lead " << seats.start.whiteLeadMs << "->"
                      << seats.finalWhiteLeadMs << " ms";
            if (seats.flagSeat >= 0) {
                std::cout << " flag-seat " << seat_name(seats.flagSeat);
            }
            std::cout << " clocks " << four(seats.finalClocks);
            if (config.wave2.hybrid.mode != HybridMode::OFF) {
                // Spec v6: played hybrid sits / triggered / searches, and
                // the sits in each team's last two decisions.
                const HybridGameStats& hybrid = seats.hybrid;
                std::cout << " hybrid " << hybrid.played << '/' << hybrid.triggered << '/'
                          << hybrid.searches << " recent w" << hybrid.recent_sits(Stockfish::WHITE)
                          << " b" << hybrid.recent_sits(Stockfish::BLACK);
                std::lock_guard lock(hybridMutex);
                hybridTotals.add(hybrid);
            }
            if (spec7) {
                // Spec v7 (hivemind.league.segment_summary reads these):
                // the teams' paces, the league's learner and its result,
                // the mean think scale of the written searches.
                if (config.pace.active()) {
                    std::cout << " k_white_team " << std::llround(seats.teamK[0])
                              << " k_black_team " << std::llround(seats.teamK[1]);
                }
                if (seats.learnerTeam >= 0) {
                    const char* learnerResult = game.winner < 0 ? "draw"
                        : game.winner == seats.learnerTeam ? "win" : "loss";
                    std::cout << " learner_team " << team_name(seats.learnerTeam)
                              << " learner_result " << learnerResult;
                }
                if (config.thinkPolicy) {
                    std::cout << " mean_s " << std::fixed << std::setprecision(3)
                              << seats.mean_think_scale() << std::defaultfloat << " think_missing "
                              << seats.thinkMissing;
                    std::lock_guard lock(hybridMutex);
                    thinkScaleTotal += seats.thinkScaleSum;
                    thinkSearchTotal += seats.thinkSearches;
                    thinkMissingTotal += seats.thinkMissing;
                }
            }
        } else if (game.initialTime.is_clocked()) {
            std::cout << " lead " << game.initialTime.lead_ms(Stockfish::WHITE)
                      << "->" << game.finalTime.lead_ms(Stockfish::WHITE) << " ms";
        }
        if (game.wouldResignTeam >= 0) {
            // Right when the team the rule picked went on to lose.
            const bool right = game.winner >= 0 && game.winner != game.wouldResignTeam;
            ++resignChecks;
            wrongResignations += right ? 0 : 1;
            std::cout << " resign-check " << (right ? "right" : "wrong");
        }
        // Piped to `hivemind contribute`, which counts these lines.
        std::cout << '\n';
        if (capActive) {
            // Its own line: the game line's parsers (labels.py, run_metrics.py)
            // end the termination at known keywords.
            std::cout << "selfplay cap game " << (gameNumber + 1) << " records "
                      << game.cap.counts.records << " deep " << game.cap.counts.deep
                      << " masked " << game.cap.counts.masked << '\n';
        }
        std::cout << std::flush;
    };
    auto playGames = [&](const std::vector<Engine*>& threadEngines,
                         const std::vector<Engine*>& threadOpponents) {
        std::vector<__half> distillPlanes(NB_INPUT_VALUES());
        Engine& rawPolicyEngine = *threadEngines.front();
        RawPolicyEvaluator rawPolicyEvaluator(
            static_cast<size_t>(rawPolicyEngine.getBatchSize()));
        // One agent per team in each game thread: their search workers and GC
        // threads outlive the game, and each game starts them from empty
        // trees. With tree reuse a team's next search continues its own tree,
        // through its move and the reply: the tree's terminal verdicts (mate
        // races, waiting-board mates) are judged for its root team, so a tree
        // is never handed to the other team.
        Agent agents[2];

        for (;;) {
            const size_t gameIndex = nextGame.fetch_add(1);
            if (gameIndex >= config.games) {
                break;
            }
            std::mt19937_64 randomEngine(selfplay_seed(runId, gameIndex));
            Board board;
            config.wave2.apply_board_rules(board);
            // Per team: the position its last search was rooted at and the
            // moves played since (its own, then the reply).
            std::array<std::optional<Board>, 2> lineRoots;
            std::array<std::vector<JointActionCandidate>, 2> lines;
            for (Agent& teamAgent : agents) {
                teamAgent.reset_search_state();
            }
            const int startingTeam = static_cast<int>(randomEngine() & 1ULL);
            Stockfish::Color team = startingTeam == 0 ? Stockfish::WHITE : Stockfish::BLACK;
            // The flag model lets the team that does not start sit all game.
            // Only the clock model draws from the random stream here, so flag
            // games replay exactly as before.
            TimeState time = config.clockModel
                ? sample_clock(config.clock, randomEngine)
                : TimeState::legacy(team, false);
            if (config.clockModel && !config.wave2.sitGate) {
                // SitGate off: a pass is always legal, in the game and the tree.
                time = time.with_sit_gate(false);
            }
            if (config.clockModel) {
                time = time.with_sit_plane_always(config.wave2.sitPlaneAlways);
            }
            const TimeState initialTime = time;
            int winner = -1;
            std::string termination = "macro-ply limit";
            std::vector<TrainingSample> samples;
            std::vector<distill::Record> distillRecords;
            std::vector<PgnMove> pgnMoves;
            std::array<int, 2> moveNumbers = {1, 1};
            const size_t initializationLength = sample_initialization_length(config, randomEngine);
            bool rawInitializationActive = initializationLength > 0;
            size_t rawPolicyMacroPlies = 0;
            size_t rawPolicyEvents = 0;
            const bool canResign = config.resignThreshold < 0.0f
                && (config.resignDisableFraction <= 0.0
                    || std::uniform_real_distribution<double>(0.0, 1.0)(randomEngine) >= config.resignDisableFraction);
            std::array<size_t, 2> consecutiveResignPlies = {0, 0};
            // A game exempt from resigning still runs the rule, to check it.
            const bool checksResign = !canResign && config.resignThreshold < 0.0f;
            int wouldResignTeam = -1;

            std::optional<SeatClockSummary> seats;
            CapGameData capData;
            const bool recordStates = !config.recordStateOutput.empty();
            if (config.wave2.seat_clocks()) {
                SeatClockGameResult played = play_seat_clock_game(
                    config, threadEngines, threadOpponents, agents, rawPolicyEvaluator, distillPlanes,
                    distillWriter != nullptr, runId, gameIndex, randomEngine);
                opponentSearches.fetch_add(played.opponentSearches, std::memory_order_relaxed);
                samples = std::move(played.samples);
                distillRecords = std::move(played.distillRecords);
                pgnMoves = std::move(played.pgnMoves);
                winner = played.winner;
                termination = std::move(played.termination);
                rawPolicyMacroPlies = played.rawPolicyMacroPlies;
                rawPolicyEvents = played.rawPolicyEvents;
                wouldResignTeam = played.wouldResignTeam;
                searches.fetch_add(samples.size(), std::memory_order_relaxed);
                teamTreeSearches.fetch_add(played.teamTreeSearches, std::memory_order_relaxed);
                teamTreeHits.fetch_add(played.teamTreeHits, std::memory_order_relaxed);
                teamTreeVisits.fetch_add(played.teamTreeVisits, std::memory_order_relaxed);
                for (int seat = 0; seat < 4; ++seat) {
                    teamTreeSeatHits[seat].fetch_add(played.teamTreeSeatHits[seat],
                                                     std::memory_order_relaxed);
                }
                if (!played.teamTreeRefusals.empty()) {
                    std::lock_guard lock(outputMutex);
                    for (const auto& [reason, count] : played.teamTreeRefusals) {
                        teamTreeRefusals[reason] += count;
                    }
                }
                planCarrySearches.fetch_add(played.planCarrySearches, std::memory_order_relaxed);
                planCarryApplied.fetch_add(played.planCarryApplied, std::memory_order_relaxed);
                planCarryRecorded.fetch_add(played.planCarryRecorded, std::memory_order_relaxed);
                if (!played.planCarryDrops.empty()) {
                    std::lock_guard lock(outputMutex);
                    for (const auto& [reason, count] : played.planCarryDrops) {
                        planCarryDrops[reason] += count;
                    }
                }
                seats = std::move(played.seats);
                capData = std::move(played.cap);
            }

            for (size_t macroPly = 0; !seats && macroPly < config.maxMacroPlies; ++macroPly) {
                const bool hasTimeAdvantage = time.can_sit(team);
                const GameStatus status = adjudicate_game(board, team, time);
                if (status != GameStatus::ONGOING) {
                    winner = adjudicated_winner(status, team);
                    termination = adjudicated_termination(status);
                    break;
                }

                if (rawInitializationActive && macroPly < initializationLength) {
                    const JointActionCandidate rawAction = sample_raw_policy_action(
                        rawPolicyEngine, rawPolicyEvaluator, board, team, time,
                        sample_raw_policy_temperature(config, randomEngine), randomEngine);
                    if (rawAction.jointPrior >= 0.0f
                        && !action_leads_to_terminal(board, rawAction, team, time)) {
                        time.advance(team, board.on_turn_on_both_boards(team));
                        if (rawAction.moveA != Stockfish::MOVE_NONE) {
                            append_pgn_move(
                                board, BOARD_A, rawAction.moveA, moveNumbers, pgnMoves.size(),
                                config.initialClockSeconds, pgnMoves);
                            board.push_move(BOARD_A, rawAction.moveA);
                            if (recordStates) {
                                capData.moves.emplace_back(BOARD_A, static_cast<int>(rawAction.moveA));
                            }
                        }
                        if (rawAction.moveB != Stockfish::MOVE_NONE) {
                            append_pgn_move(
                                board, BOARD_B, rawAction.moveB, moveNumbers, pgnMoves.size(),
                                config.initialClockSeconds, pgnMoves);
                            board.push_move(BOARD_B, rawAction.moveB);
                            if (recordStates) {
                                capData.moves.emplace_back(BOARD_B, static_cast<int>(rawAction.moveB));
                            }
                        }
                        rawPolicyMacroPlies++;
                        rawPolicyEvents = pgnMoves.size();
                        team = ~team;
                        continue;
                    }
                    rawInitializationActive = false;
                }

                TrainingSample sample;
                sample.gameId = gameIndex;
                sample.macroPly = static_cast<uint16_t>(std::min<size_t>(
                    macroPly, std::numeric_limits<uint16_t>::max()));
                sample.team = team == Stockfish::WHITE ? 0 : 1;
                sample.hasTimeAdvantage = hasTimeAdvantage ? 1 : 0;
                if (config.writeTrainingChunks) {
                    sample.planes = encode_planes(board, team, time);
                }

                const size_t teamIndex = team == Stockfish::WHITE ? 0 : 1;
                Agent& agent = agents[teamIndex];
                if (!config.treeReuse) {
                    agent.reset_search_state();
                } else if (lineRoots[teamIndex]) {
                    retainedVisits.fetch_add(
                        static_cast<uint64_t>(std::max(
                            0, agent.retain_played_line(*lineRoots[teamIndex], lines[teamIndex]))),
                        std::memory_order_relaxed);
                }
                SearchOptions searchOptions;
                const size_t baseNodes = randomized_node_budget(config, randomEngine);
                const CapDecision cap = cap_decision(config, runId, gameIndex, macroPly, baseNodes);
                searchOptions.targetNodes = cap.targetNodes;
                // The moves played are sampled, so the subtree worth keeping is
                // the one they lead to, retained before this team's next search.
                searchOptions.retainForReuse = false;
                if (config.treeReuse) {
                    searchOptions.reusedVisitsCount = true;
                    searchOptions.minNewNodes = std::max<size_t>(1, static_cast<size_t>(std::ceil(
                        config.treeReuseMinNewFraction
                        * static_cast<double>(searchOptions.targetNodes))));
                }
                searchOptions.search.enableMateProbe = config.fairyStockfishMateNodes > 0;
                searchOptions.mateProbeNodes = config.fairyStockfishMateNodes;
                searchOptions.completeMateProbe = config.fairyStockfishMateNodes > 0;
                // Self-play policy targets and temperature sampling are visit-based.
                // Keep that data-generation contract until it has a dedicated
                // Gumbel-improved policy target rather than biased halving visits.
                searchOptions.search.enableGumbelRootSearch = false;
                if (!config.rootScans) {
                    searchOptions.search.enableRootMateSearch = false;
                    searchOptions.search.certifySelectedMove = false;
                }
                searchOptions.search.rootDirichletAlpha = config.dirichletAlpha;
                searchOptions.search.rootDirichletEpsilon = cap.dirichletEpsilon;
                searchOptions.search.rootNoiseSeed = selfplay_seed(runId, gameIndex * config.maxMacroPlies + macroPly);
                config.forced.apply(searchOptions.search);  // rank 9, off by default
                searchOptions.search.useWaitHead = config.waitHead;  // off by default
                config.search.apply(searchOptions.search);  // unset: nothing changes
                searchOptions.search.keepNetworkPriors = config.recordPrior;
                if (config.clockModel) {
                    searchOptions.clock = time;
                    if (config.wave2.durativeTree) {
                        // The durative tree on the lead-only clock (no
                        // --base-mix): seat clocks derived from the lead.
                        DurativeConfig durative = config.wave2.durative_config();
                        durative.rootMoveTimeMs = time.next_move_time_ms(team);
                        searchOptions.clock = TimeState::durative(
                            time, team, board.side_to_move(BOARD_A),
                            board.side_to_move(BOARD_B), durative);
                    } else if (config.wave2.realJointTree) {
                        DurativeConfig durative = config.wave2.durative_config();
                        durative.rootMoveTimeMs = time.next_move_time_ms(team);
                        searchOptions.clock = TimeState::real_joint(
                            time, team, board.side_to_move(BOARD_A),
                            board.side_to_move(BOARD_B), durative);
                    }
                }
                StateLine state;
                if (recordStates) {
                    state.prefix = capData.moves.size();
                    state.ply = sample.macroPly;
                    state.team = sample.team;
                    state.hasTimeAdvantage = hasTimeAdvantage;
                    state.clockSet = searchOptions.clock.has_value();
                    state.clock = searchOptions.clock.value_or(time);
                    state.noiseSeed = searchOptions.search.rootNoiseSeed;
                    state.baseNodes = baseNodes;
                    state.targetNodes = searchOptions.targetNodes;
                    state.minNewNodes = searchOptions.minNewNodes;
                    state.epsilon = searchOptions.search.rootDirichletEpsilon;
                    state.deep = cap.deep;
                    state.masked = cap.masked;
                }
                const JointActionCandidate choice = agent.run_search(
                    board, threadEngines, team, hasTimeAdvantage, searchOptions);
                std::vector<RootEdgeStats> edges = agent.root_edge_stats();
                if (agent.search_status() != GameStatus::ONGOING) {
                    winner = adjudicated_winner(agent.search_status(), team);
                    termination = adjudicated_termination(agent.search_status());
                    break;
                }
                if (edges.empty()) {
                    throw std::runtime_error("Ongoing search returned no root edges");
                }
                const uint64_t actualVisits = std::accumulate(
                    edges.begin(), edges.end(), uint64_t{0},
                    [](uint64_t total, const RootEdgeStats& edge) {
                        return total + static_cast<uint64_t>(std::max(0, edge.visits));
                    });
                sample.nodes = static_cast<uint32_t>(std::min<uint64_t>(
                    actualVisits, std::numeric_limits<uint32_t>::max()));
                searches.fetch_add(1, std::memory_order_relaxed);
                searchedVisits.fetch_add(actualVisits, std::memory_order_relaxed);

                edges = selfplay_policy_edges(edges, agent.root_type(), choice, agent.certified_choice());
                if (config.forced.active() && config.forced.pruning_on()) {
                    edges = prune_policy_target(edges, config.forced.k, searchOptions.search.cpuctInit,
                                                searchOptions.search.cpuctBase, actualVisits);
                }
                const float rootQ = agent.root_q();
                sample.rootQ = rootQ;
                if (config.writeTrainingChunks) {
                    sample.policyA = marginal_policy(board, BOARD_A, edges);
                    sample.policyB = marginal_policy(board, BOARD_B, edges);
                    sample.jointPolicy = joint_policy(board, edges);
                }
                if (distillWriter) {
                    // WDL stays zero: search has a value but no WDL distribution,
                    // so these records carry no WDL or moves-left target.
                    distill::Record record = root_record::search_record(
                        board, team, time, edges, rootQ, sample.macroPly);
                    if (cap.masked) {
                        record.policy[0].clear();
                        record.policy[1].clear();
                    }
                    if (config.recordPrior) {
                        root_record::attach_prior(record, board, agent.root_network_priors());
                    }
                    distillRecords.push_back(std::move(record));
                }
                if (config.cap_active()) {
                    ++capData.counts.records;
                    capData.counts.deep += cap.deep ? 1 : 0;
                    capData.counts.masked += cap.masked ? 1 : 0;
                    (cap.deep ? capData.counts.deepVisits : capData.counts.fastVisits) += actualVisits;
                }
                if (recordStates) {
                    state.visits = sample.nodes;
                    capData.states.push_back(state);
                }
                samples.push_back(std::move(sample));

                if (cap.feedsResign && checksResign && wouldResignTeam < 0) {
                    consecutiveResignPlies[teamIndex] = rootQ <= config.resignThreshold
                        ? consecutiveResignPlies[teamIndex] + 1 : 0;
                    if (consecutiveResignPlies[teamIndex] >= config.resignConsecutivePlies) {
                        wouldResignTeam = team == Stockfish::WHITE ? 0 : 1;
                    }
                }
                if (canResign && cap.feedsResign) {
                    if (rootQ <= config.resignThreshold) {
                        consecutiveResignPlies[teamIndex]++;
                        if (consecutiveResignPlies[teamIndex] >= config.resignConsecutivePlies) {
                            winner = team == Stockfish::WHITE ? 1 : 0;
                            termination = "resignation";
                            break;
                        }
                    } else {
                        consecutiveResignPlies[teamIndex] = 0;
                    }
                }

                const JointActionCandidate action = select_action(
                    edges, mcts_temperature(config, macroPly), randomEngine);
                if (config.treeReuse) {
                    lineRoots[teamIndex].emplace(board);
                    lines[teamIndex] = {action};
                    if (lineRoots[1 - teamIndex]) {
                        lines[1 - teamIndex].push_back(action);
                    }
                }
                time.advance(team, board.on_turn_on_both_boards(team));
                if (action.moveA == Stockfish::MOVE_NONE && action.moveB == Stockfish::MOVE_NONE) {
                    team = ~team;
                    continue;
                }

                if (action.moveA != Stockfish::MOVE_NONE) {
                    append_pgn_move(
                        board, BOARD_A, action.moveA, moveNumbers, pgnMoves.size(),
                        config.initialClockSeconds, pgnMoves);
                    board.push_move(BOARD_A, action.moveA);
                    if (recordStates) {
                        capData.moves.emplace_back(BOARD_A, static_cast<int>(action.moveA));
                    }
                }
                if (action.moveB != Stockfish::MOVE_NONE) {
                    append_pgn_move(
                        board, BOARD_B, action.moveB, moveNumbers, pgnMoves.size(),
                        config.initialClockSeconds, pgnMoves);
                    board.push_move(BOARD_B, action.moveB);
                    if (recordStates) {
                        capData.moves.emplace_back(BOARD_B, static_cast<int>(action.moveB));
                    }
                }

                team = ~team;
            }

            const GameStatus finalStatus = seats
                ? GameStatus::ONGOING : adjudicate_game(board, team, time);
            if (winner < 0 && finalStatus != GameStatus::ONGOING) {
                winner = adjudicated_winner(finalStatus, team);
                termination = adjudicated_termination(finalStatus);
            }

            for (size_t index = 0; index < samples.size(); ++index) {
                TrainingSample& sample = samples[index];
                sample.outcome = winner < 0 ? 0 : (sample.team == winner ? 1 : -1);
                sample.wdl = static_cast<uint8_t>(sample.outcome + 1);
                sample.movesLeft = static_cast<uint16_t>(std::min<size_t>(
                    decisions_left(samples, index), std::numeric_limits<uint16_t>::max()));
            }
            // Hand the game to the writer; games are written in index order, but a
            // finished thread starts its next game instead of waiting for earlier
            // (possibly much longer) games to finish.
            const std::lock_guard<std::mutex> lock(outputMutex);
            if (failure) {
                return;
            }
            finishedGames.emplace(gameIndex, FinishedGame{
                std::move(samples), std::move(distillRecords), std::move(pgnMoves), winner,
                startingTeam, rawPolicyMacroPlies, rawPolicyEvents, std::move(termination),
                initialTime, time, wouldResignTeam, std::move(seats), std::move(capData)});
            for (auto next = finishedGames.find(nextOutput); next != finishedGames.end();
                 next = finishedGames.find(nextOutput)) {
                writeGame(next->first, next->second);
                finishedGames.erase(next);
                ++nextOutput;
            }
        }
    };

    if (gameThreads == 1) {
        playGames(engines, opponentEngines);
    } else {
        std::vector<std::thread> threads;
        for (size_t threadIndex = 0; threadIndex < gameThreads; ++threadIndex) {
            threads.emplace_back([&, threadIndex] {
                try {
                    playGames({engines[threadIndex]},
                              league ? std::vector<Engine*>{opponentEngines[threadIndex]}
                                     : std::vector<Engine*>{});
                } catch (...) {
                    const std::lock_guard<std::mutex> lock(outputMutex);
                    if (!failure) {
                        failure = std::current_exception();
                    }
                    nextGame = config.games;  // stop the other threads
                }
            });
        }
        for (std::thread& thread : threads) {
            thread.join();
        }
        if (failure) {
            std::rethrow_exception(failure);
        }
    }

    chunkWriter.finish();
    if (distillWriter) {
        distillWriter->flush();
    }
    if (capActive) {
        write_cap_counts(capCountsPath, capTotals);
        std::cout << "selfplay cap: " << capTotals.records << " records, " << capTotals.deep
                  << " deep, " << capTotals.masked << " masked, visits deep "
                  << capTotals.deepVisits << " other " << capTotals.fastVisits << '\n';
    }
    if (checkpointing) {
        std::filesystem::remove_all(checkpointDirectory);
    }
    if (config.treeReuse && searchedVisits > 0) {
        std::cout << "selfplay tree reuse: " << std::fixed << std::setprecision(1)
                  << 100.0 * static_cast<double>(retainedVisits)
                         / static_cast<double>(searchedVisits)
                  << "% of root visits carried over, " << searches << " searches" << '\n';
    }
    if (config.wave2.teamTreeReuse) {
        // Fix 1: how often a search started from the team's retained tree,
        // the mean visits it recovered then, and the adoptions per deciding
        // seat (both seats of a team share its tree).
        const uint64_t hits = teamTreeHits.load();
        const uint64_t total = teamTreeSearches.load();
        std::cout << "selfplay team tree reuse: " << std::fixed << std::setprecision(1)
                  << (total > 0 ? 100.0 * static_cast<double>(hits) / static_cast<double>(total)
                                : 0.0)
                  << "% of searches (" << hits << "/" << total << "), "
                  << (hits > 0 ? static_cast<double>(teamTreeVisits.load())
                                     / static_cast<double>(hits) : 0.0)
                  << " mean visits recovered, by seat";
        for (int seat = 0; seat < 4; ++seat) {
            std::cout << ' ' << seat_name(seat) << ' ' << teamTreeSeatHits[seat].load();
        }
        std::cout << ", refused";
        for (const auto& [reason, count] : teamTreeRefusals) {
            std::cout << ' ' << reason << ' ' << count;
        }
        std::cout << '\n';
    }
    if (config.wave2.planCarry) {
        // Fix 3: how many decisions remembered a half for a seat still to
        // decide, how many searches mixed one in, and why the rest were
        // dropped (mostly "board changed": the seat's board moved first).
        std::cout << "selfplay plan carry: " << planCarryRecorded.load() << " recorded, "
                  << planCarryApplied.load() << " applied in " << planCarrySearches.load()
                  << " searches, dropped";
        for (const auto& [reason, count] : planCarryDrops) {
            std::cout << ' ' << reason << ' ' << count;
        }
        std::cout << '\n';
    }
    if (config.wave2.hybrid.mode != HybridMode::OFF) {
        std::cout << "selfplay hybrid: " << hybridTotals.summary() << '\n';
    }
    if (league) {
        std::cout << "selfplay league: learner records only, " << opponentSearches.load()
                  << " opponent searches not written" << '\n';
    }
    if (config.thinkPolicy) {
        std::cout << "selfplay think policy: mean scale " << std::fixed << std::setprecision(3)
                  << (thinkSearchTotal > 0 ? thinkScaleTotal / static_cast<double>(thinkSearchTotal) : 1.0)
                  << " over " << thinkSearchTotal << " searches, " << thinkMissingTotal
                  << " without a think_gain head" << std::defaultfloat << '\n';
    }
    if (config.waitHead) {
        std::cout << "selfplay wait head: on, the network "
                  << (engines.front()->hasWait() ? "has" : "has no")
                  << " wait output" << '\n';
    }
    if (resignChecks > 0) {
        std::cout << "selfplay resign check: " << resignChecks
                  << " games exempt from resigning would have resigned, "
                  << wrongResignations << " of them wrongly" << '\n';
    }
    // `hivemind rl-loop` checks this line rather than counting game lines,
    // which a resumed run prints only for the games it played.
    std::cout << "selfplay complete " << config.games << " games" << std::endl;
    return 0;
}
