// Strength plan 2026-11-28 (main repo docs/strength_plan_2026-11-28.md):
// rank 12's scale knob (VarianceCpuctScalePermille), rank 11's
// first-visit-only enhanced checks (EnhancedChecksFirstVisit), the search
// options of the tournament and self-play command lines (tools/search_knobs.h)
// and self-play --record-prior (HDST v4, main repo docs/time_strength_runs.md
// section 10). Each is off by default; off, everything is as before.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "common/globals.h"
#include "common/utils.h"
#include "environment/board.h"
#include "nn/backend_compat.h"
#include "nn/engine.h"
#include "search/agent.h"
#include "search/node.h"
#include "search/search_params.h"
#include "tools/distill_data.h"
#include "tools/root_record.h"
#include "tools/search_knobs.h"
#include "tools/selfplay.h"
#include "tools/tournament.h"

namespace {

std::filesystem::path data_file(const char* name) {
    return std::filesystem::path(__FILE__).parent_path() / "data" / name;
}

class StrengthExtras : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        init_fairy_stockfish();
        init_policy_index();
    }
};

SearchParams::RuntimeConfig flat_config() {
    SearchParams::RuntimeConfig config;
    config.enableGumbelRootSearch = false;
    config.enableDynamicFpu = false;
    config.cpuctInit = 2.5f;
    config.cpuctBase = 1.0e20f;
    config.puctWidening = false;
    return config;
}

}  // namespace

// ---- rank 12: the scale ("factor") knob -------------------------------------

TEST(VarianceCpuctScale, DefaultIsKataGosAndTheKnobScalesTheDeviation) {
    const SearchParams::RuntimeConfig config;
    EXPECT_EQ(config.varianceCpuctScale, SearchParams::VARIANCE_CPUCT_SCALE);
    // The default argument is the old formula bit for bit.
    for (float stdev : {0.1f, 0.4f, 0.55f, 2.0f}) {
        EXPECT_EQ(SearchParams::variance_cpuct_factor(stdev, 0.4f),
                  SearchParams::variance_cpuct_factor(stdev, 0.4f, SearchParams::VARIANCE_CPUCT_SCALE));
    }
    // 1 + scale (s / s_ref - 1): s = 0.6, s_ref = 0.4 -> 1 + 0.5 scale.
    EXPECT_FLOAT_EQ(SearchParams::variance_cpuct_factor(0.6f, 0.4f, 0.5f), 1.25f);
    EXPECT_FLOAT_EQ(SearchParams::variance_cpuct_factor(0.6f, 0.4f, 2.0f), 2.0f);
    // Scale 0: no scaling at all; still clamped.
    EXPECT_FLOAT_EQ(SearchParams::variance_cpuct_factor(3.0f, 0.4f, 0.0f), 1.0f);
    EXPECT_FLOAT_EQ(SearchParams::variance_cpuct_factor(100.0f, 0.4f, 10.0f),
                    SearchParams::VARIANCE_CPUCT_MAX_FACTOR);
    EXPECT_FLOAT_EQ(SearchParams::variance_cpuct_factor(0.6f, 0.4f, NAN), 1.0f);
}

TEST_F(StrengthExtras, VarianceCpuctScaleZeroSelectsAsPlainPuct) {
    // Child 0 at +1 five times, child 1 at -1 five times: a wide spread. With
    // the option on at scale 0 the factor is 1, so selection is plain PUCT.
    auto build = [](Node& node, const SearchParams::RuntimeConfig& config) {
        ASSERT_TRUE(node.try_init_and_expand(
            {Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3)},
            {Stockfish::MOVE_NONE}, {0.4f, 0.35f, 0.25f}, {1.0f}, false, true, false, config));
        JointActionCandidate action;
        ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);
        ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);
        for (int i = 0; i < 5; ++i) {
            node.update(0, 1.0f);
            node.update(1, -1.0f);
        }
    };
    auto pick = [](Node& node, const SearchParams::RuntimeConfig& config) {
        Node::ChildSelection selection = node.select_child_and_apply_virtual_loss(config);
        if (selection.hasEvaluationReservation) selection.child->release_evaluation_reservation();
        node.remove_virtual_loss(selection.childIdx);
        return selection.childIdx;
    };
    SearchParams::RuntimeConfig plain = flat_config();
    plain.cpuctInit = 0.6f;
    SearchParams::RuntimeConfig zero = plain;
    zero.varianceScaledCpuct = true;
    zero.varianceCpuctScale = 0.0f;
    Node a(Stockfish::WHITE), b(Stockfish::WHITE);
    build(a, plain);
    build(b, zero);
    for (int round = 0; round < 3; ++round) {
        EXPECT_EQ(pick(b, zero), pick(a, plain)) << round;
    }
}

// ---- rank 11: first-visit-only enhanced checks --------------------------------

namespace {

struct CheckNode {
    std::unique_ptr<Node> node = std::make_unique<Node>(Stockfish::WHITE);
    int checkIdx = -1;
};

// Board A: two quiet moves (0.6, 0.35) and a check (0.05); board B passes.
// The search's checks floor is 0.4; children 0 and 1 are opened.
CheckNode check_node(const SearchParams::RuntimeConfig& config) {
    CheckNode made;
    const std::vector<Stockfish::Move> actions = {Stockfish::Move(1), Stockfish::Move(2),
                                                  Stockfish::Move(3)};
    const std::vector<float> clean = {0.6f, 0.35f, 0.05f};
    std::vector<float> raised = clean;
    EXPECT_TRUE(SearchParams::enhance_check_priors(raised, {0, 0, 1}, 0.4f));
    const std::vector<float> cleanB = {1.0f};
    EXPECT_TRUE(made.node->try_init_and_expand(
        actions, {Stockfish::MOVE_NONE}, raised, {1.0f}, false, true, false, config,
        {}, {}, {}, {}, 0, 0, -1, {}, {}, 0, &clean, &cleanB));
    JointActionCandidate action;
    EXPECT_NE(made.node->expand_next_joint_child(nullptr, 0, action, config), nullptr);
    EXPECT_EQ(action.moveA, Stockfish::Move(3));  // the raised check opens second
    made.checkIdx = 1;
    return made;
}

}  // namespace

TEST_F(StrengthExtras, EnhancedChecksFirstVisitIsOffByDefault) {
    const SearchParams::RuntimeConfig config;
    EXPECT_FALSE(config.enhancedChecksFirstVisit);
    EXPECT_FALSE(config.keepNetworkPriors);
}

TEST_F(StrengthExtras, FirstVisitOnlyBonusReturnsTheCheckToItsNetworkPrior) {
    SearchParams::RuntimeConfig config = flat_config();
    config.enhancedChecksThreshold = 0.4f;
    config.enhancedChecksFirstVisit = true;
    CheckNode made = check_node(config);
    Node& node = *made.node;
    const float raised = 0.4f / 1.35f;
    EXPECT_NEAR(node.get_child_prior(made.checkIdx), raised, 1e-6f);
    // First visit (virtual loss): the network's prior from now on.
    node.apply_virtual_loss(made.checkIdx);
    EXPECT_NEAR(node.get_child_prior(made.checkIdx), 0.05f, 1e-6f);
    // Back to unvisited (the visit was cancelled): the bonus again.
    node.remove_virtual_loss(made.checkIdx);
    EXPECT_NEAR(node.get_child_prior(made.checkIdx), raised, 1e-6f);
    // A real visit: network prior for good, and a quiet move gets its own back too.
    node.update(made.checkIdx, 0.0f);
    EXPECT_NEAR(node.get_child_prior(made.checkIdx), 0.05f, 1e-6f);
    node.update(0, 0.0f);
    EXPECT_NEAR(node.get_child_prior(0), 0.6f, 1e-6f);
}

TEST_F(StrengthExtras, PlainBonusKeepsTheRaisedPriorAfterTheFirstVisit) {
    SearchParams::RuntimeConfig config = flat_config();
    config.enhancedChecksThreshold = 0.4f;  // first-visit-only off
    CheckNode made = check_node(config);
    const float before = made.node->get_child_prior(made.checkIdx);
    made.node->update(made.checkIdx, 0.0f);
    EXPECT_EQ(made.node->get_child_prior(made.checkIdx), before);
    EXPECT_EQ(made.node->check_ratio(made.checkIdx), 1.0f);
    EXPECT_TRUE(made.node->network_priors(0).empty());  // nothing kept
}

TEST_F(StrengthExtras, FirstVisitOnlyKeepsNoRatiosWhereNothingWasRaised) {
    SearchParams::RuntimeConfig config = flat_config();
    config.enhancedChecksThreshold = 0.4f;
    config.enhancedChecksFirstVisit = true;
    Node node(Stockfish::WHITE);
    const std::vector<float> priors = {0.6f, 0.4f};
    const std::vector<float> passB = {1.0f};
    ASSERT_TRUE(node.try_init_and_expand({Stockfish::Move(1), Stockfish::Move(2)},
                                         {Stockfish::MOVE_NONE}, priors, passB, false, true,
                                         false, config, {}, {}, {}, {}, 0, 0, -1, {}, {}, 0,
                                         &priors, &passB));
    node.update(0, 0.0f);
    EXPECT_EQ(node.get_child_prior(0), 0.6f);
    EXPECT_EQ(node.check_ratio(0), 1.0f);
}

// Probe networks (wait_plus, uniform) load in ONNX Runtime only; TensorRT refuses FP32 probes, as in test_wait_head.cc.
#if defined(HIVEMIND_BACKEND_ONNXRUNTIME)
// ---- searches: the options off are bit-exact; the record prior --------------

namespace {

struct SearchRun {
    std::vector<RootEdgeStats> edges;
    std::array<std::vector<std::pair<Stockfish::Move, float>>, 2> priors;
    std::vector<std::pair<Stockfish::Move, float>> boardA;
};

SearchRun search(const SearchParams::RuntimeConfig& extra, size_t nodes = 300) {
    Engine engine(0, 1);
    EXPECT_TRUE(engine.loadNetwork(data_file("wait_plus.onnx").string(), ""));
    Agent agent(1);
    SearchOptions options;
    options.targetNodes = nodes;
    options.verbose = false;
    options.enablePonder = false;
    options.retainForReuse = false;
    options.search = extra;
    options.search.enableMateProbe = false;
    options.search.enableRootMateSearch = false;
    options.search.certifySelectedMove = false;
    options.search.enableGumbelRootSearch = false;
    Board board;
    agent.run_search(board, {&engine}, Stockfish::WHITE, true, options);
    SearchRun run;
    run.edges = agent.root_edge_stats();
    run.priors = agent.root_network_priors();
    return run;
}

void expect_same(const SearchRun& a, const SearchRun& b) {
    ASSERT_EQ(a.edges.size(), b.edges.size());
    for (size_t i = 0; i < a.edges.size(); ++i) {
        EXPECT_EQ(a.edges[i].action.moveA, b.edges[i].action.moveA) << i;
        EXPECT_EQ(a.edges[i].action.moveB, b.edges[i].action.moveB) << i;
        EXPECT_EQ(a.edges[i].visits, b.edges[i].visits) << i;
        EXPECT_EQ(a.edges[i].q, b.edges[i].q) << i;
    }
}

}  // namespace

TEST_F(StrengthExtras, KeepingNetworkPriorsChangesNoSearchAndTheyAreTheNetworksPolicy) {
    SearchParams::RuntimeConfig plain;
    const SearchRun off = search(plain);
    ASSERT_FALSE(off.edges.empty());
    EXPECT_TRUE(off.priors[0].empty());
    SearchParams::RuntimeConfig keep;
    keep.keepNetworkPriors = true;
    const SearchRun on = search(keep);
    expect_same(off, on);
    // White is on turn on A only (with the pass): a distribution over its actions.
    ASSERT_FALSE(on.priors[0].empty());
    float sum = 0.0f;
    for (const auto& [move, prior] : on.priors[0]) {
        EXPECT_GE(prior, 0.0f);
        sum += prior;
    }
    EXPECT_NEAR(sum, 1.0f, 1e-4f);
    ASSERT_EQ(on.priors[1].size(), 1u);  // board B: the forced wait
    // The first-visit option with no threshold does nothing either.
    SearchParams::RuntimeConfig firstVisit;
    firstVisit.enhancedChecksFirstVisit = true;
    expect_same(off, search(firstVisit));
    // Scale knob at its default with the variance option off: nothing.
    SearchParams::RuntimeConfig scale;
    scale.varianceCpuctScale = 2.0f;
    expect_same(off, search(scale));
}

TEST_F(StrengthExtras, NetworkPriorsComeBeforeNoiseAndTheChecksBonus) {
    SearchParams::RuntimeConfig keep;
    keep.keepNetworkPriors = true;
    const SearchRun plain = search(keep, 100);
    SearchParams::RuntimeConfig noisy = keep;
    noisy.rootDirichletAlpha = 0.3f;
    noisy.rootDirichletEpsilon = 0.5f;
    noisy.rootNoiseSeed = 7;
    noisy.enhancedChecksThreshold = 0.3f;
    noisy.enhancedChecksFirstVisit = true;
    const SearchRun other = search(noisy, 100);
    ASSERT_EQ(plain.priors[0].size(), other.priors[0].size());
    for (size_t i = 0; i < plain.priors[0].size(); ++i) {
        EXPECT_EQ(plain.priors[0][i].first, other.priors[0][i].first);
        EXPECT_EQ(plain.priors[0][i].second, other.priors[0][i].second);
    }
}

#endif  // HIVEMIND_BACKEND_ONNXRUNTIME

// ---- HDST v4 -------------------------------------------------------------------

namespace {

uint32_t chunk_version(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    char header[8] = {};
    stream.read(header, sizeof(header));
    uint32_t version = 0;
    std::memcpy(&version, header + 4, sizeof(version));
    return version;
}

distill::Record sample_record(uint16_t ply) {
    distill::Record record;
    record.value = 0.25f;
    record.ply = ply;
    record.policy[0] = {{10, hm::float_to_half_bits(0.75f)}, {20, hm::float_to_half_bits(0.25f)}};
    return record;
}

}  // namespace

TEST(RecordPriorChunk, WithoutPriorsTheChunkIsV2AndWithThemV4RoundTrip) {
    const auto dir = std::filesystem::temp_directory_path()
        / ("hivemind_record_prior_" + std::to_string(
               std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(dir);
    std::vector<distill::Record> records = {sample_record(1), sample_record(2)};
    distill::write_chunk(dir / "plain.dst", records);
    EXPECT_EQ(chunk_version(dir / "plain.dst"), 2u);
    const auto plainBytes = std::filesystem::file_size(dir / "plain.dst");

    records[1].hasPrior = true;
    records[1].prior[0] = {hm::float_to_half_bits(0.5f), hm::float_to_half_bits(0.125f)};
    distill::write_chunk(dir / "prior.dst", records);
    EXPECT_EQ(chunk_version(dir / "prior.dst"), 4u);
    // v2 + hasPrior u8[N] + prior f16[P].
    EXPECT_EQ(std::filesystem::file_size(dir / "prior.dst"), plainBytes + 2 + 4 * 2);
    const std::vector<distill::Record> back = distill::read_chunk(dir / "prior.dst");
    ASSERT_EQ(back.size(), 2u);
    EXPECT_FALSE(back[0].hasPrior);
    EXPECT_TRUE(back[0].prior[0].empty());
    EXPECT_TRUE(back[1].hasPrior);
    EXPECT_EQ(back[1].prior[0], records[1].prior[0]);
    EXPECT_TRUE(back[1].prior[1].empty());
    EXPECT_EQ(back[1].policy[0][1].index, 20);

    records[1].prior[0].pop_back();
    EXPECT_THROW(distill::write_chunk(dir / "bad.dst", records), std::invalid_argument);
    std::filesystem::remove_all(dir);
}

// ---- command-line search options -------------------------------------------

TEST(SearchKnobs, UnsetChangesNothingAndEachSideParsesItsOwn) {
    TournamentConfig config;
    const SearchParams::RuntimeConfig before = config.searchConfigFor(true);
    const SearchParams::RuntimeConfig stock;
    EXPECT_EQ(before.useWaitHead, stock.useWaitHead);
    EXPECT_EQ(before.varianceScaledCpuct, stock.varianceScaledCpuct);
    EXPECT_EQ(before.enableMateProbe, stock.enableMateProbe);
    EXPECT_EQ(before.enableGumbelRootSearch, stock.enableGumbelRootSearch);
    EXPECT_TRUE(config.contenderKnobs.empty());

    for (const auto& [option, value] : std::vector<std::pair<std::string, std::string>>{
             {"--contender-wait-head", "true"},
             {"--contender-cpuct-base", "5000"},
             {"--contender-dynamic-fpu", "false"},
             {"--contender-variance-scaled-cpuct", "true"},
             {"--contender-variance-cpuct-scale", "1.5"},
             {"--contender-enhanced-checks", "0.1"},
             {"--contender-enhanced-checks-first-visit", "true"},
             {"--contender-root-epsilon-greedy", "0.02"},
             {"--contender-forced-playouts-k", "2"},
             {"--contender-forced-playouts-edges", "all"},
             {"--contender-draw-contempt", "0.1"},
             {"--contender-mate-probe", "false"},
             {"--contender-internal-mate-probe", "bias"},
             {"--contender-gumbel-root-search", "true"},
             {"--contender-root-gumbel-pool-size", "64"},
             {"--baseline-wait-head", "false"}}) {
        EXPECT_TRUE(parse_side_search_knob(option, value, config.contenderKnobs, config.baselineKnobs))
            << option;
    }
    const SearchParams::RuntimeConfig contender = config.searchConfigFor(true);
    EXPECT_TRUE(contender.useWaitHead);
    EXPECT_FLOAT_EQ(contender.cpuctBase, 5000.0f);
    EXPECT_FALSE(contender.enableDynamicFpu);
    EXPECT_TRUE(contender.varianceScaledCpuct);
    EXPECT_FLOAT_EQ(contender.varianceCpuctScale, 1.5f);
    EXPECT_FLOAT_EQ(contender.enhancedChecksThreshold, 0.1f);
    EXPECT_TRUE(contender.enhancedChecksFirstVisit);
    EXPECT_FLOAT_EQ(contender.rootEpsilonGreedy, 0.02f);
    EXPECT_FLOAT_EQ(contender.forcedPlayoutsK, 2.0f);
    EXPECT_EQ(contender.forcedPlayoutsEdges, SearchParams::FORCED_PLAYOUTS_ALL);
    EXPECT_FLOAT_EQ(contender.drawContempt, 0.1f);
    EXPECT_FALSE(contender.enableMateProbe);
    EXPECT_EQ(contender.internalMateProbeMode, SearchParams::InternalMateProbeMode::BIAS);
    EXPECT_TRUE(contender.enableGumbelRootSearch);
    EXPECT_EQ(contender.rootGumbelPoolSize, 64);
    // The baseline set only its wait head (to its default).
    const SearchParams::RuntimeConfig baseline = config.searchConfigFor(false);
    EXPECT_FALSE(baseline.useWaitHead);
    EXPECT_EQ(baseline.varianceScaledCpuct, stock.varianceScaledCpuct);
    EXPECT_EQ(baseline.cpuctBase, stock.cpuctBase);
    EXPECT_EQ(config.baselineKnobs.describe(), "wait-head=false");

    // Not knobs, or out of range.
    SearchKnobs a, b;
    EXPECT_FALSE(parse_side_search_knob("--contender-nodes", "1", a, b));
    EXPECT_FALSE(parse_side_search_knob("--contender-cpuct-init", "1", a, b));  // the tool's own field
    EXPECT_FALSE(parse_side_search_knob("--wait-head", "true", a, b));
    EXPECT_THROW(parse_side_search_knob("--contender-enhanced-checks", "2", a, b), std::invalid_argument);
    EXPECT_THROW(parse_side_search_knob("--contender-wait-head", "maybe", a, b), std::invalid_argument);
    EXPECT_THROW(parse_side_search_knob("--contender-forced-playouts-edges", "some", a, b),
                 std::invalid_argument);
    SearchKnobs edgesOnly;
    edgesOnly.forcedPlayoutsEdges = SearchParams::FORCED_PLAYOUTS_ALL;
    EXPECT_THROW(edgesOnly.validate(), std::invalid_argument);
}

TEST(SearchKnobs, SelfplayScopeIsTheStrengthPlanSubset) {
    SearchKnobs knobs;
    EXPECT_TRUE(parse_selfplay_search_knob("--cpuct-init", "1.5", knobs));
    EXPECT_TRUE(parse_selfplay_search_knob("--fpu-reduction", "0.3", knobs));
    EXPECT_TRUE(parse_selfplay_search_knob("--policy-temperature", "1.2", knobs));
    EXPECT_TRUE(parse_selfplay_search_knob("--enhanced-checks-first-visit", "true", knobs));
    EXPECT_TRUE(parse_selfplay_search_knob("--variance-cpuct-scale", "0.5", knobs));
    // Self-play has its own options for these.
    EXPECT_FALSE(parse_selfplay_search_knob("--wait-head", "true", knobs));
    EXPECT_FALSE(parse_selfplay_search_knob("--forced-playouts-k", "2", knobs));
    EXPECT_FALSE(parse_selfplay_search_knob("--mate-probe", "true", knobs));
    SearchParams::RuntimeConfig config;
    knobs.apply(config);
    EXPECT_FLOAT_EQ(config.cpuctInit, 1.5f);
    EXPECT_FLOAT_EQ(config.fpuReduction, 0.3f);
    EXPECT_FLOAT_EQ(config.policyTemperature, 1.2f);
    EXPECT_TRUE(config.enhancedChecksFirstVisit);
    EXPECT_FLOAT_EQ(config.varianceCpuctScale, 0.5f);
}

// Probe networks (wait_plus, uniform) load in ONNX Runtime only; TensorRT refuses FP32 probes, as in test_wait_head.cc.
#if defined(HIVEMIND_BACKEND_ONNXRUNTIME)
// ---- self-play --record-prior end to end -------------------------------------

namespace {

class RecordPriorSelfPlay : public StrengthExtras {
protected:
    void SetUp() override {
        engine = std::make_unique<Engine>(0, 1);
        ASSERT_TRUE(engine->loadNetwork(data_file("uniform.onnx").string(), ""));
        root = std::filesystem::temp_directory_path()
            / ("hivemind_record_prior_sp_" + std::to_string(
                   std::chrono::steady_clock::now().time_since_epoch().count()));
    }
    void TearDown() override {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
    }
    SelfPlayConfig config(const std::string& name) const {
        SelfPlayConfig c;
        c.games = 1;
        c.nodes = 32;
        c.maxMacroPlies = 40;
        c.batchSize = 1;
        c.seed = 1000;
        c.outputDirectory = root / name / "games";
        c.distillOutputDirectory = root / name;
        c.writeTrainingChunks = false;
        c.resignThreshold = 0.0f;
        c.fairyStockfishMateNodes = 0;
        c.rootScans = false;
        c.clockModel = true;
        c.wave2.flagLoss = true;
        c.wave2.baseMix = {{20000, 1.0}};
        c.wave2.seatMoveTimes = true;
        return c;
    }
    std::vector<std::filesystem::path> chunks(const std::string& name) const {
        std::vector<std::filesystem::path> files;
        for (const auto& entry : std::filesystem::directory_iterator(root / name)) {
            if (entry.path().extension() == ".dst") files.push_back(entry.path());
        }
        std::sort(files.begin(), files.end());
        return files;
    }
    std::unique_ptr<Engine> engine;
    std::filesystem::path root;
};

}  // namespace

TEST_F(RecordPriorSelfPlay, RecordsCarryTheRootPriorPerPolicyEntry) {
    SelfPlayConfig off = config("off");
    SelfPlayConfig on = config("on");
    on.recordPrior = true;
    testing::internal::CaptureStdout();
    ASSERT_EQ(run_selfplay({engine.get()}, off), 0);
    ASSERT_EQ(run_selfplay({engine.get()}, on), 0);
    testing::internal::GetCapturedStdout();
    for (const auto& path : chunks("off")) {
        EXPECT_EQ(chunk_version(path), 2u) << path;
    }
    size_t withPrior = 0;
    for (const auto& path : chunks("on")) {
        EXPECT_EQ(chunk_version(path), 4u) << path;
        for (const distill::Record& record : distill::read_chunk(path)) {
            if (record.policy[0].empty() && record.policy[1].empty()) {
                EXPECT_FALSE(record.hasPrior);
                continue;
            }
            ASSERT_TRUE(record.hasPrior);
            ++withPrior;
            for (int board = 0; board < 2; ++board) {
                ASSERT_EQ(record.prior[board].size(), record.policy[board].size());
                if (record.prior[board].empty()) continue;
                float sum = 0.0f;
                for (uint16_t bits : record.prior[board]) sum += hm::half_bits_to_float(bits);
                // f16 per entry: a few parts in a thousand of rounding.
                EXPECT_NEAR(sum, 1.0f, 0.02f);
            }
        }
    }
    EXPECT_GT(withPrior, 0u);
    // --record-prior needs an HDST output.
    SelfPlayConfig bad = config("bad");
    bad.recordPrior = true;
    bad.distillOutputDirectory.clear();
    EXPECT_THROW(run_selfplay({engine.get()}, bad), std::invalid_argument);
}
#endif  // HIVEMIND_BACKEND_ONNXRUNTIME
