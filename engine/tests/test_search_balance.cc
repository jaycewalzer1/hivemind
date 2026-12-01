#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common/globals.h"
#include "common/utils.h"
#include "environment/board.h"
#include "nn/engine.h"
#include "search/agent.h"
#include "tools/distill_data.h"
#include "tools/reanalyse.h"
#include "tools/selfplay.h"
#include "tools/selfplay_forced.h"
#include "tools/selfplay_policy.h"

// docs/search_balance.md section 6: the playout cap (deep / fast searches in
// self-play), the state dump and `reanalyse`.

namespace {

TEST(PlayoutCap, OffLeavesTheBudgetAndNoiseAlone) {
    SelfPlayConfig config;
    EXPECT_FALSE(config.cap_active());
    for (size_t decision = 0; decision < 1000; ++decision) {
        const CapDecision cap = cap_decision(config, 1234, 7, decision, 790 + decision % 20);
        EXPECT_EQ(cap.targetNodes, 790 + decision % 20);
        EXPECT_EQ(cap.dirichletEpsilon, config.dirichletEpsilon);
        EXPECT_FALSE(cap.deep);
        EXPECT_FALSE(cap.masked);
        EXPECT_TRUE(cap.feedsResign);
    }
    // Setting the defaults explicitly keeps it off.
    config.fastNodes = config.nodes;
    config.deepMultiplier = 4;
    EXPECT_FALSE(config.cap_active());
}

TEST(PlayoutCap, DeepShareIsBinomialAndDeterministic) {
    SelfPlayConfig config;
    config.deepFraction = 0.125;
    config.deepMultiplier = 2;
    ASSERT_TRUE(config.cap_active());
    EXPECT_FALSE(config.fast_policy_masked());
    size_t deep = 0;
    const size_t games = 200;
    const size_t decisions = 150;
    for (size_t game = 0; game < games; ++game) {
        for (size_t decision = 0; decision < decisions; ++decision) {
            const CapDecision cap = cap_decision(config, 1000, game, decision, 800);
            const CapDecision again = cap_decision(config, 1000, game, decision, 800);
            EXPECT_EQ(cap.deep, again.deep);
            EXPECT_EQ(cap.targetNodes, cap.deep ? 1600u : 800u);
            // b = nodes: every search keeps its noise, policy and resign vote.
            EXPECT_EQ(cap.dirichletEpsilon, config.dirichletEpsilon);
            EXPECT_FALSE(cap.masked);
            EXPECT_TRUE(cap.feedsResign);
            deep += cap.deep ? 1 : 0;
        }
    }
    const double n = static_cast<double>(games * decisions);
    const double sigma = std::sqrt(n * 0.125 * 0.875);
    EXPECT_NEAR(static_cast<double>(deep), n * 0.125, 4.0 * sigma);
    // Another salt or seed draws other coins.
    SelfPlayConfig salted = config;
    salted.capSeedSalt = 99;
    size_t differ = 0;
    for (size_t decision = 0; decision < 2000; ++decision) {
        differ += cap_decision(config, 1000, 0, decision, 800).deep
            != cap_decision(salted, 1000, 0, decision, 800).deep ? 1 : 0;
    }
    EXPECT_GT(differ, 100u);
}

TEST(PlayoutCap, FastSearchesAreMaskedNoiselessAndDoNotResign) {
    SelfPlayConfig config;
    config.deepFraction = 0.25;
    config.deepMultiplier = 4;
    config.fastNodes = 200;
    ASSERT_TRUE(config.fast_policy_masked());
    bool sawDeep = false;
    bool sawFast = false;
    for (size_t decision = 0; decision < 200; ++decision) {
        const CapDecision cap = cap_decision(config, 5, 3, decision, 820);
        if (cap.deep) {
            sawDeep = true;
            EXPECT_EQ(cap.targetNodes, 3280u);
            EXPECT_EQ(cap.dirichletEpsilon, config.dirichletEpsilon);
            EXPECT_FALSE(cap.masked);
            EXPECT_TRUE(cap.feedsResign);
        } else {
            sawFast = true;
            EXPECT_EQ(cap.targetNodes, 205u);  // the base's jitter carries over
            EXPECT_EQ(cap.dirichletEpsilon, 0.0f);
            EXPECT_TRUE(cap.masked);
            EXPECT_FALSE(cap.feedsResign);
        }
    }
    EXPECT_TRUE(sawDeep && sawFast);
    // Probe mode: full-budget fast searches, policy masked by request, no
    // noise on deep searches.
    SelfPlayConfig probe;
    probe.deepFraction = 0.125;
    probe.deepMultiplier = 16;
    probe.fastPolicyMask = 1;
    probe.deepDirichlet = false;
    ASSERT_TRUE(probe.cap_active());
    for (size_t decision = 0; decision < 200; ++decision) {
        const CapDecision cap = cap_decision(probe, 5, 3, decision, 800);
        EXPECT_EQ(cap.masked, !cap.deep);
        EXPECT_EQ(cap.dirichletEpsilon, cap.deep ? 0.0f : probe.dirichletEpsilon);
        EXPECT_TRUE(cap.feedsResign);
    }
}

TEST(PlayoutCap, RecordsWithoutPolicyRoundTrip) {
    const auto path = std::filesystem::temp_directory_path()
        / ("hivemind_cap_chunk_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()) + ".dst");
    std::vector<distill::Record> records(3);
    records[0].policy[0] = {{3, 0x3C00}};
    records[0].value = 0.25f;
    records[1].value = -0.5f;  // masked: no policy on either board
    records[1].wdl = {1.0f, 0.0f, 0.0f};
    records[2].policy[1] = {{7, 0x3800}, {9, 0x3800}};
    distill::write_chunk(path, records);
    const std::vector<distill::Record> read = distill::read_chunk(path);
    std::filesystem::remove(path);
    ASSERT_EQ(read.size(), 3u);
    EXPECT_EQ(read[0].policy[0].size(), 1u);
    EXPECT_TRUE(read[1].policy[0].empty());
    EXPECT_TRUE(read[1].policy[1].empty());
    EXPECT_EQ(read[1].value, -0.5f);
    EXPECT_EQ(read[1].wdl[0], 1.0f);
    EXPECT_EQ(read[2].policy[1].size(), 2u);
}

// Strength plan rank 9: forced playouts and policy target pruning.

TEST(ForcedPlayouts, OffByDefaultAndValidated) {
    ForcedPlayouts forced;
    EXPECT_FALSE(forced.active());
    EXPECT_FALSE(forced.pruning_on());
    SearchParams::RuntimeConfig search;
    forced.apply(search);
    EXPECT_EQ(search.forcedPlayoutsK, 0.0f);
    EXPECT_EQ(search.forcedPlayoutsEdges, SearchParams::FORCED_PLAYOUTS_PASS_DROP);
    EXPECT_NO_THROW(forced.validate());
    EXPECT_EQ(SelfPlayConfig{}.forced.k, 0.0f);
    EXPECT_EQ(ReanalyseConfig{}.forced.k, 0.0f);

    ASSERT_TRUE(forced.parse("--forced-playouts-k", "2"));
    EXPECT_TRUE(forced.active());
    EXPECT_TRUE(forced.pruning_on());  // follows k unless set
    ASSERT_TRUE(forced.parse("--policy-target-pruning", "false"));
    EXPECT_FALSE(forced.pruning_on());
    ASSERT_TRUE(forced.parse("--forced-playouts-edges", "all"));
    forced.apply(search);
    EXPECT_EQ(search.forcedPlayoutsK, 2.0f);
    EXPECT_EQ(search.forcedPlayoutsEdges, SearchParams::FORCED_PLAYOUTS_ALL);
    EXPECT_NO_THROW(forced.validate());
    EXPECT_FALSE(forced.parse("--nodes", "8"));
    EXPECT_THROW(forced.parse("--forced-playouts-edges", "drops"), std::invalid_argument);
    EXPECT_THROW(forced.parse("--policy-target-pruning", "maybe"), std::invalid_argument);

    ForcedPlayouts pruneAlone;
    pruneAlone.pruning = 1;
    EXPECT_THROW(pruneAlone.validate(), std::invalid_argument);
    ForcedPlayouts edgesAlone;
    edgesAlone.edges = SearchParams::FORCED_PLAYOUTS_ALL;
    EXPECT_THROW(edgesAlone.validate(), std::invalid_argument);
    ForcedPlayouts negative;
    negative.k = -1.0f;
    EXPECT_THROW(negative.validate(), std::invalid_argument);
}

RootEdgeStats forced_edge(int visits, float q, float prior, bool scope,
                          NodeType type = NodeType::UNSOLVED) {
    RootEdgeStats edge;
    edge.visits = visits;
    edge.q = q;
    edge.prior = prior;
    edge.forcedScope = scope;
    edge.childType = type;
    return edge;
}

TEST(ForcedPlayouts, PolicyTargetPruningFollowsKataGo) {
    const float k = 2.0f;
    const float init = SearchParams::CPUCT_INIT;
    const float base = SearchParams::CPUCT_BASE;
    std::vector<RootEdgeStats> edges = {
        forced_edge(300, 0.10f, 0.40f, false),  // c*
        forced_edge(40, -0.30f, 0.05f, true),   // a forced drop that turned out bad
        forced_edge(40, -0.30f, 0.05f, false),  // the same edge out of scope
        forced_edge(2, -0.50f, 0.01f, true),    // reduced to <= 1: pruned
        forced_edge(30, -0.30f, 0.05f, true, NodeType::LOSS),  // solved: kept
        forced_edge(0, 0.0f, 0.20f, true),      // unvisited: stays 0
    };
    uint64_t rootVisits = 0;
    for (const RootEdgeStats& edge : edges) {
        rootVisits += static_cast<uint64_t>(edge.visits);
    }
    const std::vector<RootEdgeStats> pruned = prune_policy_target(edges, k, init, base, rootVisits);
    ASSERT_EQ(pruned.size(), edges.size());
    EXPECT_EQ(pruned[0].visits, 300);
    EXPECT_EQ(pruned[2].visits, 40);
    EXPECT_EQ(pruned[3].visits, 0);
    EXPECT_EQ(pruned[4].visits, 30);
    EXPECT_EQ(pruned[5].visits, 0);
    // Edge 1 loses floor(sqrt(k P N)) visits, unless its PUCT would reach c*'s.
    const float n = static_cast<float>(rootVisits);
    const float explore = SearchParams::get_cpuct(n, init, base) * std::sqrt(n);
    const float bestPuct = 0.10f + explore * 0.40f / 301.0f;
    const int forced = static_cast<int>(std::floor(std::sqrt(k * 0.05f * n)));
    const int floorVisits = static_cast<int>(std::floor(explore * 0.05f / (bestPuct + 0.30f) - 1.0f)) + 1;
    EXPECT_EQ(pruned[1].visits, std::max(40 - forced, floorVisits));
    EXPECT_LT(pruned[1].visits, 40);
    EXPECT_LT(-0.30f + explore * 0.05f / (1.0f + pruned[1].visits), bestPuct);
    // An edge whose PUCT already beats c*'s keeps every visit.
    std::vector<RootEdgeStats> close = {forced_edge(100, 0.0f, 0.10f, false),
                                        forced_edge(90, 0.05f, 0.60f, true)};
    EXPECT_EQ(prune_policy_target(close, k, init, base, 190)[1].visits, 90);
    // k = 0 and a single edge are the identity.
    EXPECT_EQ(prune_policy_target(edges, 0.0f, init, base, rootVisits)[1].visits, 40);
    EXPECT_EQ(prune_policy_target({edges[1]}, k, init, base, 40)[0].visits, 40);
}

TEST(ForcedPlayouts, QValueRatioIsTheOnlyAcceptedValue) {
    // main refuses any other --q-value-ratio: the flag was never read.
    EXPECT_EQ(SelfPlayConfig{}.qValueRatio, Q_VALUE_RATIO_UNUSED);
}

#if defined(HIVEMIND_BACKEND_ONNXRUNTIME)

std::string read_file(const std::filesystem::path& path) {
    std::ifstream stream(path);
    std::stringstream text;
    text << stream.rdbuf();
    return text.str();
}

uint64_t json_count(const std::string& text, const std::string& key) {
    const size_t at = text.find("\"" + key + "\": ");
    return at == std::string::npos ? UINT64_MAX : std::stoull(text.substr(at + key.size() + 4));
}

std::vector<distill::Record> read_dir(const std::filesystem::path& directory, const std::string& prefix) {
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        const std::string name = entry.path().filename().string();
        if (name.starts_with(prefix) && name.ends_with(".dst")) {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    std::vector<distill::Record> records;
    for (const auto& file : files) {
        for (distill::Record& record : distill::read_chunk(file)) {
            records.push_back(std::move(record));
        }
    }
    return records;
}

class SearchBalanceSelfPlay : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        init_fairy_stockfish();
        init_policy_index();
    }

    void SetUp() override {
        engine = std::make_unique<Engine>(0, 1);
        const auto model = std::filesystem::path(__FILE__).parent_path() / "data" / "uniform.onnx";
        ASSERT_TRUE(engine->loadNetwork(model.string(), ""));
        root = std::filesystem::temp_directory_path()
            / ("hivemind_search_balance_" + std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
    }

    void TearDown() override {
        std::error_code ignored;
        std::filesystem::remove_all(root, ignored);
    }

    // Seat-clock games as the RL loop plays them (wave 2, hybrid gate), small.
    SelfPlayConfig config(const std::string& name, size_t games) const {
        SelfPlayConfig c;
        c.games = games;
        c.nodes = 32;
        c.maxMacroPlies = 120;
        c.batchSize = 1;
        c.seed = 1000;
        c.outputDirectory = root / name / "games";
        c.distillOutputDirectory = root / name;
        c.writeTrainingChunks = false;
        c.resignThreshold = 0.0f;
        c.fairyStockfishMateNodes = 0;
        c.rootScans = false;  // the time-budgeted root scans are not reproducible
        c.clockModel = true;
        Wave2GameOptions& w = c.wave2;
        w.flagLoss = true;
        w.instantTransfer = false;
        w.baseMix = {{20000, 1.0}};
        w.seatMoveTimes = true;
        w.hybrid.mode = HybridMode::GATE;
        return c;
    }

    std::unique_ptr<Engine> engine;
    std::filesystem::path root;
};

TEST_F(SearchBalanceSelfPlay, CappedRunCountsMatchItsRecords) {
    SelfPlayConfig c = config("capped", 3);
    c.deepFraction = 0.25;
    c.deepMultiplier = 2;
    c.fastNodes = 16;
    testing::internal::CaptureStdout();
    ASSERT_EQ(run_selfplay({engine.get()}, c), 0);
    const std::string out = testing::internal::GetCapturedStdout();
    const std::vector<distill::Record> records = read_dir(root / "capped", "search_");
    ASSERT_FALSE(records.empty());
    uint64_t masked = 0;
    for (const distill::Record& record : records) {
        masked += record.policy[0].empty() && record.policy[1].empty() ? 1 : 0;
    }
    const std::string counts = read_file(root / "capped" / "cap_counts.json");
    EXPECT_EQ(json_count(counts, "records"), records.size());
    EXPECT_EQ(json_count(counts, "masked"), masked);
    EXPECT_EQ(json_count(counts, "deep") + json_count(counts, "masked"), records.size());
    EXPECT_GT(json_count(counts, "deep"), 0u);
    EXPECT_GT(masked, 0u);
    // One seat row per record, game lines intact for the label parsers.
    const std::string rows = read_file(root / "capped" / "games" / "seat_clocks.tsv");
    EXPECT_EQ(static_cast<size_t>(std::count(rows.begin(), rows.end(), '\n')) - 1, records.size());
    EXPECT_NE(out.find("selfplay cap game 1 records "), std::string::npos) << out;
    EXPECT_NE(out.find("selfplay cap: "), std::string::npos);
    EXPECT_NE(out.find("selfplay complete 3 games"), std::string::npos);
}

TEST_F(SearchBalanceSelfPlay, StateDumpDoesNotChangeTheRunAndReanalyseReproducesIt) {
    SelfPlayConfig plain = config("plain", 2);
    SelfPlayConfig dumped = config("dumped", 2);
    dumped.recordStateOutput = root / "dumped" / "games" / "states.jsonl";
    testing::internal::CaptureStdout();
    ASSERT_EQ(run_selfplay({engine.get()}, plain), 0);
    ASSERT_EQ(run_selfplay({engine.get()}, dumped), 0);
    testing::internal::GetCapturedStdout();
    const std::vector<distill::Record> a = read_dir(root / "plain", "search_");
    const std::vector<distill::Record> b = read_dir(root / "dumped", "search_");
    ASSERT_FALSE(a.empty());
    ASSERT_FALSE(b.empty());
    EXPECT_FALSE(std::filesystem::exists(root / "plain" / "cap_counts.json"));
    // With several search workers per engine a search is not reproducible
    // (worker interleaving decides the visits; measured 2026-12-01 on the
    // 4-worker build: two runs of one config gave 126 vs 128 and 130 vs 128
    // records, or the same count with other positions), so two runs can only
    // be compared on a one-worker build. There the dump must change nothing
    // and is itself a function of the seed. The reanalysis below needs only
    // the dumped run, so it is checked on every build.
    if (SearchParams::NUM_SEARCH_THREADS == 1) {
        ASSERT_EQ(a.size(), b.size());
        // The dump is a side output only: same records, PGN and seat clocks.
        for (size_t index = 0; index < a.size(); ++index) {
            EXPECT_EQ(a[index].planeBits, b[index].planeBits);
            EXPECT_EQ(a[index].value, b[index].value);
        }
        EXPECT_EQ(read_file(root / "plain" / "games" / "games.pgn"),
                  read_file(root / "dumped" / "games" / "games.pgn"));
        // The dump itself is a function of the seed (TimeState padding zeroed).
        SelfPlayConfig again = config("again", 2);
        again.recordStateOutput = root / "again.jsonl";
        testing::internal::CaptureStdout();
        ASSERT_EQ(run_selfplay({engine.get()}, again), 0);
        testing::internal::GetCapturedStdout();
        EXPECT_EQ(read_file(dumped.recordStateOutput), read_file(again.recordStateOutput));
    }

    ReanalyseConfig re;
    re.statesFile = dumped.recordStateOutput;
    re.outputDirectory = root / "reanalysed";
    re.replayNoise = true;
    re.nodes = 0;  // the recorded budgets
    re.wave2 = dumped.wave2;
    re.rootScans = false;
    for (const auto& entry : std::filesystem::directory_iterator(root / "dumped")) {
        if (entry.path().extension() == ".dst") {
            re.sourceFiles.push_back(entry.path());
        }
    }
    std::sort(re.sourceFiles.begin(), re.sourceFiles.end());
    testing::internal::CaptureStdout();
    ASSERT_EQ(run_reanalyse({engine.get()}, re), 0);  // throws on any plane mismatch
    testing::internal::GetCapturedStdout();
    const std::string summary = read_file(root / "reanalysed" / "reanalyse.json");
    EXPECT_EQ(json_count(summary, "reanalysed"), b.size());
    EXPECT_EQ(json_count(summary, "planes_equal"), b.size());
    if (SearchParams::NUM_SEARCH_THREADS == 1) {
        // Fidelity gate: >= 99% of records reproduce policy and value exactly
        // (a re-search is no more reproducible than the run with several workers).
        EXPECT_GE(json_count(summary, "policy_and_value_equal") * 100, b.size() * 99) << summary;
    }
    const std::vector<distill::Record> r = read_dir(root / "reanalysed", "reanalyse_");
    ASSERT_EQ(r.size(), b.size());
    for (size_t index = 0; index < r.size(); ++index) {
        EXPECT_EQ(r[index].outcome, b[index].outcome);
        EXPECT_EQ(r[index].wdl, b[index].wdl);
        EXPECT_EQ(r[index].movesLeft, b[index].movesLeft);
        EXPECT_EQ(r[index].ply, b[index].ply);
    }
}

TEST_F(SearchBalanceSelfPlay, ReanalyseAtDeeperBudgetSelectsAShare) {
    SelfPlayConfig c = config("source", 2);
    c.recordStateOutput = root / "source.jsonl";
    testing::internal::CaptureStdout();
    ASSERT_EQ(run_selfplay({engine.get()}, c), 0);
    ReanalyseConfig re;
    re.statesFile = c.recordStateOutput;
    re.outputDirectory = root / "deep";
    re.nodes = 128;
    re.select = 0.5;
    re.wave2 = c.wave2;
    re.rootScans = false;
    ASSERT_EQ(run_reanalyse({engine.get()}, re), 0);
    testing::internal::GetCapturedStdout();
    const std::string summary = read_file(root / "deep" / "reanalyse.json");
    const uint64_t all = json_count(summary, "records");
    const uint64_t chosen = json_count(summary, "reanalysed");
    EXPECT_GT(chosen, 0u);
    EXPECT_LT(chosen, all);
    // The deeper budget: about 4x the 32-node searches' visits.
    EXPECT_GT(json_count(summary, "visits"), chosen * 64);
    const std::string index = read_file(root / "deep" / "reanalysed.tsv");
    EXPECT_EQ(static_cast<uint64_t>(std::count(index.begin(), index.end(), '\n')) - 1, chosen);
    // Every reanalysed record carries a policy for the boards on turn.
    for (const distill::Record& record : read_dir(root / "deep", "reanalyse_")) {
        EXPECT_FALSE(record.policy[0].empty() && record.policy[1].empty());
    }
}

// Strength plan rank 2: reanalyse fidelity under real bughouse rules
// (docs/real_rules.md; wave2.REAL_RULES): durative tree, no sit gate, sit
// plane always, no sit-off adjudication, flag loss, drop-blockable checks
// never mate, no fifty-move draw. The clock (TimeState, with its durative
// config and sitPlaneAlways_) comes back from the dumped bytes; the two board
// rules come from the wave 2 options reanalyse is given, which must be the
// run's (the state file does not record them).
bool same_policy_record(const distill::Record& a, const distill::Record& b) {
    for (int board = 0; board < 2; ++board) {
        if (a.policy[board].size() != b.policy[board].size()) {
            return false;
        }
        for (size_t index = 0; index < a.policy[board].size(); ++index) {
            if (a.policy[board][index].index != b.policy[board][index].index
                || a.policy[board][index].probability != b.policy[board][index].probability) {
                return false;
            }
        }
    }
    return true;
}

SelfPlayConfig real_rules(SelfPlayConfig c) {
    Wave2GameOptions& w = c.wave2;
    w.hybrid.mode = HybridMode::OFF;  // the hybrid needs the v3 tree
    w.durativeTree = true;
    w.sitGate = false;
    w.sitPlaneAlways = true;
    w.sitoffMs = 0;
    w.flagLoss = true;
    w.blockableCheckNotMate = true;
    w.fiftyMoveDraw = false;
    w.validate();
    return c;
}

void expect_reanalysis_reproduces(const std::filesystem::path& root, const SelfPlayConfig& source,
                                  const std::string& name, Engine& engine) {
    const std::vector<distill::Record> b = read_dir(source.distillOutputDirectory, "search_");
    ASSERT_FALSE(b.empty());
    ReanalyseConfig re;
    re.statesFile = source.recordStateOutput;
    re.outputDirectory = root / name;
    re.replayNoise = true;
    re.nodes = 0;
    re.wave2 = source.wave2;
    re.forced = source.forced;
    re.rootScans = false;
    for (const auto& entry : std::filesystem::directory_iterator(source.distillOutputDirectory)) {
        if (entry.path().extension() == ".dst") {
            re.sourceFiles.push_back(entry.path());
        }
    }
    std::sort(re.sourceFiles.begin(), re.sourceFiles.end());
    testing::internal::CaptureStdout();
    ASSERT_EQ(run_reanalyse({&engine}, re), 0);  // throws on any plane mismatch
    testing::internal::GetCapturedStdout();
    const std::string summary = read_file(root / name / "reanalyse.json");
    EXPECT_EQ(json_count(summary, "reanalysed"), b.size());
    EXPECT_EQ(json_count(summary, "planes_equal"), b.size());
    if (SearchParams::NUM_SEARCH_THREADS == 1) {
        // The same root: every record's policy and value, not only 99%. With
        // several search workers neither run is reproducible (the selfplay
        // agents use them all), so only the restored root (planes, above) is
        // checked there.
        EXPECT_EQ(json_count(summary, "policy_and_value_equal"), b.size()) << summary;
    }
}

TEST_F(SearchBalanceSelfPlay, RealRulesRecordReanalysesToTheSameRoot) {
    SelfPlayConfig c = real_rules(config("real", 2));
    c.recordStateOutput = root / "real.jsonl";
    testing::internal::CaptureStdout();
    ASSERT_EQ(run_selfplay({engine.get()}, c), 0);
    testing::internal::GetCapturedStdout();
    expect_reanalysis_reproduces(root, c, "real_reanalysed", *engine);
}

TEST_F(SearchBalanceSelfPlay, ForcedPlayoutRunReanalysesToTheSameRootAndPrunes) {
    SelfPlayConfig c = real_rules(config("forced", 2));
    c.forced.k = 16.0f;
    c.forced.edges = SearchParams::FORCED_PLAYOUTS_ALL;
    c.recordStateOutput = root / "forced.jsonl";
    SelfPlayConfig unpruned = c;
    unpruned.forced.pruning = 0;
    unpruned.outputDirectory = root / "unpruned" / "games";
    unpruned.distillOutputDirectory = root / "unpruned";
    unpruned.recordStateOutput = root / "unpruned.jsonl";
    SelfPlayConfig plain = real_rules(config("plain", 2));
    testing::internal::CaptureStdout();
    ASSERT_EQ(run_selfplay({engine.get()}, c), 0);
    ASSERT_EQ(run_selfplay({engine.get()}, unpruned), 0);
    ASSERT_EQ(run_selfplay({engine.get()}, plain), 0);
    testing::internal::GetCapturedStdout();
    expect_reanalysis_reproduces(root, c, "forced_reanalysed", *engine);
    expect_reanalysis_reproduces(root, unpruned, "unpruned_reanalysed", *engine);
    // Pruning changes only the targets and the move draw: the first record
    // has the same root as unpruned's. Forced playouts change the searches.
    const std::vector<distill::Record> pruned = read_dir(root / "forced", "search_");
    const std::vector<distill::Record> raw = read_dir(root / "unpruned", "search_");
    const std::vector<distill::Record> stock = read_dir(root / "plain", "search_");
    ASSERT_FALSE(stock.empty());
    bool anyDiffers = raw.size() != stock.size();
    for (size_t index = 0; !anyDiffers && index < raw.size(); ++index) {
        anyDiffers = !same_policy_record(raw[index], stock[index]);
    }
    EXPECT_TRUE(anyDiffers);
    ASSERT_FALSE(pruned.empty());
    ASSERT_FALSE(raw.empty());
    EXPECT_EQ(pruned[0].planeBits, raw[0].planeBits);
    if (SearchParams::NUM_SEARCH_THREADS != 1) {
        return;  // the two first searches are the same search only on one worker
    }
    EXPECT_EQ(pruned[0].value, raw[0].value);
    size_t prunedEntries = 0;
    size_t rawEntries = 0;
    for (int board = 0; board < 2; ++board) {
        for (const distill::PolicyEntry& entry : pruned[0].policy[board]) {
            prunedEntries += entry.probability != 0 ? 1 : 0;
        }
        for (const distill::PolicyEntry& entry : raw[0].policy[board]) {
            rawEntries += entry.probability != 0 ? 1 : 0;
        }
    }
    EXPECT_LE(prunedEntries, rawEntries);
}

class ForcedPlayoutSearch : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        init_fairy_stockfish();
        init_policy_index();
    }

    void SetUp() override {
        engine = std::make_unique<Engine>(0, 1);
        const auto model = std::filesystem::path(__FILE__).parent_path() / "data" / "uniform.onnx";
        ASSERT_TRUE(engine->loadNetwork(model.string(), ""));
    }

    std::vector<RootEdgeStats> search(Board board, float k, uint8_t scope, size_t nodes = 300) {
        Agent agent(1);
        SearchOptions options;
        options.targetNodes = nodes;
        options.verbose = false;
        options.enablePonder = false;
        options.retainForReuse = false;
        options.search.enableMateProbe = false;
        options.search.enableRootMateSearch = false;
        options.search.certifySelectedMove = false;
        options.search.enableGumbelRootSearch = false;
        options.search.forcedPlayoutsK = k;
        options.search.forcedPlayoutsEdges = scope;
        // Root noise: the uniform network's priors would all be equal, and
        // then PUCT alone already gives every child the same visits.
        options.search.rootDirichletAlpha = 0.3f;
        options.search.rootDirichletEpsilon = 0.25f;
        options.search.rootNoiseSeed = 12345;
        agent.run_search(board, {engine.get()}, Stockfish::WHITE, false, options);
        return agent.root_edge_stats();
    }

    static std::vector<int> visits(const std::vector<RootEdgeStats>& edges) {
        std::vector<int> out;
        for (const RootEdgeStats& edge : edges) {
            out.push_back(edge.visits);
        }
        return out;
    }

    /**
     * Sum over the in-scope edges of @p forced of how far @p run's visits of
     * the same action fall below sqrt(k P N) (P from @p forced: the root
     * noise is the same in both runs). An edge widening opened late can
     * still lag, so the test compares runs rather than bounding each edge.
     */
    static double shortfall(const std::vector<RootEdgeStats>& run,
                            const std::vector<RootEdgeStats>& forced, float k) {
        int total = 0;
        for (const RootEdgeStats& edge : run) {
            total += edge.visits;
        }
        double sum = 0.0;
        for (const RootEdgeStats& scoped : forced) {
            if (!scoped.forcedScope || scoped.childType != NodeType::UNSOLVED) {
                continue;
            }
            int visits = 0;
            for (const RootEdgeStats& edge : run) {
                visits = edge.action.same_moves(scoped.action) ? edge.visits : visits;
            }
            sum += std::max(0.0, static_cast<double>(SearchParams::forced_playouts(
                                     k, scoped.prior, static_cast<float>(total))) - visits);
        }
        return sum;
    }

    void expect_forced(Board board, const std::vector<RootEdgeStats>& edges, float k, size_t nodes) {
        const std::vector<RootEdgeStats> stock = search(board, 0.0f, SearchParams::FORCED_PLAYOUTS_PASS_DROP, nodes);
        const double forcedShort = shortfall(edges, edges, k);
        const double stockShort = shortfall(stock, edges, k);
        EXPECT_LT(forcedShort, stockShort);
        EXPECT_NE(visits(edges), visits(stock));
    }

    std::unique_ptr<Engine> engine;
};

TEST_F(ForcedPlayoutSearch, NoEdgeInScopeLeavesTheSearchAlone) {
    // The start: no pocket, no wait (no time advantage), so no edge in the
    // pass-drop scope and the search is the stock one, visit for visit.
    Board board;
    const std::vector<RootEdgeStats> stock = search(board, 0.0f, SearchParams::FORCED_PLAYOUTS_PASS_DROP);
    const std::vector<RootEdgeStats> forced = search(board, 4.0f, SearchParams::FORCED_PLAYOUTS_PASS_DROP);
    ASSERT_FALSE(stock.empty());
    EXPECT_EQ(visits(stock), visits(forced));
    for (const RootEdgeStats& edge : forced) {
        EXPECT_FALSE(edge.forcedScope);
        EXPECT_GT(edge.prior, 0.0f);
    }
    for (const RootEdgeStats& edge : stock) {
        EXPECT_EQ(edge.prior, 0.0f);  // only filled with forced playouts on
        EXPECT_FALSE(edge.forcedScope);
    }
}

TEST_F(ForcedPlayoutSearch, DropEdgesAreInScopeAndForced) {
    Board board;
    board.set_fen(BOARD_A, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[NNn] w KQkq - 0 1");
    board.set_fen(BOARD_B, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1");
    const float k = 16.0f;
    const std::vector<RootEdgeStats> edges = search(board, k, SearchParams::FORCED_PLAYOUTS_PASS_DROP, 400);
    size_t drops = 0;
    size_t quiet = 0;
    for (const RootEdgeStats& edge : edges) {
        const bool drop = edge.action.moveA != Stockfish::MOVE_NONE
            && Stockfish::type_of(edge.action.moveA) == Stockfish::DROP;
        EXPECT_EQ(edge.forcedScope, drop);
        (drop ? drops : quiet) += 1;
    }
    EXPECT_GT(drops, 0u);
    EXPECT_GT(quiet, 0u);
    expect_forced(board, edges, k, 400);
}

TEST_F(ForcedPlayoutSearch, AllScopeForcesEveryExpandedEdge) {
    Board board;
    const float k = 16.0f;
    const std::vector<RootEdgeStats> edges = search(board, k, SearchParams::FORCED_PLAYOUTS_ALL, 400);
    ASSERT_FALSE(edges.empty());
    for (const RootEdgeStats& edge : edges) {
        EXPECT_TRUE(edge.forcedScope);
    }
    expect_forced(board, edges, k, 400);
}

#endif

}  // namespace
