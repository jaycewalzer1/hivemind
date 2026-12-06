#include <gtest/gtest.h>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "common/globals.h"
#include "common/utils.h"
#include "environment/board.h"
#include "environment/planes.h"
#include "environment/time_state.h"
#include "interface/uci.h"
#include "nn/engine.h"
#include "search/agent.h"
#include "tools/seat_clock_game.h"
#include "tools/selfplay.h"

namespace {

std::filesystem::path v9_data_file(const char* name) {
    return std::filesystem::path(__FILE__).parent_path() / "data" / name;
}

class V9FeaturesTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        init_fairy_stockfish();
        init_policy_index();
    }
};

}  // namespace

TEST_F(V9FeaturesTest, RealJointClockAllowsSittingBehindAndResolvesMutualPassByLowerClock) {
    static_assert(std::is_trivially_copyable_v<TimeState>);

    DurativeConfig cfg;
    cfg.wideInputs = true;
    cfg.flagLoss = true;
    cfg.rootMoveTimeMs = 500;
    // White team: Aw (Board A white, 12s) + Bb (Board B black, off-turn 30s).
    // Black team: Ab (Board A black, off-turn 30s) + Bw (Board B white, 20s).
    // Both boards have WHITE to move: Aw=12000ms vs Bw=20000ms -> White team has lower on-turn clock!
    cfg.seatClocksMs = {12000, 30000, 20000, 30000};
    cfg.seatPaceMs = {500, 500, 500, 500};

    const TimeState base = TimeState::clocked(Stockfish::WHITE, -4000, 500, 500)
                               .with_sit_gate(false)
                               .with_sit_plane_always(true);
    const TimeState t0 =
        TimeState::real_joint(base, Stockfish::WHITE, Stockfish::WHITE, Stockfish::WHITE, cfg);

    EXPECT_TRUE(t0.is_real_joint());
    EXPECT_FALSE(t0.is_durative());
    EXPECT_TRUE(t0.wide_timing());
    // Real rules: sitting is legal even when behind on clock.
    EXPECT_TRUE(t0.can_sit(Stockfish::WHITE));
    EXPECT_TRUE(t0.can_sit(Stockfish::BLACK));
    EXPECT_EQ(t0.outcome(), TimeState::Outcome::NONE);

    // Ply 1: White passes on Board A (movedA=false, movedB=false).
    const TimeState t1 = t0.after_real_joint(Stockfish::WHITE, /*movedA=*/false, /*movedB=*/false);
    EXPECT_EQ(t1.outcome(), TimeState::Outcome::NONE);

    // Ply 2: Black also passes on Board B -> mutual pass! Lower on-turn clock (Aw=12000 < Bw=20000) flags first,
    // so WHITE flags and BLACK_TEAM_WINS.
    const TimeState t2 = t1.after_real_joint(Stockfish::BLACK, /*movedA=*/false, /*movedB=*/false);
    EXPECT_EQ(t2.outcome(), TimeState::Outcome::BLACK_TEAM_WINS);
    EXPECT_EQ(t2.outcome_for(Stockfish::BLACK), 1);
    EXPECT_EQ(t2.outcome_for(Stockfish::WHITE), -1);

    // If Black moves on Board B instead of passing, consecutive mutual-pass counter resets and Bw pays pace.
    const TimeState tMoved = t1.after_real_joint(
        Stockfish::BLACK, /*movedA=*/false, /*movedB=*/true,
        Stockfish::NO_PIECE_TYPE, Stockfish::KNIGHT);
    EXPECT_EQ(tMoved.outcome(), TimeState::Outcome::NONE);
    EXPECT_LT(tMoved.seat_clock_ms(TimeState::SEAT_BW), 20000);
}

TEST_F(V9FeaturesTest, UciAdvertisesAndAppliesV9Options) {
    UCI uci;
    testing::internal::CaptureStdout();
    uci.send_uci_response();
    const std::string listing = testing::internal::GetCapturedStdout();
    EXPECT_NE(listing.find("option name SmartPruningPermille type spin default 0 min 0 max 5000"),
              std::string::npos);
    EXPECT_NE(listing.find("option name RealJointTree type check default false"), std::string::npos);
    EXPECT_NE(listing.find("option name CollapseWaitNodes type check default false"), std::string::npos);

    for (const char* cmd : {"name SmartPruningPermille value 1330",
                            "name RealJointTree value true",
                            "name CollapseWaitNodes value true"}) {
        std::istringstream ss(cmd);
        testing::internal::CaptureStdout();
        uci.setoption(ss);
        const std::string out = testing::internal::GetCapturedStdout();
        EXPECT_NE(out.find("info string "), std::string::npos);
    }
}

#if defined(HIVEMIND_BACKEND_ONNXRUNTIME)
TEST_F(V9FeaturesTest, RealJointAndCollapsedDurativeSearchesCompleteOnWideNetwork) {
    Engine wideEngine(0, 1);
    ASSERT_TRUE(wideEngine.loadNetwork(v9_data_file("wide_probe.onnx").string(), ""));

    DurativeConfig cfg;
    cfg.wideInputs = true;
    cfg.flagLoss = true;
    cfg.rootMoveTimeMs = 400;
    cfg.seatClocksMs = {50000, 60000, 60000, 50000};
    cfg.seatPaceMs = {400, 400, 400, 400};

    // 1. RealJointTree search while behind on clock: root must still include pass candidate.
    {
        Board board;
        Agent agent(1);
        SearchOptions opts;
        opts.targetNodes = 96;
        opts.enablePonder = false;
        opts.verbose = false;
        opts.search.enableMateProbe = false;
        opts.search.enableRootMateSearch = false;
        const TimeState base = TimeState::clocked(Stockfish::WHITE, -10000, 400, 400)
                                   .with_sit_gate(false)
                                   .with_sit_plane_always(true);
        opts.clock = TimeState::real_joint(base, Stockfish::WHITE, Stockfish::WHITE, Stockfish::WHITE, cfg);
        agent.run_search(board, {&wideEngine}, Stockfish::WHITE, false, opts);
        const auto edges = agent.root_edge_stats();
        ASSERT_FALSE(edges.empty());
        bool hasPass = false;
        for (const auto& e : edges) {
            if (e.action.moveA == Stockfish::MOVE_NONE && e.action.moveB == Stockfish::MOVE_NONE) {
                hasPass = true;
            }
        }
        EXPECT_TRUE(hasPass);
    }

    // 2. CollapseWaitNodes durative search: completes cleanly with inline forced-wait expansion.
    {
        Board board;
        Agent agent(1);
        SearchOptions opts;
        opts.targetNodes = 96;
        opts.enablePonder = false;
        opts.verbose = false;
        opts.search.enableMateProbe = false;
        opts.search.enableRootMateSearch = false;
        DurativeConfig durCfg = cfg;
        durCfg.collapseWaitNodes = true;
        durCfg.ownPaceBelowRoot = true;
        const TimeState base = TimeState::clocked(Stockfish::WHITE, 0, 400, 400)
                                   .with_sit_gate(false)
                                   .with_sit_plane_always(true);
        opts.clock = TimeState::durative(base, Stockfish::WHITE, Stockfish::WHITE, Stockfish::WHITE, durCfg);
        const JointActionCandidate best =
            agent.run_search(board, {&wideEngine}, Stockfish::WHITE, false, opts);
        EXPECT_FALSE(agent.root_edge_stats().empty());
        (void)best;
    }
}

TEST_F(V9FeaturesTest, SmartPruningStopsEarlyOnObviousBestMoveWhenEnabled) {
    // wait_plus.onnx gives pass a +3.0 logit advantage when useWaitHead=true, so one root action
    // quickly accumulates far more visits than every alternative.
    Engine engine(0, 1);
    ASSERT_TRUE(engine.loadNetwork(v9_data_file("wait_plus.onnx").string(), ""));

    auto run_with_pruning = [&](int permille) -> int {
        Board board;
        Agent agent(1);
        SearchOptions opts;
        opts.targetNodes = 800;
        opts.enablePonder = false;
        opts.verbose = false;
        opts.retainForReuse = false;
        opts.search.enableMateProbe = false;
        opts.search.enableRootMateSearch = false;
        opts.search.certifySelectedMove = false;
        opts.search.enableGumbelRootSearch = false;
        opts.search.useWaitHead = true;
        opts.search.smartPruningPermille = permille;
        agent.run_search(board, {&engine}, Stockfish::WHITE, /*canSit=*/true, opts);
        int totalVisits = 0;
        for (const auto& e : agent.root_edge_stats()) {
            totalVisits += e.visits;
        }
        return totalVisits;
    };

    const int unprunedVisits = run_with_pruning(0);
    const int prunedVisits = run_with_pruning(1330);
    EXPECT_GE(unprunedVisits, 790);
    EXPECT_LT(prunedVisits, 650) << "Expected SmartPruningPermille=1330 to stop early on dominant root move";
    EXPECT_GE(prunedVisits, 64);
}

TEST_F(V9FeaturesTest, OpponentStockV3AllowsWideLearnerAgainstNarrowOpponentInSelfPlay) {
    Engine wideLearner(0, 1);
    Engine narrowOpponent(0, 1);
    ASSERT_TRUE(wideLearner.loadNetwork(v9_data_file("wide_probe.onnx").string(), ""));
    ASSERT_TRUE(narrowOpponent.loadNetwork(v9_data_file("uniform.onnx").string(), ""));
    ASSERT_TRUE(wideLearner.wideInputs());
    ASSERT_FALSE(narrowOpponent.wideInputs());

    const std::filesystem::path tmp = std::filesystem::temp_directory_path()
        / ("hivemind_v9_stockv3_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()));

    SelfPlayConfig cfg;
    cfg.games = 2;
    cfg.nodes = 16;
    cfg.maxMacroPlies = 30;
    cfg.batchSize = 1;
    cfg.seed = 42;
    cfg.outputDirectory = tmp / "games";
    cfg.distillOutputDirectory = tmp;
    cfg.writeTrainingChunks = false;
    cfg.resignThreshold = 0.0f;
    cfg.fairyStockfishMateNodes = 0;
    cfg.rootScans = false;
    cfg.rawPolicyMeanMacroPlies = 0.0;
    cfg.clockModel = true;
    cfg.pace.kMin = 110;
    cfg.pace.kMax = 110;
    cfg.pace.minNodes = 4;
    cfg.pace.maxNodes = 64;
    cfg.opponentK = 110;
    cfg.wave2.realJointTree = true;
    cfg.wave2.durativeTree = false;
    cfg.wave2.sitGate = false;
    cfg.wave2.sitPlaneAlways = true;
    cfg.wave2.sitoffMs = 0;
    cfg.wave2.flagLoss = true;
    cfg.wave2.blockableCheckNotMate = true;
    cfg.wave2.fiftyMoveDraw = false;
    cfg.wave2.baseMix = {{20000, 1.0}};
    cfg.wave2.seatMoveTimes = true;

    // Without opponentStockV3, mismatched input planes are rejected.
    EXPECT_THROW(run_selfplay({&wideLearner}, cfg, {&narrowOpponent}), std::invalid_argument);

    // With opponentStockV3, wide learner plays cleanly against narrow stock opponent under stock v3 rules.
    cfg.opponentStockV3 = true;
    size_t oppCount = 0;
    size_t learnerCount = 0;
    cfg.searchObserver = [&](const SearchObservation& obs) {
        if (obs.opponent) ++oppCount;
        else ++learnerCount;
    };
    testing::internal::CaptureStdout();
    const int rc = run_selfplay({&wideLearner}, cfg, {&narrowOpponent});
    const std::string out = testing::internal::GetCapturedStdout();
    EXPECT_EQ(rc, 0) << out;
    EXPECT_GT(oppCount, 0u);
    EXPECT_GT(learnerCount, 0u);

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
}
#endif
