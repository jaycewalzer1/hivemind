// Wait head, engine side (docs/time_strength_runs.md, main repo): the
// optional ONNX output "wait" (pass-logit offsets per board) and
// RuntimeConfig::useWaitHead (UCI UseWaitHead, selfplay --wait-head), which
// adds them to each board's pass logit before the priors are normalised.
// Networks: tests/data/make_wait_probe.py (the same value and policies,
// without a wait output, with [0, 0] and with [3, 3]).
#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common/globals.h"
#include "common/utils.h"
#include "environment/board.h"
#include "interface/uci.h"
#include "nn/engine.h"
#include "search/agent.h"

class UCIWaitHeadPeer {
public:
    static SearchParams::RuntimeConfig config(UCI& uci) { return uci.searchConfig; }
};

namespace {

std::filesystem::path data_file(const char* name) {
    return std::filesystem::path(__FILE__).parent_path() / "data" / name;
}

class WaitHeadTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        init_fairy_stockfish();
        init_policy_index();
    }
};

}  // namespace

TEST_F(WaitHeadTest, PassOffsetZeroIsBitIdenticalAndPositiveRaisesOnlyThePass) {
    const std::vector<float> policy = {0.3f, -1.2f, 2.5f, 0.7f, -0.4f};
    const std::vector<int> indices = {1, 2, 0, 3, -1};  // the pass third, one unrepresentable
    for (float temperature : {1.0f, 0.5f, 2.0f}) {
        const auto plain = get_normalized_probability(policy.data(), indices, temperature);
        EXPECT_EQ(get_normalized_probability_with_pass_offset(policy.data(), indices, temperature, 0.0f),
                  plain);
        EXPECT_EQ(get_normalized_probability_with_pass_offset(
                      policy.data(), indices, temperature, std::numeric_limits<float>::quiet_NaN()),
                  plain);
        EXPECT_EQ(get_normalized_probability_with_pass_offset(
                      policy.data(), indices, temperature, std::numeric_limits<float>::infinity()),
                  plain);

        const float w = 1.5f;
        const auto raised = get_normalized_probability_with_pass_offset(
            policy.data(), indices, temperature, w);
        EXPECT_GT(raised[2], plain[2]);
        EXPECT_EQ(raised[4], 0.0f);
        // Odds of the pass against any move grow by exp(w / T); moves keep their ratios.
        EXPECT_NEAR((raised[2] / raised[0]) / (plain[2] / plain[0]), std::exp(w / temperature), 1e-3);
        EXPECT_NEAR((raised[1] / raised[0]) / (plain[1] / plain[0]), 1.0f, 1e-5);
        EXPECT_NEAR((raised[3] / raised[0]) / (plain[3] / plain[0]), 1.0f, 1e-5);
        float sum = 0.0f;
        for (float p : raised) sum += p;
        EXPECT_NEAR(sum, 1.0f, 1e-6);
        // A negative offset lowers it.
        EXPECT_LT(get_normalized_probability_with_pass_offset(policy.data(), indices, temperature, -w)[2],
                  plain[2]);
    }
}

TEST_F(WaitHeadTest, SearchConfigIsOffByDefault) {
    const SearchParams::RuntimeConfig config;
    EXPECT_FALSE(config.useWaitHead);
}

#if defined(HIVEMIND_BACKEND_ONNXRUNTIME)
TEST_F(WaitHeadTest, TheOrtEngineReadsTheWaitOutputOnlyWhenPresent) {
    std::vector<float> obs(NB_INPUT_VALUES(), 0.0f), value(1), piA(NB_POLICY_VALUES()),
        piB(NB_POLICY_VALUES()), wdl(3), movesLeft(1);
    {
        Engine engine(0, 1);
        ASSERT_TRUE(engine.loadNetwork(data_file("wait_plus.onnx").string(), ""));
        EXPECT_TRUE(engine.hasWait());
        EXPECT_FALSE(engine.hasThinkGain());
        std::vector<float> wait(2, -9.0f);
        ASSERT_TRUE(engine.runInference(obs.data(), value.data(), piA.data(), piB.data(), wdl.data(),
                                        movesLeft.data(), 0, nullptr, nullptr, nullptr, wait.data()));
        EXPECT_EQ(wait[0], 3.0f);
        EXPECT_EQ(wait[1], 3.0f);
    }
    {
        Engine engine(0, 1);
        ASSERT_TRUE(engine.loadNetwork(data_file("wait_free.onnx").string(), ""));
        EXPECT_FALSE(engine.hasWait());
        std::vector<float> wait(2, -9.0f);
        ASSERT_TRUE(engine.runInference(obs.data(), value.data(), piA.data(), piB.data(), wdl.data(),
                                        movesLeft.data(), 0, nullptr, nullptr, nullptr, wait.data()));
        EXPECT_EQ(wait[0], -9.0f);  // left alone
    }
    // The existing networks have no wait output.
    Engine uniform(0, 1);
    ASSERT_TRUE(uniform.loadNetwork(data_file("think_probe.onnx").string(), ""));
    EXPECT_FALSE(uniform.hasWait());
}

namespace {

struct SearchRun {
    std::vector<RootEdgeStats> edges;
    std::string bestMove;
};

// One deterministic single-thread search of the start position for white,
// who may sit (so the pass on board A is a legal joint action, (pass, pass)).
SearchRun search(const char* model, bool useWaitHead, size_t nodes = 400) {
    Engine engine(0, 1);
    EXPECT_TRUE(engine.loadNetwork(data_file(model).string(), ""));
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
    options.search.useWaitHead = useWaitHead;
    Board board;
    const JointActionCandidate chosen =
        agent.run_search(board, {&engine}, Stockfish::WHITE, true, options);
    SearchRun run;
    run.edges = agent.root_edge_stats();
    run.bestMove = std::to_string(static_cast<int>(chosen.moveA)) + ","
        + std::to_string(static_cast<int>(chosen.moveB));
    return run;
}

void expect_same(const SearchRun& a, const SearchRun& b) {
    EXPECT_EQ(a.bestMove, b.bestMove);
    ASSERT_EQ(a.edges.size(), b.edges.size());
    for (size_t i = 0; i < a.edges.size(); ++i) {
        EXPECT_EQ(a.edges[i].action.moveA, b.edges[i].action.moveA) << i;
        EXPECT_EQ(a.edges[i].action.moveB, b.edges[i].action.moveB) << i;
        EXPECT_EQ(a.edges[i].visits, b.edges[i].visits) << i;
        EXPECT_EQ(a.edges[i].q, b.edges[i].q) << i;  // bit for bit
    }
}

int pass_visits(const SearchRun& run, int* total = nullptr) {
    int pass = 0;
    int all = 0;
    for (const RootEdgeStats& edge : run.edges) {
        all += edge.visits;
        if (edge.action.moveA == Stockfish::MOVE_NONE) pass += edge.visits;
    }
    if (total) *total = all;
    return pass;
}

}  // namespace

TEST_F(WaitHeadTest, AZeroWaitOutputSearchesExactlyAsTheNetworkWithoutIt) {
    const SearchRun free = search("wait_free.onnx", false);
    ASSERT_FALSE(free.edges.empty());
    // Off by default: same as before for every network.
    expect_same(free, search("wait_zero.onnx", false));
    expect_same(free, search("wait_plus.onnx", false));
    // On: a network without the output, or with a zero one, is unchanged.
    expect_same(free, search("wait_free.onnx", true));
    expect_same(free, search("wait_zero.onnx", true));
}

TEST_F(WaitHeadTest, APositiveOffsetRaisesThePassShareOfTheSearch) {
    int offTotal = 0;
    int onTotal = 0;
    const int off = pass_visits(search("wait_plus.onnx", false), &offTotal);
    const SearchRun onRun = search("wait_plus.onnx", true);
    const int on = pass_visits(onRun, &onTotal);
    ASSERT_GT(offTotal, 0);
    ASSERT_GT(onTotal, 0);
    EXPECT_GT(static_cast<double>(on) / onTotal, static_cast<double>(off) / offTotal + 0.05)
        << "pass visits off " << off << "/" << offTotal << ", on " << on << "/" << onTotal;
}

TEST_F(WaitHeadTest, UciListsAndSetsUseWaitHead) {
    UCI uci;
    EXPECT_FALSE(UCIWaitHeadPeer::config(uci).useWaitHead);
    testing::internal::CaptureStdout();
    uci.send_uci_response();
    const std::string listing = testing::internal::GetCapturedStdout();
    EXPECT_NE(listing.find("option name UseWaitHead type check default false"), std::string::npos);

    std::istringstream on("name UseWaitHead value true");
    testing::internal::CaptureStdout();
    uci.setoption(on);
    EXPECT_NE(testing::internal::GetCapturedStdout().find("info string UseWaitHead set to true"),
              std::string::npos);
    EXPECT_TRUE(UCIWaitHeadPeer::config(uci).useWaitHead);
    std::istringstream bad("name UseWaitHead value maybe");
    uci.setoption(bad);
    EXPECT_TRUE(UCIWaitHeadPeer::config(uci).useWaitHead);
    std::istringstream off("name UseWaitHead value false");
    uci.setoption(off);
    EXPECT_FALSE(UCIWaitHeadPeer::config(uci).useWaitHead);
}
#endif
