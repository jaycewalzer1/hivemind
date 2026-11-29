// Search options of docs/strength_plan_2026-11-28.md (main repo): rank 12
// variance-scaled cPUCT, rank 11 enhanced checks and root epsilon-greedy.
// Each is off by default; with it off the search is as before.
#include <gtest/gtest.h>

#include <set>
#include <vector>

#include "common/utils.h"
#include "search/node.h"
#include "search/search_params.h"

namespace {

class SearchOptionsTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { init_fairy_stockfish(); }
};

// Three board-A actions (priors 0.4, 0.35, 0.25), all three expanded; child 0
// backed up at +1 five times, child 1 at -1 five times, child 2 unvisited.
// cPUCT is flat at cpuctInit (huge base) and the FPU is Q_INIT (-1).
void build_spread_node(Node& node, const SearchParams::RuntimeConfig& config) {
    ASSERT_TRUE(node.try_init_and_expand(
        {Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3)},
        {Stockfish::MOVE_NONE}, {0.4f, 0.35f, 0.25f}, {1.0f},
        false, true, false, config));
    JointActionCandidate action;
    ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);
    ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);
    for (int i = 0; i < 5; ++i) {
        node.update(0, 1.0f);
        node.update(1, -1.0f);
    }
}

SearchParams::RuntimeConfig flat_config() {
    SearchParams::RuntimeConfig config;
    config.enableGumbelRootSearch = false;
    config.enableDynamicFpu = false;
    config.cpuctInit = 2.5f;
    config.cpuctBase = 1.0e20f;
    config.puctWidening = false;
    return config;
}

int select_once(Node& node, const SearchParams::RuntimeConfig& config) {
    Node::ChildSelection selection = node.select_child_and_apply_virtual_loss(config);
    if (selection.childIdx < 0) {
        return -1;
    }
    if (selection.hasEvaluationReservation) {
        selection.child->release_evaluation_reservation();
    }
    node.remove_virtual_loss(selection.childIdx);
    return selection.childIdx;
}

}  // namespace

TEST(SearchOptionsDefaults, AllOff) {
    const SearchParams::RuntimeConfig config;
    EXPECT_FALSE(config.varianceScaledCpuct);
    EXPECT_EQ(config.utilityStdevStats, nullptr);
    EXPECT_EQ(config.enhancedChecksThreshold, 0.0f);
    EXPECT_EQ(config.rootEpsilonGreedy, 0.0f);
}

TEST(VarianceScaledCpuct, FactorIsOneAtTheReferenceAndClamped) {
    EXPECT_FLOAT_EQ(SearchParams::variance_cpuct_factor(0.4f, 0.4f), 1.0f);
    EXPECT_GT(SearchParams::variance_cpuct_factor(0.8f, 0.4f), 1.0f);
    EXPECT_LT(SearchParams::variance_cpuct_factor(0.2f, 0.4f), 1.0f);
    EXPECT_FLOAT_EQ(SearchParams::variance_cpuct_factor(100.0f, 0.4f),
                    SearchParams::VARIANCE_CPUCT_MAX_FACTOR);
    EXPECT_FLOAT_EQ(SearchParams::variance_cpuct_factor(0.0f, 100.0f),
                    SearchParams::VARIANCE_CPUCT_MIN_FACTOR);
    EXPECT_FLOAT_EQ(SearchParams::variance_cpuct_factor(0.5f, 0.0f), 1.0f);
}

TEST(VarianceScaledCpuct, RunningAverageStartsAtThePrior) {
    SearchParams::UtilityStdevStats stats;
    EXPECT_FLOAT_EQ(stats.reference(), SearchParams::VARIANCE_CPUCT_PRIOR_STDEV);
    stats.add(1.0f);
    EXPECT_FLOAT_EQ(stats.reference(),
                    (SearchParams::VARIANCE_CPUCT_PRIOR_STDEV
                         * SearchParams::VARIANCE_CPUCT_PRIOR_SAMPLES + 1.0f)
                        / (SearchParams::VARIANCE_CPUCT_PRIOR_SAMPLES + 1.0f));
    stats.reset();
    EXPECT_EQ(stats.count.load(), 0u);
}

TEST_F(SearchOptionsTest, VarianceScaledCpuctExploresAWideSpreadNode) {
    // Plain PUCT: child 0 scores 1 + E * 0.4 / 6 and the unvisited child 2
    // -1 + E * 0.25 with E = 2.5 * sqrt(10) = 7.9, so child 0 (1.53 > 0.98).
    // The children's Q spread (+1 / -1) gives s = sqrt((2 * 0.16 + 10) / 12)
    // = 0.93 against the 0.40 prior: factor 2.12, E = 16.8, child 2 wins.
    SearchParams::RuntimeConfig config = flat_config();
    Node plain(Stockfish::WHITE);
    build_spread_node(plain, config);
    EXPECT_EQ(select_once(plain, config), 0);

    config.varianceScaledCpuct = true;
    Node scaled(Stockfish::WHITE);
    build_spread_node(scaled, config);
    EXPECT_EQ(select_once(scaled, config), 2);

    // With the search's running average the reference moves toward what it
    // has seen: each selection here adds the node's stddev.
    SearchParams::UtilityStdevStats stats;
    config.utilityStdevStats = &stats;
    Node tracked(Stockfish::WHITE);
    build_spread_node(tracked, config);
    EXPECT_EQ(select_once(tracked, config), 2);
    EXPECT_EQ(stats.count.load(), 1u);
    EXPECT_GT(stats.reference(), SearchParams::VARIANCE_CPUCT_PRIOR_STDEV);
}

TEST_F(SearchOptionsTest, VarianceScaledCpuctNarrowsALowSpreadNode) {
    // Children 0 and 1 both at Q 0.1 (no spread): s = sqrt(2 * 0.16 / 12)
    // = 0.163, factor 1 + 0.85 * (0.163 / 0.4 - 1) = 0.50. Dynamic FPU puts
    // the unvisited child 2 at 0.1 - 0.5 * sqrt(0.75) = -0.333. Child 2 wins
    // when 0.25 E - 0.333 > 0.1 + 0.4 E / 6, i.e. E > 2.36: plain E = sqrt(10)
    // = 3.16 opens it, the scaled E = 1.57 keeps child 0.
    SearchParams::RuntimeConfig config = flat_config();
    config.cpuctInit = 1.0f;
    config.enableDynamicFpu = true;
    config.fpuReduction = 0.5f;
    auto build = [&config](Node& node) {
        ASSERT_TRUE(node.try_init_and_expand(
            {Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3)},
            {Stockfish::MOVE_NONE}, {0.4f, 0.35f, 0.25f}, {1.0f},
            false, true, false, config));
        JointActionCandidate action;
        ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);
        ASSERT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);
        for (int i = 0; i < 5; ++i) {
            node.update(0, 0.1f);
            node.update(1, 0.1f);
        }
    };
    Node plain(Stockfish::WHITE);
    build(plain);
    EXPECT_EQ(select_once(plain, config), 2);
    config.varianceScaledCpuct = true;
    Node scaled(Stockfish::WHITE);
    build(scaled);
    EXPECT_EQ(select_once(scaled, config), 0);
}

TEST_F(SearchOptionsTest, EpsilonGreedyPicksRandomRootChildrenOnly) {
    SearchParams::RuntimeConfig config = flat_config();
    Node root(Stockfish::WHITE);
    build_spread_node(root, config);
    // Off: the same PUCT child every time.
    for (int i = 0; i < 20; ++i) {
        EXPECT_EQ(select_once(root, config), 0);
    }
    // Epsilon 1 at the root: every selectable child turns up.
    config.rootEpsilonGreedy = 1.0f;
    config.rootNoiseSeed = 11;
    std::set<int> seen;
    for (int i = 0; i < 200; ++i) {
        seen.insert(select_once(root, config));
    }
    EXPECT_EQ(seen, (std::set<int>{0, 1, 2}));

    // Below the root it never applies.
    Node inner(Stockfish::WHITE);
    inner.set_depth(1);
    build_spread_node(inner, config);
    for (int i = 0; i < 50; ++i) {
        EXPECT_EQ(select_once(inner, config), 0);
    }
}

TEST_F(SearchOptionsTest, EpsilonGreedyAtAHalfMixesBoth) {
    SearchParams::RuntimeConfig config = flat_config();
    config.rootEpsilonGreedy = 0.5f;
    Node root(Stockfish::WHITE);
    build_spread_node(root, config);
    int greedy = 0;
    const int draws = 600;
    for (int i = 0; i < draws; ++i) {
        greedy += select_once(root, config) == 0 ? 1 : 0;
    }
    // P(child 0) = 0.5 + 0.5 / 3 = 0.667.
    EXPECT_GT(greedy, draws * 0.58);
    EXPECT_LT(greedy, draws * 0.75);
}

TEST(EnhancedChecks, RaisesChecksBelowTheThresholdAndRenormalises) {
    std::vector<float> priors = {0.70f, 0.25f, 0.04f, 0.01f};
    const std::vector<uint8_t> checks = {0, 0, 1, 0};
    EXPECT_TRUE(SearchParams::enhance_check_priors(priors, checks, 0.1f));
    const float total = 0.70f + 0.25f + 0.10f + 0.01f;
    EXPECT_FLOAT_EQ(priors[0], 0.70f / total);
    EXPECT_FLOAT_EQ(priors[2], 0.10f / total);
    EXPECT_FLOAT_EQ(priors[3], 0.01f / total);
    float sum = 0.0f;
    for (float prior : priors) {
        sum += prior;
    }
    EXPECT_NEAR(sum, 1.0f, 1e-6f);
}

TEST(EnhancedChecks, LeavesPriorsBitForBitWhenNothingIsRaised) {
    const std::vector<float> original = {0.6f, 0.3f, 0.1f};
    std::vector<float> priors = original;
    // A check already at the threshold, a threshold of 0, a missing flag list.
    EXPECT_FALSE(SearchParams::enhance_check_priors(priors, {0, 0, 1}, 0.1f));
    EXPECT_FALSE(SearchParams::enhance_check_priors(priors, {1, 1, 1}, 0.0f));
    EXPECT_FALSE(SearchParams::enhance_check_priors(priors, {}, 0.5f));
    EXPECT_EQ(priors, original);
}

TEST_F(SearchOptionsTest, EnhancedChecksOpensAJointActionWithACheckEarlier) {
    // Board A: a quiet move (0.6), a second quiet move (0.35) and a check
    // (0.05); board B passes. Under widening the check's pair is opened
    // last without the option and second with a 0.4 floor.
    SearchParams::RuntimeConfig config = flat_config();
    const std::vector<Stockfish::Move> actions = {
        Stockfish::Move(1), Stockfish::Move(2), Stockfish::Move(3)};
    auto opened_second = [&](std::vector<float> priors) {
        Node node(Stockfish::WHITE);
        EXPECT_TRUE(node.try_init_and_expand(actions, {Stockfish::MOVE_NONE}, priors, {1.0f},
                                             false, true, false, config));
        JointActionCandidate action;
        EXPECT_NE(node.expand_next_joint_child(nullptr, 0, action, config), nullptr);
        return action.moveA;
    };
    EXPECT_EQ(opened_second({0.6f, 0.35f, 0.05f}), Stockfish::Move(2));
    std::vector<float> enhanced = {0.6f, 0.35f, 0.05f};
    ASSERT_TRUE(SearchParams::enhance_check_priors(enhanced, {0, 0, 1}, 0.4f));
    EXPECT_EQ(opened_second(enhanced), Stockfish::Move(3));
}
