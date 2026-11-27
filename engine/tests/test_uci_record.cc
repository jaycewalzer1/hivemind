// Spec v8 6.1: the UCI engine's RecordSearches option and `record` commands
// write the HDST record self-play writes for a searched decision.
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "common/globals.h"
#include "common/utils.h"
#include "environment/board.h"
#include "environment/planes.h"
#include "environment/time_state.h"
#include "interface/uci.h"
#include "tools/distill_data.h"
#include "tools/root_record.h"

class UCIRecordPeer {
public:
    static bool record_ready(UCI& uci) {
        std::lock_guard<std::mutex> lock(uci.recordMutex);
        return uci.recordReadySerial == uci.recordGoSerial;
    }
    static uint64_t serial(UCI& uci) {
        std::lock_guard<std::mutex> lock(uci.recordMutex);
        return uci.recordGoSerial;
    }
    static std::optional<TimeState> clock(const UCI& uci) { return uci.current_clock(); }
    static Board& board(UCI& uci) { return uci.board; }
    static Stockfish::Color team(const UCI& uci) { return uci.teamSide; }
};

namespace {

const std::filesystem::path kEngineDir = std::filesystem::path(__FILE__).parent_path().parent_path();
const std::filesystem::path kIt13 = kEngineDir / "models" / "twin-s-clock-it13.onnx";

class UciRecord : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        init_fairy_stockfish();
        init_policy_index();
    }

    void SetUp() override {
        if (!std::filesystem::is_regular_file(kIt13)) {
            GTEST_SKIP() << "needs " << kIt13;
        }
        ASSERT_TRUE(uci.initializeEngines({0}, kIt13.string(), 16));
        dir = std::filesystem::temp_directory_path()
            / ("uci_record_" + std::to_string(::getpid()) + "_"
               + ::testing::UnitTest::GetInstance()->current_test_info()->name());
        std::filesystem::create_directories(dir);
        send("setoption name Ponder value false");
        send("setoption name BackgroundSearch value false");
        send("setoption name Team value white");
        send("setoption name TimeLeadMs value 0");
    }

    void TearDown() override {
        uci.stop();
        std::error_code ignored;
        std::filesystem::remove_all(dir, ignored);
    }

    /** One command, as the UCI loop dispatches it; returns what it printed. A `go` waits for its search (and its
     * record, when recording) and stops the permanent brain, as the arena controller does with `stop`. */
    std::string send(const std::string& line) {
        std::ostringstream output;
        std::streambuf* previous = std::cout.rdbuf(output.rdbuf());
        std::istringstream is(line);
        std::string command;
        is >> command;
        if (command == "setoption") uci.setoption(is);
        else if (command == "position") uci.position(is);
        else if (command == "go") {
            const uint64_t before = UCIRecordPeer::serial(uci);
            uci.go(is);
            if (UCIRecordPeer::serial(uci) != before) {
                while (!UCIRecordPeer::record_ready(uci)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
            }
            uci.stop();
        } else if (command == "record") uci.record(is);
        else if (command == "stop") uci.stop();
        std::cout.rdbuf(previous);
        return output.str();
    }

    /** The planes self-play's builder gives the engine's current root (board, team, clock). */
    distill::Record expected_planes() {
        std::vector<__half> planes(NB_INPUT_VALUES());
        distill::Record record;
        const std::optional<TimeState> clock = UCIRecordPeer::clock(uci);
        EXPECT_TRUE(clock.has_value());
        board_to_planes(UCIRecordPeer::board(uci), planes.data(), UCIRecordPeer::team(uci), *clock);
        distill::pack_planes(planes.data(), record);
        return record;
    }

    UCI uci;
    std::filesystem::path dir;
};

uint16_t half(float value) { return distill::half_bits(__float2half_rn(value)); }

float policy_sum(const std::vector<distill::PolicyEntry>& entries) {
    float sum = 0.0f;
    for (const distill::PolicyEntry& entry : entries) {
        // IEEE half bits -> float (probabilities: no sign, no infinities).
        const int exponent = (entry.probability >> 10) & 0x1F;
        const int mantissa = entry.probability & 0x3FF;
        sum += exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -24)
                             : std::ldexp(static_cast<float>(mantissa | 0x400), exponent - 25);
    }
    return sum;
}

TEST_F(UciRecord, KeepsTwoOfThreeSearchesAndSavesSelfPlaysRecords) {
    EXPECT_NE(send("setoption name RecordSearches value true").find("RecordSearches set to true"),
              std::string::npos);
    const std::vector<std::string> positions = {
        "position startpos",
        "position startpos moves 2e2e4",
        "position startpos moves 1e2e4 1e7e5 2e2e4",
    };
    std::vector<distill::Record> expected;
    for (size_t index = 0; index < positions.size(); ++index) {
        send(positions[index]);
        const distill::Record planes = expected_planes();
        const std::string out = send("go nodes 64");
        ASSERT_NE(out.find("bestmove"), std::string::npos) << out;
        if (index == 1) {
            EXPECT_EQ(send("record drop"), "");
        } else {
            EXPECT_EQ(send("record keep " + std::to_string(index * 4)), "");
            expected.push_back(planes);
        }
    }
    // Nothing pending any more: a second keep is an error, never a crash.
    EXPECT_NE(send("record keep").find("info string record error"), std::string::npos);
    EXPECT_NE(send("record game 1 normal 10").find("info string record game 2 normal"), std::string::npos);
    const auto path = dir / "game.dst";
    const std::string saved = send("record save " + path.string());
    EXPECT_NE(saved.find("info string record saved 2 " + path.string()), std::string::npos) << saved;

    const std::vector<distill::Record> records = distill::read_chunk(path);
    ASSERT_EQ(records.size(), 2u);
    const std::vector<uint16_t> plies = {0, 8};
    const std::vector<uint16_t> left = {half(10 / 100.0f), half(2 / 100.0f)};
    for (size_t index = 0; index < records.size(); ++index) {
        const distill::Record& record = records[index];
        EXPECT_EQ(record.planeBits, expected[index].planeBits) << index;
        EXPECT_EQ(record.planeValues, expected[index].planeValues) << index;
        EXPECT_EQ(record.outcome, 1);
        EXPECT_EQ(record.wdl, (std::array<float, 3>{0.0f, 0.0f, 1.0f}));
        EXPECT_EQ(record.movesLeft, left[index]);
        EXPECT_EQ(record.ply, plies[index]);
        EXPECT_GE(record.value, -1.0f);
        EXPECT_LE(record.value, 1.0f);
        // White team: on turn on board A in both kept roots, and on board B only in the third.
        EXPECT_NEAR(policy_sum(record.policy[0]), 1.0f, 0.02f);
        EXPECT_EQ(record.policy[1].empty(), index == 0);
    }
    // The fork's Python reader takes the chunk and finds nothing wrong with it.
    const auto python = kEngineDir.parent_path() / ".venv" / "bin" / "python";
    if (std::filesystem::exists(python)) {
        const auto report = dir / "check.txt";
        const std::string command = "cd '" + kEngineDir.parent_path().string() + "' && '" + python.string()
            + "' -c \"import sys; from hivemind.distill.data import read_chunk, chunk_problem; "
              "c = read_chunk(sys.argv[1]); print(len(c['value']), chunk_problem(sys.argv[1]))\" '"
            + path.string() + "' > '" + report.string() + "' 2>&1";
        ASSERT_EQ(std::system(command.c_str()), 0);
        std::ifstream in(report);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        EXPECT_EQ(text, "2 None\n");
    }
}

TEST_F(UciRecord, ResignedHasNoMovesLeftAndDiscardWritesNothing) {
    send("setoption name RecordSearches value true");
    send("position startpos");
    send("go nodes 32");
    send("record keep");
    send("record game -1 resigned");
    send("position startpos moves 2e2e4");
    send("go nodes 32");
    send("record keep 3");
    EXPECT_NE(send("record game 0 discard").find("record game 0 discard"), std::string::npos);
    const auto path = dir / "r.dst";
    ASSERT_NE(send("record save " + path.string()).find("record saved 1"), std::string::npos);
    const std::vector<distill::Record> records = distill::read_chunk(path);
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records[0].outcome, -1);
    EXPECT_EQ(records[0].wdl, (std::array<float, 3>{1.0f, 0.0f, 0.0f}));
    EXPECT_EQ(records[0].movesLeft, distill::MOVES_LEFT_UNKNOWN);
    // Saved records are gone; a discarded game left nothing.
    EXPECT_NE(send("record save " + path.string()).find("record error nothing to save"), std::string::npos);
    EXPECT_NE(send("record game 2 normal").find("record error usage"), std::string::npos);
    EXPECT_NE(send("record bogus").find("record error unknown subcommand"), std::string::npos);
}

TEST_F(UciRecord, OffRecordsNothingAndPrintsNothingNew) {
    send("position startpos");
    const std::string out = send("go nodes 32");
    EXPECT_NE(out.find("bestmove"), std::string::npos);
    EXPECT_EQ(out.find("record"), std::string::npos) << out;
    EXPECT_EQ(UCIRecordPeer::serial(uci), 0u);
    EXPECT_NE(send("record keep").find("info string record error RecordSearches is off"), std::string::npos);
    // Turned off again after recording: searches stop leaving records.
    send("setoption name RecordSearches value true");
    send("go nodes 32");
    send("record drop");
    send("setoption name RecordSearches value false");
    const uint64_t serial = UCIRecordPeer::serial(uci);
    send("go nodes 32");
    EXPECT_EQ(UCIRecordPeer::serial(uci), serial);
}

TEST(RootRecord, RecordEdgesFollowSelfPlaysFilters) {
    init_fairy_stockfish();
    init_policy_index();
    Board board;
    board.set(board.startingFen + "|" + board.startingFen);
    const std::vector<Stockfish::Move> moves = board.legal_moves(BOARD_A);
    ASSERT_GE(moves.size(), 2u);
    const auto action = [](Stockfish::Move a) {
        JointActionCandidate candidate;
        candidate.moveA = a;
        candidate.moveB = Stockfish::MOVE_NONE;
        return candidate;
    };
    const JointActionCandidate first = action(moves[0]);
    const JointActionCandidate second = action(moves[1]);
    const JointActionCandidate sit = action(Stockfish::MOVE_NONE);
    const std::vector<RootEdgeStats> edges = {{first, 6, 0.1f, NodeType::UNSOLVED},
                                              {second, 3, 0.0f, NodeType::UNSOLVED},
                                              {sit, 1, 0.0f, NodeType::UNSOLVED}};
    EXPECT_EQ(root_record::record_edges(edges, NodeType::UNSOLVED, first, false, false).size(), 3u);
    EXPECT_EQ(root_record::record_edges(edges, NodeType::UNSOLVED, first, false, true).size(), 2u);
    EXPECT_EQ(root_record::record_edges(edges, NodeType::UNSOLVED, first, true, false).size(), 1u);
    const distill::Record record = root_record::search_record(
        board, Stockfish::WHITE, TimeState::clocked(Stockfish::WHITE, 0), edges, 0.25f, 7);
    EXPECT_EQ(record.value, 0.25f);
    EXPECT_EQ(record.ply, 7);
    EXPECT_EQ(record.outcome, distill::OUTCOME_UNKNOWN);
    EXPECT_EQ(record.policy[0].size(), moves.size() + 1);  // every legal move and the pass
    EXPECT_TRUE(record.policy[1].empty());                   // board B: white's opponent to move
    distill::Record finished = record;
    root_record::finish_record(finished, 0, true, false, 250);
    EXPECT_EQ(finished.movesLeft, half(1.0f));
    EXPECT_EQ(finished.wdl, (std::array<float, 3>{0.0f, 1.0f, 0.0f}));
    distill::Record cut = record;
    root_record::finish_record(cut, 1, false, false, 3);
    EXPECT_EQ(cut.outcome, 1);
    EXPECT_EQ(cut.wdl, (std::array<float, 3>{0.0f, 0.0f, 0.0f}));
    EXPECT_EQ(cut.movesLeft, 0);
}

}  // namespace
