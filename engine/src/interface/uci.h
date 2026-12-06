#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <sstream>
#include <thread>
#include <vector>
#include <memory>
#include <optional>
#include <random>

#include "environment/board.h"
#include "environment/constants.h"
#include "search/searchthread.h"
#include "search/agent.h"
#include "nn/engine.h"
#include "tools/distill_data.h"

class UCI {
private:
    friend class UCIOpeningNoiseTestPeer;
    friend class UCIRecordPeer;
    friend class UCIContinuityPeer;
    friend class UCIContinuityFix3Peer;
    friend class UCIDiagFixesPeer;
    friend class UCIHybridPeer;
    friend class UCIWaitHeadPeer;

    std::thread* mainSearchThread;
    std::unique_ptr<Agent> agent;
    Board board;
    Stockfish::Color teamSide = Stockfish::WHITE;
    // True when our team is ahead on the clocks, which is what makes sitting
    // and double-sitting legal. Set by the TimeAdvantage option.
    bool teamHasTimeAdvantage = false;
    // TimeModel clock: searches root on the lead below and charge every
    // action to the team that plays it, instead of the permanent flag above.
    // The default, but only for networks that read the clock planes; an
    // explicit TimeModel option applies to any network.
    bool clockModel = true;
    bool timeModelSet = false;
    bool networkReadsClock = false;
    // Wave 2b: the loaded network reads the wide planes (Engine::wideInputs);
    // durative searches then track thinking time and pocket landings.
    bool networkWide = false;
    // Our team's lead over its diagonal opponents; negative when behind.
    int timeLeadMs = 0;
    // How long each team takes for one action, which is what a team on turn
    // on both boards pays from its lead.
    int teamMoveTimeMs = TimeState::DEFAULT_MOVE_TIME_MS;
    int opponentMoveTimeMs = TimeState::DEFAULT_MOVE_TIME_MS;
    // What the root action alone costs the team when it pays for it, if the
    // front end knows (0 = TeamMoveTimeMs): the budget of the move it searches.
    int rootMoveTimeMs = 0;
    // Wave 2 options (docs/wave2_engine.md). Defaults are stock v3.0.3.
    // DurativeTree: per-seat clocks and ready times in the tree.
    bool durativeTree = false;
    // v9 RealJointTree: joint v3 tree on four real seat clocks with mutual-pass flag resolution.
    bool realJointTree = false;
    // SitGate: upstream's hard can_sit = lead > 0. Off, a pass is always legal.
    bool sitGate = true;
    // SitPlane: "lead" (upstream's sit right, lead > 0) or "always" (every
    // team may sit, as under real rules). Only the network's sit plane.
    bool sitPlaneAlways = false;
    // FlagLoss, InstantTransfer, MateRaceByLanding, PassCapK and the three
    // per-seat strings; RootMoveTimeMs is filled in from rootMoveTimeMs.
    // Wave 2c, fix 2: JointPlans and JointPlanFreePermille live here too, and
    // the diagnosis fixes OwnPaceBelowRoot (D1) and WaitNodeActingEval (D3).
    // BlockableCheckNotMate (D5) is a rule of `board`.
    DurativeConfig durativeConfig;
    // Wave 2c, fix 1 (docs/custom_engine_spec_v5_continuity.md): keep the
    // team's tree between searches and adopt the node the game reached,
    // re-timed (TeamTreeReuse), within this clock tolerance. Only under
    // DurativeTree; off by default.
    bool teamTreeReuse = false;
    int teamTreeReuseToleranceMs = 250;
    // Wave 2c, fix 3: carry the unplayed half of the chosen pair to the
    // partner's next search, mixed in at this weight (PlanCarry,
    // PlanCarryPermille). Only under DurativeTree; off by default. The
    // Continuity preset sets TeamTreeReuse, JointPlans and PlanCarry at once,
    // with OwnPaceBelowRoot and BlockableCheckNotMate.
    bool planCarry = false;
    int planCarryPermille = 300;
    // Spec v6, the hybrid (docs/custom_engine_spec_v6_hybrid.md): HybridMode
    // and its knobs (HybridEventLands, HybridMaxWaitMs, HybridMinClockMs,
    // HybridMarginPermille, HybridPassPriorPermille); the Hybrid preset sets
    // the mode. Only under DurativeTree false; off by default.
    HybridKnobs hybrid;
    // Ceiling for a `go movetime` search extended in a critical position;
    // 0, or anything at or below the movetime, keeps the movetime exact.
    int maxMoveTimeMs = 0;

    /** Whether searches run under TimeModel clock. */
    bool clock_model_active() const;
    /** The clock a search should root on, or none under TimeModel flag. */
    std::optional<TimeState> current_clock() const;
    /**
     * Spec v6: the durative clock of this decision for the hybrid's trigger
     * (TimeState::durative on the seat options, SitGate off), or none when
     * HybridMode is off, under TimeModel flag, or under DurativeTree.
     */
    std::optional<TimeState> current_hybrid_clock() const;
    /** Whether our team may sit now, under whichever time model is active. */
    bool team_may_sit() const;
    std::vector<std::unique_ptr<Engine>> engines;
    // Retained so the BatchSize option can rebuild the engines in place.
    std::vector<int> deviceIds;
    std::string networkPath;
    int batchSize = SearchParams::BATCH_SIZE;
    std::atomic<bool> ongoingSearch{false};
    int multiPV = 1;  // Number of principal variations to display
    // How often a search prints its whole MultiPV block while it runs
    // (0 = only the rank-1 line at each new depth). Its presence in `uci` is
    // how a GUI knows the engine can report every ranked line as it searches.
    int reportIntervalMs = 0;
    bool ponderEnabled = true;  // Whether to output ponder move and accept ponder search
    // Whether "go background" starts a search. Listed in the uci response so
    // a front end can tell this build accepts the command at all: an older
    // one would read it as a plain go and answer with a bestmove.
    bool backgroundSearchEnabled = true;
    SearchParams::RuntimeConfig searchConfig;
    // Optional early-game diversity for normal UCI play. A zero/noise-free
    // RuntimeConfig remains the default so existing users stay deterministic.
    bool openingNoiseEnabled = false;
    int openingNoisePlies = 16;
    int openingNoiseAlphaPermille = 100;
    int openingNoiseEpsilonPermille = 600;
    std::mt19937_64 openingNoiseGenerator;

    // Spec v8 6.1, RecordSearches (off by default): after each bughouse `go`
    // the root's HDST record, built as self-play builds a searched decision's
    // (tools/root_record), is held as pending until `record keep` or `record
    // drop`; `record game` finishes the kept ones, `record save` writes them.
    bool recordSearches = false;
    struct KeptRecord {
        distill::Record record;
        int64_t decision = -1;  // the game's decision index the front end gave, or -1
    };
    std::mutex recordMutex;
    std::condition_variable recordReady;
    uint64_t recordGoSerial = 0;     // recording searches started
    uint64_t recordReadySerial = 0;  // the last one whose record (or error) is in
    std::optional<distill::Record> pendingRecord;
    std::string pendingError;
    std::vector<KeptRecord> gameRecords;
    std::vector<distill::Record> finishedRecords;
    /** Builds the pending record of search `serial` from the agent's root (search thread). */
    void build_pending_record(uint64_t serial, const JointActionCandidate& played,
                              const std::optional<TimeState>& clock);
    /** Marks search `serial` done without a record (it failed). */
    void fail_pending_record(uint64_t serial, const std::string& why);

    std::atomic<bool> singleStop{false};
    std::atomic<bool> singlePonder{false};

    void go_single_board(int moveTime, size_t nodes, int depth, bool infinite, bool ponder);

    // Rebuilds the engines (and the agent) with the current settings. The batch
    // size is baked into the TensorRT engine, so changing it means reloading.
    bool reload_engines();

    // Returns the per-search config, enabling root noise only while both
    // boards are still inside the configured opening horizon.
    SearchParams::RuntimeConfig current_search_config();

public:
    UCI();
    ~UCI();

    // Initialize engines on the specified GPU devices.
    // For each device ID in deviceIds, a new Engine is constructed.
    // The arguments are retained so reload_engines() can repeat the setup.
    bool initializeEngines(
        const std::vector<int>& deviceIdsToUse,
        const std::string& networkPathToUse = {},
        int batchSizeToUse = SearchParams::BATCH_SIZE);

    void send_uci_response();
    void go(std::istringstream& is);
    void ponderhit();
    void setoption(std::istringstream& is);
    void stop();
    void new_game();
    void position(std::istringstream& is);
    void policy();
    /**
     * "mateoracle [maxAttackerMoves] [maxNodes]": the offline exhaustive mate
     * oracle on the current position, team and clock; prints one info line
     * and then "oracleok".
     */
    void mate_oracle(std::istringstream& is);
    /**
     * Spec v8 6.1: "record keep [decision]", "record drop", "record game
     * <outcome -1|0|1> <normal|resigned|discard> [decisions]", "record save
     * <path>", "record clear". Errors print "info string record error <why>".
     */
    void record(std::istringstream& is);
    void loop();
};
