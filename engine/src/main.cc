#include "interface/uci.h"
#include "environment/constants.h"
#include "common/globals.h"
#include "nn/engine.h"
#include "nn/onnx_utils.h"
#include "nn/embedded_files.h"
#include "tools/benchmark.h"
#include "tools/selfplay.h"
#include "tools/reanalyse.h"
#include "tools/teacher_data.h"
#include "tools/search_diag.h"
#include "environment/planes.h"
#include <chrono>
#include <fstream>
#include <sstream>
#include "tools/tournament.h"
#include "search/search_params.h"
#include "Fairy-Stockfish/src/bitboard.h"
#include "Fairy-Stockfish/src/misc.h"
#include "Fairy-Stockfish/src/position.h"
#include "Fairy-Stockfish/src/thread.h"
#include "Fairy-Stockfish/src/piece.h"
#include "Fairy-Stockfish/src/types.h"
#include <iostream>
#include "nn/backend_compat.h"
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace std; 

namespace {

/**
 * @brief Reads the optional numeric argument of `bench` / `perft`.
 *
 * Both subcommands may also be given the --model flag the other subcommands
 * accept, so scan for the count instead of assuming argv[2] is a number -
 * stoi() on a flag terminates the process.
 */
int optional_count_argument(int argc, char** argv, int defaultValue) {
    for (int index = 2; index < argc; ++index) {
        const string argument = argv[index];
        if (!argument.empty()
            && argument.find_first_not_of("0123456789") == string::npos) {
            return stoi(argument);
        }
    }
    return defaultValue;
}

/**
 * @brief Reads the --batch-size flag of a subcommand.
 * @return The requested size, the compiled default when absent, or -1 on error.
 */
int batch_size_argument(int argc, char** argv) {
    for (int index = 2; index + 1 < argc; ++index) {
        if (string(argv[index]) != "--batch-size") {
            continue;
        }
        try {
            const int requested = stoi(argv[index + 1]);
            if (requested < 1 || requested > 1024) {
                cerr << "--batch-size must be between 1 and 1024" << endl;
                return -1;
            }
            return requested;
        } catch (const exception&) {
            cerr << "--batch-size expects a number" << endl;
            return -1;
        }
    }
    return SearchParams::BATCH_SIZE;
}

/** Returns the --model / --network path of a subcommand, or "" when absent. */
string model_path_argument(int argc, char** argv) {
    for (int index = 2; index + 1 < argc; ++index) {
        const string argument = argv[index];
        if (argument == "--model" || argument == "--network") {
            return argv[index + 1];
        }
    }
    return {};
}

bool parse_bool_argument(const string& value) {
    if (value == "true" || value == "1" || value == "on") return true;
    if (value == "false" || value == "0" || value == "off") return false;
    throw invalid_argument("Expected true/false, got: " + value);
}

// The clock options selfplay and tournament share. Returns false for any
// other option.
bool parse_clock_option(const string& option, const string& value,
                        bool& clockModel, ClockSampling& clock) {
    if (option == "--time-model") {
        if (value != "flag" && value != "clock") {
            throw invalid_argument("--time-model must be flag or clock");
        }
        clockModel = value == "clock";
    }
    else if (option == "--level-start-fraction") clock.levelStartFraction = stod(value);
    else if (option == "--start-lead-min-ms") clock.startLeadMinMs = stoi(value);
    else if (option == "--start-lead-max-ms") clock.startLeadMaxMs = stoi(value);
    else if (option == "--move-time-min-ms") clock.moveTimeMinMs = stoi(value);
    else if (option == "--move-time-max-ms") clock.moveTimeMaxMs = stoi(value);
    else return false;
    return true;
}

}  // namespace

void printUsage(const char* progName) {
    cout << "Usage: " << progName << " [options]" << endl;
    cout << "Options:" << endl;
    cout << "  --log <level>      Set log level: none, info, debug (default: none)" << endl;
    cout << "  --model <onnx>     Load this model in UCI mode (or --network; default: the built-in"
            " network, else scans ./models)" << endl;
    cout << "  --licenses         Print the licenses of Hivemind and the software it includes" << endl;
    cout << "  --batch-size <n>   Inference batch size in UCI mode (default: "
         << SearchParams::BATCH_SIZE << "; also settable with the BatchSize UCI option)" << endl;
    cout << "  bench [iters]      Run inference benchmark (accepts --model, --batch-size)" << endl;
    cout << "  perft [depth]      Run move generation benchmark" << endl;
    cout << "  selfplay [options] Generate HVM6 training chunks and bughouse PGN" << endl;
    cout << "    --model <onnx> --games <n> --nodes <n> --output <dir> --seed <n>" << endl;
    cout << "    --max-macro-plies <n> --raw-policy-mean-macro-plies <x>" << endl;
    cout << "    --raw-policy-max-macro-plies <n> --raw-policy-high-temp-probability <x>" << endl;
    cout << "    --mcts-temperature <x> --mcts-temperature-decay <x>" << endl;
    cout << "    --node-random-factor <x>" << endl;
    cout << "    --fairy-stockfish-mate-nodes <n> (0 disables; default "
         << SearchParams::MATE_PROBE_ROOT_NODE_BUDGET << ")" << endl;
    cout << "    --chunk-samples <n> --dirichlet-alpha <x> --dirichlet-epsilon <x>" << endl;
    cout << "    --distill-output <dir> (also write HDST chunks of the search targets)" << endl;
    cout << "    --distill-chunk-positions <n> --parallel-games <n> --root-scans <bool>" << endl;
    cout << "    --training-chunks <bool> (write HVM6 chunks; default true)" << endl;
    cout << "    Playout cap (docs/search_balance.md; all off by default):" << endl;
    cout << "    --deep-fraction <f> (share of searched decisions given a deep search; 0)" << endl;
    cout << "    --deep-multiplier <k> (deep budget = k x the node budget; 1)" << endl;
    cout << "    --fast-nodes <n> (budget of the other decisions; 0 = --nodes)" << endl;
    cout << "    --fast-policy-mask <bool> (write the other decisions' records without a policy;" << endl;
    cout << "      default: true when --fast-nodes < --nodes) --fast-dirichlet <bool> (false)" << endl;
    cout << "    --deep-dirichlet <bool> (true) --cap-seed-salt <n> (0x5EEDCA9)" << endl;
    cout << "    --record-state-output <file.jsonl> (every record's search root, for reanalyse)" << endl;
    cout << "    Forced playouts (strength plan rank 9, KataGo; off by default):" << endl;
    cout << "    --forced-playouts-k <k> (a root edge in scope below sqrt(k P N) visits is searched" << endl;
    cout << "      first; 0 = off; KataGo uses 2) --forced-playouts-edges pass-drop|all (default" << endl;
    cout << "      pass-drop: edges that drop or wait on either board) --policy-target-pruning" << endl;
    cout << "      <bool> (prune the forced visits from the target and the move draw; default: on" << endl;
    cout << "      exactly when k > 0)" << endl;
    cout << "    --q-value-ratio 0.15 only (never used: the trainer blends, distill-train --search-q-blend)" << endl;
    cout << "    --resign-threshold <q> --resign-consecutive-plies <n> --resign-disable-fraction <x>" << endl;
    cout << "      (q < 0 resigns; resigned games keep their result but no moves-left target)" << endl;
    cout << "    --tree-reuse <bool> --tree-reuse-min-new-fraction <x> (keep the played move's subtree)" << endl;
    cout << "    --checkpoint-games <n> --resume <bool> (save every n games; pick up an interrupted run)" << endl;
    cout << "    --time-model flag|clock (clock: each game draws a lead and team move times)" << endl;
    cout << "    --level-start-fraction <x> --start-lead-min-ms <ms> --start-lead-max-ms <ms>" << endl;
    cout << "    --move-time-min-ms <ms> --move-time-max-ms <ms> (log-uniform; defaults 0.5, 100-10000, 100-3000)" << endl;
    cout << "    Wave 2 (docs/wave2_training.md; each implies --time-model clock):" << endl;
    cout << "    --durative-tree <bool> --real-joint-tree <bool> --sit-gate <bool> --sit-plane lead|always" << endl;
    cout << "    --flag-loss <bool> --instant-transfer <bool> --mate-race-by-landing <bool> --pass-cap-k <1..64>" << endl;
    cout << "    --base-mix <ms:w,...> (games on four seat clocks, base drawn per game; the lead" << endl;
    cout << "      options then give time odds) --seat-move-times <bool> (a move time per seat)" << endl;
    cout << "    --min-move-ms <ms> --lag-max-ms <ms> --pace-jitter <x> --sitoff-ms <ms>" << endl;
    cout << "      --pace-ema-alpha <x> (seat-clock games; defaults 100, 150, 0.25, 5000, 0.3)" << endl;
    cout << "    Wave 2c (docs/custom_engine_spec_v5_continuity.md; seat-clock games, --durative-tree true):" << endl;
    cout << "    --team-tree-reuse <bool> (each team keeps its tree between decisions and adopts the" << endl;
    cout << "      node the game reached, re-timed; self-play tops the root up to its budget)" << endl;
    cout << "    --team-tree-reuse-tolerance-ms <0..5000> (largest clock difference adopted; default 250)" << endl;
    cout << "    --joint-plans <bool> (below the root a team that acts plans its other on-turn seat's" << endl;
    cout << "      move in the same joint action; needs --durative-tree true only)" << endl;
    cout << "    --joint-plan-free-permille <0..1000> (prior share of decide-later; default 500)" << endl;
    cout << "    --plan-carry <bool> (the half of the chosen action for the team's on-turn seat that" << endl;
    cout << "      is not deciding is mixed into that seat's next search; needs --base-mix)" << endl;
    cout << "    --plan-carry-permille <0..1000> (prior weight of the carried move; default 300)" << endl;
    cout << "    --continuity <bool> (--team-tree-reuse, --joint-plans and --plan-carry together, with" << endl;
    cout << "      --own-pace-below-root and --blockable-check-not-mate)" << endl;
    cout << "    Diagnosis fixes (docs/wave2_engine.md, \"Diagnosis fixes\"; all off by default):" << endl;
    cout << "    --own-pace-below-root <bool> (below the root our seats act at their own SeatPaceMs, not" << endl;
    cout << "      the root budget; needs --durative-tree true)" << endl;
    cout << "    --wait-node-acting-eval <bool> (forced waits evaluated from the team that acts next, value" << endl;
    cout << "      negated; needs --durative-tree true)" << endl;
    cout << "    --collapse-wait-nodes <bool> (forced waits expanded inline without NN inference; needs" << endl;
    cout << "      --durative-tree true)" << endl;
    cout << "    --blockable-check-not-mate <bool> (a check a drop could block is never mate, as in the" << endl;
    cout << "      arena; any tree, also the game's own end check)" << endl;
    cout << "    --fifty-move-draw <bool> (false: no fifty-move draw, in the game or any tree; real rules)" << endl;
    cout << "    --sitoff-ms 0 (with --flag-loss true): no sit-off adjudication; only a flag ends a sit-off" << endl;
    cout << "    Spec v6, the hybrid (docs/wave2_engine.md \"Wave 2d\"; --durative-tree false, --base-mix):" << endl;
    cout << "    --hybrid-mode off|gate (gate: the v3 root may also sit, when it is behind and on turn on" << endl;
    cout << "      one board, to wait for the thinking opponent on the other; off by default)" << endl;
    cout << "    --hybrid <bool> (preset: true = --hybrid-mode gate, false = off)" << endl;
    cout << "    --hybrid-event-lands all|sit|none (depth-1 rule: the event seat must move below every" << endl;
    cout << "      root child, below the sit only, or never; default all)" << endl;
    cout << "    --hybrid-max-wait-ms <0..10000> --hybrid-min-clock-ms <0..600000> (defaults 1000, 3000)" << endl;
    cout << "    --hybrid-margin-permille <0..1000> --hybrid-pass-prior-permille <0..1000> (defaults 20, 150)" << endl;
    cout << "    tournament only: --hybrid-side both|contender|baseline (default both)" << endl;
    cout << "    Spec v7, pace and league (docs/custom_engine_spec_v7_league.md; selfplay, --base-mix; all off):" << endl;
    cout << "    --pace-k-min <k> --pace-k-max <k> (pace mode: each team draws k log-uniformly per game; a" << endl;
    cout << "      decision costs clock / k and searches --nodes x (ref / k) x clock / base; 0 = off)" << endl;
    cout << "    --pace-ref-k <k> --pace-min-nodes <n> --pace-max-nodes <n> (defaults 110, 200, 3200)" << endl;
    cout << "    --opponent-model <onnx> (league games: the opponent team searches with this network;" << endl;
    cout << "      only the learner team's decisions are written)" << endl;
    cout << "    --learner-team random|white|black (default random per game) --opponent-k <k> (fix the" << endl;
    cout << "      opponent team's pace in pace mode; 0 = drawn like the learner's)" << endl;
    cout << "    --opponent-stock-v3 <bool> (league opponent plays exact stock v3 rules/clock and may be" << endl;
    cout << "      narrow alongside a wide learner; default false)" << endl;
    cout << "    --think-policy <bool> (scale each search's budget, and in pace mode its cost, by the" << endl;
    cout << "      network's think_gain head; default false)" << endl;
    cout << "    --wait-head <bool> (add the network's \"wait\" output to each board's pass logit at" << endl;
    cout << "      every expansion, root and below; a network without it searches as before; default" << endl;
    cout << "      false; docs/time_strength_runs.md)" << endl;
    cout << "    --record-prior <bool> (HDST v4: every --distill-output record also stores the root's" << endl;
    cout << "      network prior per policy entry, for surprise weighting; default false)" << endl;
    cout << "    Search options (strength plan ranks 4, 11, 12; unset = as before; plain numbers):" << endl;
    cout << "    --cpuct-init <x> --cpuct-base <x> --fpu-reduction <x> --dynamic-fpu <bool>" << endl;
    cout << "    --policy-temperature <t> --variance-scaled-cpuct <bool> --variance-cpuct-scale <x>" << endl;
    cout << "      (default 0.85) --enhanced-checks <floor 0..1> --enhanced-checks-first-visit <bool>" << endl;
    cout << "      --root-epsilon-greedy <eps> (the learner team's searches; reanalyse takes them too)" << endl;
    cout << "  searchdiag         Root candidates of searches at several node budgets, per FEN" << endl;
    cout << "    --model <onnx> --fens <file> --output <jsonl> --budgets 50,200,800 --positions <n> --every <n>" << endl;
    cout << "  reanalyse [options] Re-search the roots of selfplay --record-state-output as HDST records" << endl;
    cout << "    --model <onnx> --states <jsonl> --output <dir> [--source-dst <dir|file> ..]" << endl;
    cout << "    --nodes <n> (0: the recorded budgets) --replay-noise <bool> --dirichlet <bool>" << endl;
    cout << "    --select <f> --skip-deep <bool> --parallel-engines <n> and the selfplay wave 2 options" << endl;
    cout << "    --forced-playouts-k <k> --forced-playouts-edges pass-drop|all --policy-target-pruning <bool>" << endl;
    cout << "      (the source run's; not in the state file)" << endl;
    cout << "    --wait-head <bool> (the source run's; default false) --record-prior <bool>" << endl;
    cout << "    and the selfplay search options (the source run's)" << endl;
    cout << "  gendistill [options] Generate HDST distillation data from teacher-policy games" << endl;
    cout << "    --model <onnx> --positions <n> --threads <n> --batch-size <n> --output <dir>" << endl;
    cout << "    --seed <n> --max-macro-plies <n> --chunk-positions <n> --random-move-prob <x> --fens <bool>" << endl;
    cout << "  tournament [options] Run a paired model-vs-model tournament" << endl;
    cout << "    --contender <onnx> --baseline <onnx> --games <even-n>" << endl;
    cout << "    --nodes <n> or --movetime <ms>" << endl;
    cout << "    --contender-batch-size <n> --baseline-batch-size <n>" << endl;
    cout << "    --output <dir> --seed <n> --max-macro-plies <n>" << endl;
    cout << "    --dirichlet-alpha <x> --dirichlet-epsilon <x>" << endl;
    cout << "    --contender-pw-coefficient <x> --baseline-pw-coefficient <x>" << endl;
    cout << "    --contender-pw-exponent <x> --baseline-pw-exponent <x>" << endl;
    cout << "    --contender-pw-mass <m0> --baseline-pw-mass <m0> (prior-mass widening; 0 = off)" << endl;
    cout << "    --{contender,baseline}-pw-mass-exponent <x> --{contender,baseline}-pw-mass-cap <x>" << endl;
    cout << "    --{contender,baseline}-root-pw-mass <m0> (-1 inherits internal target)" << endl;
    cout << "    --{contender,baseline}-pw-mass-normalize <bool> --{contender,baseline}-cpuct-init <x>" << endl;
    cout << "    --{contender,baseline}-puct-widening <bool> (also widen when the next action wins PUCT)" << endl;
    cout << "    --{contender,baseline}-submit-before-backup <bool> (send the next batch to the GPU before backing up)" << endl;
    cout << "    --{contender,baseline}-exact-edge-backup <bool> (first backup adds to the seed instead of storing over it)" << endl;
    cout << "    --{contender,baseline}-factored-fpu <k> (its FPU from shared-move siblings; 0 = off)" << endl;
    cout << "    --{contender,baseline}-fpu-reduction <x>" << endl;
    cout << "    --{contender,baseline}-policy-temperature <t> (search prior softmax temperature)" << endl;
    cout << "    --{contender,baseline}-wait-head <bool> (UseWaitHead) --{contender,baseline}-cpuct-base <x>" << endl;
    cout << "    --{contender,baseline}-{dynamic-fpu,variance-scaled-cpuct,enhanced-checks-first-visit} <bool>" << endl;
    cout << "    --{contender,baseline}-{variance-cpuct-scale,enhanced-checks,root-epsilon-greedy,draw-contempt} <x>" << endl;
    cout << "    --{contender,baseline}-forced-playouts-k <k> --{contender,baseline}-forced-playouts-edges pass-drop|all" << endl;
    cout << "    --{contender,baseline}-{mate-probe,frozen-race,conditional-mate-probe,certify-selected-move," << endl;
    cout << "      gumbel-root-search} <bool> --{contender,baseline}-internal-mate-probe off|telemetry|bias|certify|certifyonly" << endl;
    cout << "    --{contender,baseline}-smart-pruning-permille <0..5000>" << endl;
    cout << "    --{contender,baseline}-root-gumbel-{pool-size,initial-candidates,replenishment,max-round-visits} <n>" << endl;
    cout << "    --{contender,baseline}-root-gumbel-value-scale <x> (all: UCI's search options, unset = as before)" << endl;
    cout << "    --contender-threads <n> --baseline-threads <n> --positions <tsv>" << endl;
    cout << "    --contender-{mcgs,transpositions,root-mate-search,wdl-eval} <bool>" << endl;
    cout << "    --baseline-{mcgs,transpositions,root-mate-search,wdl-eval} <bool>" << endl;
    cout << "    --{contender,baseline}-{root-pw-coefficient,wdl-weight,moves-left-discount,q-value-weight,q-veto-delta} <x>" << endl;
    cout << "    --sprt-elo0 <x> --sprt-elo1 <x> [--sprt-alpha <x> --sprt-beta <x>]" << endl;
    cout << "    --resume <bool> (continue the same run's games.tsv in --output from its last whole pair)" << endl;
    cout << "    --time-model flag|clock and the selfplay clock options (drawn per opening pair)" << endl;
    cout << "    --{contender,baseline}-time-model flag|clock (flag: in a clocked game, search" << endl;
    cout << "      as if sitting whenever ahead were permanent, as a pre-clock engine does)" << endl;
    cout << "    the selfplay wave 2 options, for both sides (--durative-tree .. --pace-ema-alpha);" << endl;
    cout << "      with --base-mix, --movetime is also every seat's move time unless --seat-move-times" << endl;
}

int main(int argc, char* argv[]) {
    // Model discovery must be relative to the executable for release bundles;
    // chess GUIs commonly launch engines with an unrelated working directory.
    Stockfish::CommandLine::init(argc, argv);

    // Parse --log argument first (can appear anywhere)
    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "--help") == 0) || (strcmp(argv[i], "-h") == 0)) {
            printUsage(argv[0]);
            return EXIT_SUCCESS;
        }
        if (strcmp(argv[i], "--licenses") == 0) {
            const std::string_view licenses = embedded::licenses();
            if (licenses.empty()) {
                cout << "This build carries no license texts; see LICENSE files beside it "
                        "or https://github.com/aminwoo/hivemind" << endl;
            } else {
                cout << licenses;
            }
            return EXIT_SUCCESS;
        }
        if (strcmp(argv[i], "--log") == 0 && i + 1 < argc) {
            g_logLevel = parseLogLevel(argv[i + 1]);
            // Remove these args from consideration
            for (int j = i; j + 2 < argc; j++) {
                argv[j] = argv[j + 2];
            }
            argc -= 2;
            i--;  // Recheck this position
        }
    }

    // How many Engine instances to build: one per CUDA device, or a single
    // host engine on the portable backend. Handle --help first so packaged
    // GPU builds can be smoke-tested on CI hosts without an NVIDIA device.
    int deviceCount = 1;
#if defined(HIVEMIND_BACKEND_TENSORRT)
    deviceCount = 0;
    cudaError_t error_id = cudaGetDeviceCount(&deviceCount);
    if (error_id != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: "
                  << cudaGetErrorString(error_id) << std::endl;
        return EXIT_FAILURE;
    }
#endif

    init_fairy_stockfish();

    init_policy_index();

    // Check for benchmark flag
    if (argc > 1 && string(argv[1]) == "bench") {
        cout << "Running inference benchmark..." << endl;
        const int benchBatchSize = batch_size_argument(argc, argv);
        if (benchBatchSize <= 0) {
            return EXIT_FAILURE;
        }
        Engine engine(0, benchBatchSize);

        const std::string onnxFile = resolveModelPath(
            model_path_argument(argc, argv));
        if (onnxFile.empty()) {
            cerr << "No ONNX model found in ./models or ./engine/models" << endl;
            return EXIT_FAILURE;
        }
        const std::string engineFile = getEnginePath(onnxFile, "fp16", benchBatchSize, 0, "v3");
        
        if (!engine.loadNetwork(onnxFile, engineFile)) {
            cerr << "Failed to load engine" << endl;
            return EXIT_FAILURE;
        }
        
        int iterations = optional_count_argument(argc, argv, 1000);
        benchmark_inference(engine, iterations);
        return EXIT_SUCCESS;
    }

    if (argc > 1 && string(argv[1]) == "searchdiag") {
        SearchDiagConfig config;
        string modelPath;
        try {
            for (int i = 2; i + 1 < argc; i += 2) {
                const string option = argv[i];
                const string value = argv[i + 1];
                if (option == "--model" || option == "--network") modelPath = value;
                else if (option == "--fens") config.fenFile = value;
                else if (option == "--output") config.outputFile = value;
                else if (option == "--positions") config.positions = stoull(value);
                else if (option == "--every") config.every = stoull(value);
                else if (option == "--budgets") {
                    config.budgets.clear();
                    stringstream budgets(value);
                    for (string budget; getline(budgets, budget, ',');) config.budgets.push_back(stoull(budget));
                }
                else throw invalid_argument("Unknown searchdiag option: " + option);
            }
            if (config.fenFile.empty() || config.outputFile.empty() || config.budgets.empty()) {
                throw invalid_argument("--fens, --output and --budgets are required");
            }
        } catch (const exception& error) {
            cerr << "Invalid searchdiag arguments: " << error.what() << endl;
            return EXIT_FAILURE;
        }
        const string onnxFile = resolveModelPath(modelPath);
        Engine engine(0, SearchParams::BATCH_SIZE);
        if (onnxFile.empty()
            || !engine.loadNetwork(onnxFile, getEnginePath(onnxFile, "fp16", SearchParams::BATCH_SIZE, 0, "v3"))) {
            cerr << "Failed to load a network" << endl;
            return EXIT_FAILURE;
        }
        try {
            return run_search_diag(engine, config);
        } catch (const exception& error) {
            cerr << "searchdiag failed: " << error.what() << endl;
            return EXIT_FAILURE;
        }
    }

    // Check for perft benchmark flag
    if (argc > 1 && string(argv[1]) == "perft") {
        int depth = optional_count_argument(argc, argv, 5);
        benchmark_movegen(depth);
        return EXIT_SUCCESS;
    }

    if (argc > 1 && string(argv[1]) == "selfplay") {
        SelfPlayConfig config;
        filesystem::path modelPath;
        filesystem::path opponentPath;
        try {
            for (int i = 2; i < argc; ++i) {
                const string option = argv[i];
                if (i + 1 >= argc) {
                    throw invalid_argument("Missing value for " + option);
                }
                const string value = argv[++i];
                if (option == "--games") config.games = stoull(value);
                else if (option == "--nodes") config.nodes = stoull(value);
                else if (option == "--model" || option == "--network") modelPath = value;
                else if (option == "--output") config.outputDirectory = value;
                else if (option == "--seed") config.seed = stoull(value);
                else if (option == "--max-macro-plies") config.maxMacroPlies = stoull(value);
                else if (option == "--raw-policy-mean-macro-plies") config.rawPolicyMeanMacroPlies = stod(value);
                else if (option == "--raw-policy-max-macro-plies") config.rawPolicyMaxMacroPlies = stoull(value);
                else if (option == "--raw-policy-high-temp-probability") config.rawPolicyHighTemperatureProbability = stod(value);
                else if (option == "--mcts-temperature") config.mctsTemperature = stod(value);
                else if (option == "--mcts-temperature-decay") config.mctsTemperatureDecay = stod(value);
                else if (option == "--mcts-temperature-plies") config.mctsTemperaturePlies = stoull(value);
                else if (option == "--resign-threshold") config.resignThreshold = stof(value);
                else if (option == "--resign-consecutive-plies") config.resignConsecutivePlies = stoull(value);
                else if (option == "--resign-disable-fraction") config.resignDisableFraction = stod(value);
                else if (option == "--q-value-ratio") {
                    // Dead flag (strength plan rank 5): refuse what it cannot do.
                    config.qValueRatio = stod(value);
                    if (config.qValueRatio != Q_VALUE_RATIO_UNUSED) {
                        throw invalid_argument(
                            "--q-value-ratio is not used by selfplay: records keep root Q and the"
                            " outcome apart; blend them in training (distill-train --search-q-blend)");
                    }
                }
                else if (config.forced.parse(option, value)) {}
                else if (option == "--node-random-factor") config.nodeRandomFactor = stod(value);
                else if (option == "--fairy-stockfish-mate-nodes") config.fairyStockfishMateNodes = stoull(value);
                else if (option == "--chunk-samples") config.chunkSamples = stoull(value);
                else if (option == "--distill-output") config.distillOutputDirectory = value;
                else if (option == "--root-scans") config.rootScans = parse_bool_argument(value);
                else if (option == "--tree-reuse") config.treeReuse = parse_bool_argument(value);
                else if (option == "--tree-reuse-min-new-fraction") config.treeReuseMinNewFraction = stod(value);
                else if (option == "--checkpoint-games") config.checkpointGames = stoull(value);
                else if (option == "--resume") config.resume = parse_bool_argument(value);
                else if (option == "--parallel-games") config.parallelGames = stoull(value);
                else if (option == "--training-chunks") config.writeTrainingChunks = parse_bool_argument(value);
                else if (option == "--distill-chunk-positions") config.distillChunkPositions = stoull(value);
                else if (option == "--dirichlet-alpha") config.dirichletAlpha = stof(value);
                else if (option == "--dirichlet-epsilon") config.dirichletEpsilon = stof(value);
                else if (option == "--batch-size") config.batchSize = stoi(value);
                // Playout cap (docs/search_balance.md section 6), off by default.
                else if (option == "--deep-fraction") config.deepFraction = stod(value);
                else if (option == "--deep-multiplier") config.deepMultiplier = stoull(value);
                else if (option == "--fast-nodes") config.fastNodes = stoull(value);
                else if (option == "--fast-policy-mask") config.fastPolicyMask = parse_bool_argument(value) ? 1 : 0;
                else if (option == "--fast-dirichlet") config.fastDirichlet = parse_bool_argument(value);
                else if (option == "--deep-dirichlet") config.deepDirichlet = parse_bool_argument(value);
                else if (option == "--cap-seed-salt") config.capSeedSalt = stoull(value, nullptr, 0);
                else if (option == "--record-state-output") config.recordStateOutput = value;
                // Spec v7 pace mode, league games and the think policy, off by default.
                else if (option == "--pace-k-min") config.pace.kMin = stoi(value);
                else if (option == "--pace-k-max") config.pace.kMax = stoi(value);
                else if (option == "--pace-ref-k") config.pace.refK = stod(value);
                else if (option == "--pace-min-nodes") config.pace.minNodes = stoull(value);
                else if (option == "--pace-max-nodes") config.pace.maxNodes = stoull(value);
                else if (option == "--opponent-model") opponentPath = value;
                else if (option == "--opponent-k") config.opponentK = stoi(value);
                else if (option == "--opponent-stock-v3") config.opponentStockV3 = parse_bool_argument(value);
                else if (option == "--think-policy") config.thinkPolicy = parse_bool_argument(value);
                else if (option == "--wait-head") config.waitHead = parse_bool_argument(value);
                else if (option == "--record-prior") config.recordPrior = parse_bool_argument(value);
                else if (parse_selfplay_search_knob(option, value, config.search)) {}
                else if (option == "--learner-team") {
                    if (value == "random") config.learnerTeam = -1;
                    else if (value == "white") config.learnerTeam = 0;
                    else if (value == "black") config.learnerTeam = 1;
                    else throw invalid_argument("--learner-team expects random/white/black, got: " + value);
                }
                else if (parse_clock_option(option, value, config.clockModel, config.clock)) {}
                else if (parse_wave2_option(option, value, config.wave2)) {}
                else throw invalid_argument("Unknown selfplay option: " + option);
            }
            config.clock.validate();
            config.wave2.validate();
            config.forced.validate();
            if (config.wave2.seat_clocks() || config.wave2.changes_search()) {
                // Every wave 2 option is a clock-model option.
                config.clockModel = true;
            }
            if (config.wave2.seat_clocks() && config.treeReuse) {
                // The exact-hash reuse never matches a seat clock; wave 2c's
                // --team-tree-reuse is the one for these games.
                throw invalid_argument("--tree-reuse does not apply to seat-clock games (--base-mix);"
                                       " see --team-tree-reuse");
            }
        } catch (const exception& error) {
            cerr << "Invalid selfplay arguments: " << error.what() << endl;
            return EXIT_FAILURE;
        }

        const string onnxFile = resolveModelPath(modelPath.string());
        if (onnxFile.empty()) {
            cerr << "No ONNX model found; pass --model <onnx>" << endl;
            return EXIT_FAILURE;
        }
        vector<unique_ptr<Engine>> ownedEngines;
        vector<Engine*> engines;
        if (config.batchSize < 1 || config.batchSize > 1024) {
            cerr << "Self-play batch size must be between 1 and 1024" << endl;
            return EXIT_FAILURE;
        }
        // With parallel games, every game gets its own engine (and so its own
        // execution contexts) on each device.
        const size_t enginesPerDevice = std::max<size_t>(1, config.parallelGames);
        for (int deviceId = 0; deviceId < deviceCount; ++deviceId) {
            for (size_t copy = 0; copy < enginesPerDevice; ++copy) {
                auto engine = make_unique<Engine>(deviceId, config.batchSize);
                const string engineFile = getEnginePath(
                    onnxFile, "fp16", config.batchSize, deviceId, "v3");
                if (!engine->loadNetwork(onnxFile, engineFile)) {
                    cerr << "Failed to load engine on device " << deviceId << endl;
                    return EXIT_FAILURE;
                }
                engines.push_back(engine.get());
                ownedEngines.push_back(std::move(engine));
            }
        }
        if (engines.empty()) {
            cerr << "Failed to load an engine on any CUDA device" << endl;
            return EXIT_FAILURE;
        }
        // Spec v7 league games: the opponent's network, one engine beside each main engine.
        vector<Engine*> opponentEngines;
        if (!opponentPath.empty()) {
            if (!filesystem::is_regular_file(opponentPath)) {
                cerr << "Opponent model not found: " << opponentPath << endl;
                return EXIT_FAILURE;
            }
            for (int deviceId = 0; deviceId < deviceCount; ++deviceId) {
                for (size_t copy = 0; copy < enginesPerDevice; ++copy) {
                    auto engine = make_unique<Engine>(deviceId, config.batchSize);
                    const string engineFile = getEnginePath(
                        opponentPath.string(), "fp16", config.batchSize, deviceId, "v3");
                    if (!engine->loadNetwork(opponentPath.string(), engineFile)) {
                        cerr << "Failed to load the opponent engine on device " << deviceId << endl;
                        return EXIT_FAILURE;
                    }
                    opponentEngines.push_back(engine.get());
                    ownedEngines.push_back(std::move(engine));
                }
            }
            if (opponentEngines.size() != engines.size()) {
                cerr << "Failed to load an opponent engine beside every engine" << endl;
                return EXIT_FAILURE;
            }
            cout << "League self-play against " << opponentPath.string() << endl;
        }
        cout << "Self-play using " << engines.size() << " inference engine(s)" << endl;
        cout << "Fairy-Stockfish mate search "
             << (config.fairyStockfishMateNodes > 0
                 ? "enabled (" + to_string(config.fairyStockfishMateNodes)
                   + " nodes per searched position)"
                 : "disabled")
             << endl;
        try {
            return run_selfplay(engines, config, opponentEngines);
        } catch (const exception& error) {
            cerr << "Self-play failed: " << error.what() << endl;
            return EXIT_FAILURE;
        }
    }

    if (argc > 1 && string(argv[1]) == "reanalyse") {
        // docs/search_balance.md section 6: re-search the roots a self-play
        // run dumped with --record-state-output and write HDST records.
        ReanalyseConfig config;
        filesystem::path modelPath;
        size_t parallelEngines = 1;
        int batchSize = SearchParams::BATCH_SIZE;
        try {
            for (int i = 2; i < argc; ++i) {
                const string option = argv[i];
                if (i + 1 >= argc) {
                    throw invalid_argument("Missing value for " + option);
                }
                const string value = argv[++i];
                if (option == "--model" || option == "--network") modelPath = value;
                else if (option == "--states") config.statesFile = value;
                else if (option == "--source-dst") {
                    const filesystem::path source = value;
                    if (filesystem::is_directory(source)) {
                        vector<filesystem::path> files;
                        for (const auto& entry : filesystem::directory_iterator(source)) {
                            if (entry.path().extension() == ".dst") {
                                files.push_back(entry.path());
                            }
                        }
                        sort(files.begin(), files.end());
                        config.sourceFiles.insert(config.sourceFiles.end(), files.begin(), files.end());
                    } else {
                        config.sourceFiles.push_back(source);
                    }
                }
                else if (option == "--output") config.outputDirectory = value;
                else if (option == "--nodes") config.nodes = stoull(value);
                else if (option == "--replay-noise") config.replayNoise = parse_bool_argument(value);
                else if (option == "--dirichlet") config.dirichlet = parse_bool_argument(value);
                else if (option == "--dirichlet-alpha") config.dirichletAlpha = stof(value);
                else if (option == "--dirichlet-epsilon") config.dirichletEpsilon = stof(value);
                else if (option == "--select") config.select = stod(value);
                else if (option == "--select-salt") config.selectSalt = stoull(value, nullptr, 0);
                else if (option == "--skip-deep") config.skipDeep = parse_bool_argument(value);
                else if (option == "--fairy-stockfish-mate-nodes") config.fairyStockfishMateNodes = stoull(value);
                else if (option == "--root-scans") config.rootScans = parse_bool_argument(value);
                else if (option == "--distill-chunk-positions") config.chunkPositions = stoull(value);
                else if (option == "--parallel-engines") parallelEngines = stoull(value);
                else if (option == "--batch-size") batchSize = stoi(value);
                else if (parse_wave2_option(option, value, config.wave2)) {}
                else if (config.forced.parse(option, value)) {}
                else if (option == "--wait-head") config.waitHead = parse_bool_argument(value);
                else if (option == "--record-prior") config.recordPrior = parse_bool_argument(value);
                else if (parse_selfplay_search_knob(option, value, config.search)) {}
                else throw invalid_argument("Unknown reanalyse option: " + option);
            }
            config.wave2.validate();
            config.forced.validate();
            if (config.statesFile.empty() || config.outputDirectory.empty()) {
                throw invalid_argument("reanalyse needs --states and --output");
            }
            if (parallelEngines < 1 || batchSize < 1 || batchSize > 1024) {
                throw invalid_argument("--parallel-engines and --batch-size must be positive");
            }
        } catch (const exception& error) {
            cerr << "Invalid reanalyse arguments: " << error.what() << endl;
            return EXIT_FAILURE;
        }
        const string onnxFile = resolveModelPath(modelPath.string());
        if (onnxFile.empty()) {
            cerr << "No ONNX model found; pass --model <onnx>" << endl;
            return EXIT_FAILURE;
        }
        vector<unique_ptr<Engine>> ownedEngines;
        vector<Engine*> engines;
        for (int deviceId = 0; deviceId < deviceCount; ++deviceId) {
            for (size_t copy = 0; copy < parallelEngines; ++copy) {
                auto engine = make_unique<Engine>(deviceId, batchSize);
                const string engineFile = getEnginePath(onnxFile, "fp16", batchSize, deviceId, "v3");
                if (!engine->loadNetwork(onnxFile, engineFile)) {
                    cerr << "Failed to load engine on device " << deviceId << endl;
                    return EXIT_FAILURE;
                }
                engines.push_back(engine.get());
                ownedEngines.push_back(std::move(engine));
            }
        }
        if (engines.empty()) {
            cerr << "Failed to load an engine on any device" << endl;
            return EXIT_FAILURE;
        }
        try {
            return run_reanalyse(engines, config);
        } catch (const exception& error) {
            cerr << "reanalyse failed: " << error.what() << endl;
            return EXIT_FAILURE;
        }
    }

    if (argc > 1 && string(argv[1]) == "gendistill") {
        TeacherDataConfig config;
        filesystem::path modelPath;
        int batchSize = 256;
        try {
            for (int i = 2; i < argc; ++i) {
                const string option = argv[i];
                if (i + 1 >= argc) {
                    throw invalid_argument("Missing value for " + option);
                }
                const string value = argv[++i];
                if (option == "--positions") config.positions = stoull(value);
                else if (option == "--threads") config.threads = stoull(value);
                else if (option == "--model" || option == "--network") modelPath = value;
                else if (option == "--output") config.outputDirectory = value;
                else if (option == "--seed") config.seed = stoull(value);
                else if (option == "--max-macro-plies") config.maxMacroPlies = stoull(value);
                else if (option == "--chunk-positions") config.chunkPositions = stoull(value);
                else if (option == "--random-move-prob") config.randomMoveProbability = stod(value);
                else if (option == "--fens") config.writeFens = parse_bool_argument(value);
                else if (option == "--batch-size") batchSize = stoi(value);
                else throw invalid_argument("Unknown gendistill option: " + option);
            }
            if (batchSize < 1 || batchSize > 1024) {
                throw invalid_argument("--batch-size must be between 1 and 1024");
            }
        } catch (const exception& error) {
            cerr << "Invalid gendistill arguments: " << error.what() << endl;
            return EXIT_FAILURE;
        }
        const string onnxFile = resolveModelPath(modelPath.string());
        if (onnxFile.empty()) {
            cerr << "No ONNX model found; pass --model <onnx>" << endl;
            return EXIT_FAILURE;
        }
        Engine engine(0, batchSize);
        if (!engine.loadNetwork(onnxFile, getEnginePath(onnxFile, "fp16", batchSize, 0, "v3"))) {
            cerr << "Failed to load engine" << endl;
            return EXIT_FAILURE;
        }
        try {
            return run_teacher_data(engine, config);
        } catch (const exception& error) {
            cerr << "gendistill failed: " << error.what() << endl;
            return EXIT_FAILURE;
        }
    }

    // dumpplanes writes the network input planes of FEN lines (float32,
    // N x 78 x 8 x 8, or N x 74 x 8 x 8 with --legacy-planes for a network
    // from before the clock planes) with the engine's own encoder:
    // calibration data for scripts/quantize_int8.py. --wide-planes true
    // writes N x 130 x 8 x 8 (wave 2b); a line may then carry three more
    // fields, ";<Aw> <Ab> <Bw> <Bb> clocks ms;<ea> <eb> ms since the last
    // landing on A and B;<SeatArrivalsMs value>", and the position is
    // encoded on a wide durative clock rooted for the team (lead from the
    // clocks, both teams at 100 ms a move). Without them: the flag as
    // above and no timing (only the presence planes of the extras set).
    if (argc > 1 && string(argv[1]) == "dumpplanes") {
        string fenFile, outputFile;
        size_t every = 1;
        size_t limit = 0;
        bool legacyPlanes = false;
        bool widePlanes = false;
        for (int i = 2; i + 1 < argc; i += 2) {
            const string option = argv[i];
            if (option == "--fens") fenFile = argv[i + 1];
            else if (option == "--output") outputFile = argv[i + 1];
            else if (option == "--every") every = max<size_t>(1, stoull(argv[i + 1]));
            else if (option == "--limit") limit = stoull(argv[i + 1]);
            else if (option == "--legacy-planes") legacyPlanes = parse_bool_argument(argv[i + 1]);
            else if (option == "--wide-planes") widePlanes = parse_bool_argument(argv[i + 1]);
            else {
                cerr << "Unknown option " << option << endl;
                return EXIT_FAILURE;
            }
        }
        ifstream fens(fenFile);
        ofstream out(outputFile, ios::binary);
        if (!fens || !out) {
            cerr << "Usage: dumpplanes --fens <file> --output <file> [--every n] [--limit n]"
                    " [--legacy-planes <bool>] [--wide-planes <bool>]" << endl;
            return EXIT_FAILURE;
        }
        vector<float> planes(NB_INPUT_VALUES());
        vector<float> legacy(NB_LEGACY_INPUT_CHANNELS * BOARD_HEIGHT * BOARD_WIDTH);
        vector<float> wide(NB_WIDE_INPUT_CHANNELS * BOARD_HEIGHT * BOARD_WIDTH);
        size_t index = 0;
        size_t written = 0;
        for (string line; getline(fens, line) && (limit == 0 || written < limit); ++index) {
            if (index % every != 0) {
                continue;
            }
            vector<string> fields;
            stringstream stream(line);
            for (string field; getline(stream, field, ';');) {
                fields.push_back(field);
            }
            // An empty arrivals field leaves no seventh field.
            if (widePlanes && fields.size() == 6) {
                fields.emplace_back();
            }
            if (fields.size() != 4 && !(widePlanes && fields.size() == 7)) {
                continue;
            }
            Board board;
            board.set(fields[0] + "|" + fields[1]);
            const Stockfish::Color team = fields[2] == "w" ? Stockfish::WHITE : Stockfish::BLACK;
            const vector<float>* written_planes = &planes;
            if (widePlanes) {
                TimeState time = TimeState::legacy(team, fields[3] == "1");
                if (fields.size() == 7) {
                    DurativeConfig config;
                    config.wideInputs = true;
                    istringstream clocks(fields[4]);
                    for (int32_t& clock : config.seatClocksMs) clocks >> clock;
                    istringstream elapsed(fields[5]);
                    for (int32_t& ms : config.boardElapsedMs) elapsed >> ms;
                    if (!parse_seat_arrivals(fields[6], config.recentLandings)) {
                        cerr << "Bad arrivals field: " << fields[6] << endl;
                        return EXIT_FAILURE;
                    }
                    time = TimeState::durative(TimeState::clocked(team, 0).with_sit_gate(false), team,
                                               board.side_to_move(BOARD_A),
                                               board.side_to_move(BOARD_B), config);
                }
                board_to_wide_planes(board, wide.data(), team, time);
                written_planes = &wide;
            } else {
                board_to_planes(board, planes.data(), team, fields[3] == "1");
            }
            if (legacyPlanes && !widePlanes) {
                drop_clock_planes(planes.data(), legacy.data(), 1);
                written_planes = &legacy;
            }
            out.write(reinterpret_cast<const char*>(written_planes->data()),
                      static_cast<streamsize>(written_planes->size() * sizeof(float)));
            ++written;
        }
        cout << "wrote " << written << " positions to " << outputFile << endl;
        return EXIT_SUCCESS;
    }

    if (argc > 1 && string(argv[1]) == "tournament") {
        TournamentConfig config;
        filesystem::path contenderPath;
        // Each side searches on the game's time model unless told otherwise.
        string contenderTimeModel, baselineTimeModel;
        filesystem::path baselinePath;
        try {
            for (int i = 2; i < argc; ++i) {
                const string option = argv[i];
                if (i + 1 >= argc) {
                    throw invalid_argument("Missing value for " + option);
                }
                const string value = argv[++i];
                if (option == "--games") config.games = stoull(value);
                else if (option == "--nodes") {
                    config.nodes = stoull(value);
                    config.moveTimeMs = 0;
                }
                else if (option == "--movetime") {
                    config.moveTimeMs = stoi(value);
                    config.nodes = 0;
                }
                else if (option == "--contender-batch-size") config.contenderBatchSize = stoi(value);
                else if (option == "--baseline-batch-size") config.baselineBatchSize = stoi(value);
                else if (option == "--contender-time-model" || option == "--baseline-time-model") {
                    if (value != "flag" && value != "clock") {
                        throw invalid_argument(option + " must be flag or clock");
                    }
                    (option == "--contender-time-model"
                        ? contenderTimeModel : baselineTimeModel) = value;
                }
                else if (option == "--contender-threads") config.contenderThreads = stoi(value);
                else if (option == "--baseline-threads") config.baselineThreads = stoi(value);
                else if (option == "--contender") contenderPath = value;
                else if (option == "--baseline") baselinePath = value;
                else if (option == "--output") config.outputDirectory = value;
                else if (option == "--positions") config.positionsFile = value;
                else if (option == "--seed") config.seed = stoull(value);
                else if (option == "--max-macro-plies") config.maxMacroPlies = stoull(value);
                else if (option == "--dirichlet-alpha") config.dirichletAlpha = stof(value);
                else if (option == "--dirichlet-epsilon") config.dirichletEpsilon = stof(value);
                else if (option == "--contender-pw-coefficient") {
                    config.contenderPwCoefficient = stof(value);
                    config.contenderRootPwCoefficient = config.contenderPwCoefficient;
                }
                else if (option == "--baseline-pw-coefficient") {
                    config.baselinePwCoefficient = stof(value);
                    config.baselineRootPwCoefficient = config.baselinePwCoefficient;
                }
                else if (option == "--contender-root-pw-coefficient") config.contenderRootPwCoefficient = stof(value);
                else if (option == "--baseline-root-pw-coefficient") config.baselineRootPwCoefficient = stof(value);
                else if (option == "--contender-pw-exponent") config.contenderPwExponent = stof(value);
                else if (option == "--baseline-pw-exponent") config.baselinePwExponent = stof(value);
                else if (option == "--contender-pw-mass") config.contenderPwMassStart = stof(value);
                else if (option == "--baseline-pw-mass") config.baselinePwMassStart = stof(value);
                else if (option == "--contender-pw-mass-exponent") config.contenderPwMassExponent = stof(value);
                else if (option == "--baseline-pw-mass-exponent") config.baselinePwMassExponent = stof(value);
                else if (option == "--contender-pw-mass-cap") config.contenderPwMassCap = stof(value);
                else if (option == "--baseline-pw-mass-cap") config.baselinePwMassCap = stof(value);
                else if (option == "--contender-root-pw-mass") config.contenderRootPwMassStart = stof(value);
                else if (option == "--baseline-root-pw-mass") config.baselineRootPwMassStart = stof(value);
                else if (option == "--contender-pw-mass-normalize") config.contenderPwMassNormalize = parse_bool_argument(value);
                else if (option == "--baseline-pw-mass-normalize") config.baselinePwMassNormalize = parse_bool_argument(value);
                else if (option == "--contender-puct-widening") config.contenderPuctWidening = parse_bool_argument(value);
                else if (option == "--baseline-puct-widening") config.baselinePuctWidening = parse_bool_argument(value);
                else if (option == "--contender-submit-before-backup") config.contenderSubmitBeforeBackup = parse_bool_argument(value);
                else if (option == "--baseline-submit-before-backup") config.baselineSubmitBeforeBackup = parse_bool_argument(value);
                else if (option == "--contender-exact-edge-backup") config.contenderExactEdgeBackup = parse_bool_argument(value);
                else if (option == "--baseline-exact-edge-backup") config.baselineExactEdgeBackup = parse_bool_argument(value);
                else if (option == "--contender-factored-fpu") config.contenderFactoredFpuVisits = stof(value);
                else if (option == "--baseline-factored-fpu") config.baselineFactoredFpuVisits = stof(value);
                else if (option == "--contender-fpu-reduction") config.contenderFpuReduction = stof(value);
                else if (option == "--baseline-fpu-reduction") config.baselineFpuReduction = stof(value);
                else if (option == "--contender-policy-temperature") config.contenderPolicyTemperature = stof(value);
                else if (option == "--baseline-policy-temperature") config.baselinePolicyTemperature = stof(value);
                else if (option == "--contender-cpuct-init") config.contenderCpuctInit = stof(value);
                else if (option == "--baseline-cpuct-init") config.baselineCpuctInit = stof(value);
                else if (option == "--contender-mcgs") config.contenderMcgs = parse_bool_argument(value);
                else if (option == "--baseline-mcgs") config.baselineMcgs = parse_bool_argument(value);
                else if (option == "--contender-transpositions") config.contenderTranspositions = parse_bool_argument(value);
                else if (option == "--baseline-transpositions") config.baselineTranspositions = parse_bool_argument(value);
                else if (option == "--contender-root-mate-search") config.contenderRootMateSearch = parse_bool_argument(value);
                else if (option == "--baseline-root-mate-search") config.baselineRootMateSearch = parse_bool_argument(value);
                else if (option == "--contender-wdl-eval") config.contenderWdlEval = parse_bool_argument(value);
                else if (option == "--baseline-wdl-eval") config.baselineWdlEval = parse_bool_argument(value);
                else if (option == "--contender-wdl-weight") config.contenderWdlWeight = stof(value);
                else if (option == "--baseline-wdl-weight") config.baselineWdlWeight = stof(value);
                else if (option == "--contender-moves-left-discount") config.contenderMovesLeftDiscount = stof(value);
                else if (option == "--baseline-moves-left-discount") config.baselineMovesLeftDiscount = stof(value);
                else if (option == "--contender-q-value-weight") config.contenderQValueWeight = stof(value);
                else if (option == "--baseline-q-value-weight") config.baselineQValueWeight = stof(value);
                else if (option == "--contender-q-veto-delta") config.contenderQVetoDelta = stof(value);
                else if (option == "--baseline-q-veto-delta") config.baselineQVetoDelta = stof(value);
                else if (option == "--sprt-elo0") config.sprtElo0 = stod(value);
                else if (option == "--sprt-elo1") config.sprtElo1 = stod(value);
                else if (option == "--sprt-alpha") config.sprtAlpha = stod(value);
                else if (option == "--sprt-beta") config.sprtBeta = stod(value);
                else if (option == "--resume") config.resume = parse_bool_argument(value);
                else if (option == "--hybrid-side") {
                    if (value != "both" && value != "contender" && value != "baseline") {
                        throw invalid_argument("--hybrid-side must be both, contender or baseline");
                    }
                    config.hybridSide = value;
                }
                else if (parse_side_search_knob(option, value, config.contenderKnobs,
                                                config.baselineKnobs)) {}
                else if (parse_clock_option(option, value, config.clockModel, config.clock)) {}
                else if (parse_wave2_option(option, value, config.wave2)) {}
                else throw invalid_argument("Unknown tournament option: " + option);
            }
            config.clock.validate();
            config.wave2.validate();
            if (config.wave2.seat_clocks() || config.wave2.changes_search()) {
                config.clockModel = true;
            }
            // A side can search the flag model inside a clocked game, but a
            // flag game has no clock for a side to search on.
            if (!config.clockModel
                && (contenderTimeModel == "clock" || baselineTimeModel == "clock")) {
                throw invalid_argument(
                    "a side's time model can be clock only with --time-model clock");
            }
            config.contenderFlagSearch = contenderTimeModel == "flag";
            config.baselineFlagSearch = baselineTimeModel == "flag";
            for (int i = 2; i + 1 < argc; i += 2) {
                if (string(argv[i]) != "--resume") {
                    config.commandLine += string(argv[i]) + ' ' + argv[i + 1] + ' ';
                }
            }
        } catch (const exception& error) {
            cerr << "Invalid tournament arguments: " << error.what() << endl;
            return EXIT_FAILURE;
        }
        if (contenderPath.empty() || baselinePath.empty()) {
            cerr << "Tournament requires --contender <onnx> and --baseline <onnx>" << endl;
            return EXIT_FAILURE;
        }

        auto contender = make_unique<Engine>(0, config.contenderBatchSize);
        const string contenderEngine = getEnginePath(
            contenderPath.string(), "fp16", config.contenderBatchSize, 0, "v3");
        if (!contender->loadNetwork(contenderPath.string(), contenderEngine)) {
            cerr << "Failed to load contender model" << endl;
            return EXIT_FAILURE;
        }
        auto baseline = make_unique<Engine>(0, config.baselineBatchSize);
        const string baselineEngine = getEnginePath(
            baselinePath.string(), "fp16", config.baselineBatchSize, 0, "v3");
        if (!baseline->loadNetwork(baselinePath.string(), baselineEngine)) {
            cerr << "Failed to load baseline model" << endl;
            return EXIT_FAILURE;
        }
        config.contenderModelSignature = computeFileSignature(
            contenderPath.string(), "hivemind-tournament-model");
        config.baselineModelSignature = computeFileSignature(
            baselinePath.string(), "hivemind-tournament-model");
        try {
            const string contenderName =
                contenderPath.stem().string() + "-b" + std::to_string(config.contenderBatchSize);
            const string baselineName =
                baselinePath.stem().string() + "-b" + std::to_string(config.baselineBatchSize);
            return run_tournament(
                contender.get(), baseline.get(), contenderName, baselineName, config);
        } catch (const exception& error) {
            cerr << "Tournament failed: " << error.what() << endl;
            return EXIT_FAILURE;
        }
    }

    filesystem::path modelPath;
    int uciBatchSize = SearchParams::BATCH_SIZE;
    try {
        for (int i = 1; i < argc; ++i) {
            const string option = argv[i];
            if (option != "--model" && option != "--network"
                && option != "--batch-size") {
                throw invalid_argument("Unknown UCI option: " + option);
            }
            if (i + 1 >= argc) {
                throw invalid_argument("Missing value for " + option);
            }
            const string value = argv[++i];
            if (option == "--batch-size") {
                uciBatchSize = stoi(value);
                if (uciBatchSize < 1 || uciBatchSize > 1024) {
                    throw invalid_argument("--batch-size must be between 1 and 1024");
                }
            } else {
                modelPath = value;
            }
        }
    } catch (const exception& error) {
        cerr << "Invalid UCI arguments: " << error.what() << endl;
        return EXIT_FAILURE;
    }

    UCI uci;
    std::vector<int> deviceIds(deviceCount);
    iota(deviceIds.begin(), deviceIds.end(), 0);

    std::cout << "Hivemind " << HIVEMIND_VERSION << std::endl;

    if (!uci.initializeEngines(deviceIds, modelPath.string(), uciBatchSize)) {
        return EXIT_FAILURE;
    }
    uci.loop();
}
