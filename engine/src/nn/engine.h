#pragma once

#include "nn/backend_compat.h"

#if defined(HIVEMIND_BACKEND_TENSORRT)
#include <NvInfer.h>
#include <NvOnnxParser.h>
#endif

#include <cstdint>
#include <iostream>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "environment/constants.h"
#include "search/search_params.h"

#if defined(HIVEMIND_BACKEND_TENSORRT)
/**
 * @brief Simple Logger implementation for TensorRT.
 */
class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        const std::string_view message = msg ? msg : "";
        const bool isProfileZeroMetadataWarning =
            message.find("only returns results for profile 0") != std::string_view::npos &&
            (message.find("getTensorVectorizedDim") != std::string_view::npos ||
             message.find("getTensorComponentsPerElement") != std::string_view::npos);
        if (isProfileZeroMetadataWarning) {
            return;
        }
        // Only log warnings and errors to reduce console noise during high-speed inference
        if (severity <= Severity::kWARNING) {
            std::cerr << (severity == Severity::kERROR ? "[ERROR] " : "[WARNING] ") << msg << std::endl;
        }
    }
};
#endif

/**
 * @brief Neural network inference wrapper.
 *
 * Two backends implement this interface and the search code cannot tell them
 * apart:
 *   * TensorRT (engine.cc)      — FP16, CUDA graphs, pinned async streams.
 *   * ONNX Runtime (engine_ort.cc) — FP16/FP32, portable CPU runtime, or the
 *     Apple GPU through Core ML on macOS.
 *
 * Both honour the same contract: `enqueueInferenceHalf` starts one batch for a
 * worker and returns immediately, `synchronizeInferenceHalf` waits for it and
 * hands back pointers into engine-owned buffers that stay valid until that
 * worker's next call.
 */
class Engine {
public:
    struct HalfInferenceOutputs {
        const __half* value = nullptr;
        const __half* policyA = nullptr;
        const __half* policyB = nullptr;
        const __half* wdl = nullptr;
        const __half* movesLeft = nullptr;
        const __half* jointFactorsA = nullptr;
        const __half* jointFactorsB = nullptr;
        size_t jointFactorRank = 0;
        // Wave 2b arrivals head (NB_ARRIVALS_VALUES per position), when the
        // network has it. Read and handed out; the search does not use it.
        const __half* arrivals = nullptr;
        // Spec v7 think_gain head (NB_THINK_GAIN_VALUES logits per position,
        // boards A and B), when the network has it. Not used by the search.
        const __half* thinkGain = nullptr;
        // Wait head (docs/time_strength_runs.md, main repo): NB_WAIT_VALUES
        // additive pass-logit offsets per position (boards A and B), when
        // the network has the output "wait". The search adds them only with
        // RuntimeConfig::useWaitHead (UCI UseWaitHead, selfplay --wait-head).
        const __half* wait = nullptr;
    };

    /// Values per position of the think_gain output (one logit per board).
    static constexpr int NB_THINK_GAIN_VALUES = 2;
    /// Values per position of the wait output (one pass-logit offset per board).
    static constexpr int NB_WAIT_VALUES = 2;

    explicit Engine(int deviceId, int batchSize = SearchParams::BATCH_SIZE);
    ~Engine();

    // Prevent copying to avoid double-free of backend resources
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    bool loadNetwork(const std::string& onnxFile, const std::string& engineFile);

    /**
     * @brief Performs inference. For max QPS, ensure input/output pointers
     * are allocated via hm::alloc_pinned.
     */
    bool runInference(float* obs, float* value, float* piA, float* piB,
                      float* wdl, float* movesLeft, size_t workerIndex = 0,
                      const float* wideExtras = nullptr, float* arrivals = nullptr,
                      float* thinkGain = nullptr, float* wait = nullptr);

    bool runInferenceHalf(const __half* obs, HalfInferenceOutputs& outputs,
                          size_t workerIndex = 0, const float* wideExtras = nullptr);

    // Each worker may have one request in flight. The pinned input must remain
    // unchanged until synchronizeInferenceHalf returns. The outputs it hands
    // out stay valid until that worker's next synchronize, so a caller may
    // enqueue the next request before it has read them.
    //
    // @p wideExtras: NB_WIDE_EXTRA_VALUES floats per batch position
    // (wide_extra_planes), read during this call only. A wide network
    // (wideInputs()) gets them as its extra planes; a narrow one ignores
    // them. Null for a wide network: the extra planes are 0.
    bool enqueueInferenceHalf(const __half* obs, size_t workerIndex = 0,
                              const float* wideExtras = nullptr);
    bool synchronizeInferenceHalf(HalfInferenceOutputs& outputs,
                                  size_t workerIndex = 0);

    /**
     * @brief Get the batch size this engine was built with.
     */
    int getBatchSize() const { return m_batchSize; }

    /**
     * @brief Input planes the loaded network takes: NB_INPUT_CHANNELS, or
     * NB_LEGACY_INPUT_CHANNELS for a network from before the clock planes.
     * Callers always pass NB_INPUT_CHANNELS planes per position; the engine
     * drops the clock planes before running a legacy network.
     */
    int inputChannels() const { return m_inputChannels; }

    /// Whether the loaded network is a wave 2b widened one (NB_WIDE_INPUT_CHANNELS).
    bool wideInputs() const { return m_inputChannels == NB_WIDE_INPUT_CHANNELS; }
    /// Whether the loaded network has the wave 2b arrivals head.
    bool hasArrivals() const { return !m_arrivalsName.empty(); }
    /// Whether the loaded network has the spec v7 think_gain head.
    bool hasThinkGain() const { return !m_thinkGainName.empty(); }
    /// Whether the loaded network has the wait head's output ("wait").
    bool hasWait() const { return !m_waitName.empty(); }

    /// Human-readable backend name, e.g. "TensorRT" or "ONNX Runtime".
    static const char* backendName();

private:
#if defined(HIVEMIND_BACKEND_TENSORRT)
    struct ExecutionState {
        ~ExecutionState();

        std::unique_ptr<nvinfer1::IExecutionContext> context;
        cudaStream_t stream = nullptr;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graphInstance = nullptr;
        bool graphCreated = false;
        bool inferencePending = false;
        void* deviceObsBuffer = nullptr;
        void* deviceValueBuffer = nullptr;
        void* devicePolicyABuffer = nullptr;
        void* devicePolicyBBuffer = nullptr;
        void* deviceWdlBuffer = nullptr;
        void* deviceMovesLeftBuffer = nullptr;
        void* deviceJointFactorsABuffer = nullptr;
        void* deviceJointFactorsBBuffer = nullptr;
        void* hostObsHalf = nullptr;
        // A legacy network's input, the clock planes dropped, or a wide
        // network's, the extra planes added (null otherwise).
        void* hostLegacyObsHalf = nullptr;
        void* deviceArrivalsBuffer = nullptr;
        void* hostArrivalsHalf = nullptr;
        void* spareArrivalsHalf = nullptr;
        void* deviceThinkGainBuffer = nullptr;
        void* hostThinkGainHalf = nullptr;
        void* spareThinkGainHalf = nullptr;
        void* deviceWaitBuffer = nullptr;
        void* hostWaitHalf = nullptr;
        void* spareWaitHalf = nullptr;
        void* hostValueHalf = nullptr;
        void* hostPolicyAHalf = nullptr;
        void* hostPolicyBHalf = nullptr;
        void* hostWdlHalf = nullptr;
        void* hostMovesLeftHalf = nullptr;
        void* hostJointFactorsAHalf = nullptr;
        void* hostJointFactorsBHalf = nullptr;
        // A second set of host outputs. synchronizeInferenceHalf() hands out
        // the set the finished inference wrote and swaps the two, so the next
        // enqueue writes the other set while the caller still reads these.
        void* spareValueHalf = nullptr;
        void* sparePolicyAHalf = nullptr;
        void* sparePolicyBHalf = nullptr;
        void* spareWdlHalf = nullptr;
        void* spareMovesLeftHalf = nullptr;
        void* spareJointFactorsAHalf = nullptr;
        void* spareJointFactorsBHalf = nullptr;
    };
#else
    // Opaque so onnxruntime headers stay out of every translation unit that
    // merely needs to hold an Engine*.
    struct OrtState;
#endif

    // Device ID and batch shape
    int m_deviceId;
    int m_batchSize = SearchParams::BATCH_SIZE;
    int m_inputChannels = NB_INPUT_CHANNELS;

#if defined(HIVEMIND_BACKEND_TENSORRT)
    Logger m_logger;

    // TensorRT Core Objects
    std::unique_ptr<nvinfer1::ICudaEngine> m_engine = nullptr;
    std::vector<std::unique_ptr<ExecutionState>> m_executionStates;
#else
    std::unique_ptr<OrtState> m_ort;
#endif

    std::string m_inputName;
    std::string m_valueName;
    std::string m_policyAName;
    std::string m_policyBName;
    std::string m_wdlName;
    std::string m_movesLeftName;
    std::string m_jointFactorsAName;
    std::string m_jointFactorsBName;
    std::string m_arrivalsName;
    std::string m_thinkGainName;
    std::string m_waitName;
    size_t m_jointFactorRank = 0;

#if defined(HIVEMIND_BACKEND_TENSORRT)
    // Internal helper methods
    bool buildEngineFromONNX(const std::string& onnxFile);
    bool loadEngineFromFile(const std::string& engineFile);
    bool saveEngineToFile(const std::string& engineFile);
    bool initializeResources();
    bool enqueueInferenceHalfImpl(const __half* obs, size_t workerIndex,
                                  bool copyAuxiliaryOutputs,
                                  const float* wideExtras = nullptr);
    bool runInferenceHalfImpl(const __half* obs, HalfInferenceOutputs& outputs,
                              size_t workerIndex, bool copyAuxiliaryOutputs,
                              const float* wideExtras = nullptr);
#endif
};
