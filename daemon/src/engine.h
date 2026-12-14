// SPDX-License-Identifier: MIT-0
// Depth inference engine: ONNX Runtime (runtime-loaded) + CUDA pre/post kernels.
#pragma once
#include <atomic>
#include <cstdint>
#include <thread>
#include <string>
#include <vector>

#include <memory>

#include "cuda_api.h"
#include "depth_math.h"
#include "vk_depth.h"

struct OrtApi;
struct OrtEnv;
struct OrtSession;
struct OrtSessionOptions;
struct OrtMemoryInfo;
struct OrtStatus;

namespace refrakt::depthd {



struct EngineOptions {
  std::string model;    // .onnx path
  // Inference backend: auto | tensorrt | cuda | cpu | vulkan (env REFRAKT_DEPTH_PROVIDER).
  // vulkan = the cross-vendor Vulkan compute backend (vk_depth.h, no ONNX Runtime/CUDA).
  std::string provider = "auto";
  std::string ortLib;   // explicit libonnxruntime.so path (optional)
  bool cpu = false;     // force CPU execution provider
  int trt = -1;         // TensorRT EP: 1 = try first, 0 = never, -1 = auto (when libnvinfer loads)
  bool fp16 = true;     // TensorRT fp16 kernels
  int device = -1;      // CUDA ordinal, -1 = auto (uuid match or 0)
  uint8_t uuid[16] = {};
  bool verbose = false;
  // TensorRT shape profile for dynamic models (one engine for every frame size in range,
  // so a new size never triggers an engine rebuild). opt = the usual size.
  uint32_t optW = 518, optH = 294;
  // VRAM safety (see docs/contracts.md "refraktd and VRAM pressure"): free VRAM
  // kept for the rest of the system, the ORT CUDA arena cap and the TensorRT
  // builder workspace. Env: REFRAKT_DEPTH_VRAM_RESERVE_MB, REFRAKT_DEPTH_GPU_MEM_MB,
  // REFRAKT_TRT_WORKSPACE_MB.
  uint64_t vramReserveMB = 1024, gpuMemMB = 3072, trtWorkspaceMB = 1024;
};

std::string defaultModelPath();
std::string modelsDir();
// A path (contains '/' or ends in .onnx) is returned as is; otherwise a registry
// name is looked up as <modelsDir>/<name>.onnx (+ aliases, see model_registry.h).
std::string resolveModel(const std::string& nameOrPath);
std::vector<std::string> ortLibCandidates(const std::string& explicitPath);

class Engine {
 public:
  ~Engine();
  // Ordered teardown: wait for the TensorRT build thread (at most maxWaitTrt s),
  // synchronise the context (no kernel or copy left in flight), then free the
  // buffers, release the ORT sessions/env, destroy the stream and release the
  // primary context. Returns false if the TensorRT thread was still running
  // (the caller must then _exit instead of running static destructors).
  bool shutdown(double maxWaitTrt);
  // A sticky CUDA error (MMU fault, failed launch) was seen: the context is dead,
  // stop issuing work and exit.
  bool poisoned() const { return poisoned_.load(std::memory_order_acquire); }
  const std::string& poisonReason() const { return poisonWhy_; }
  // Wait for everything queued on the engine stream (before freeing memory it
  // may touch, e.g. a client's imported buffer). Safe from any thread.
  bool syncStream();
  // cuCtxSynchronize: wait for every queued kernel/copy of this process.
  void syncContext();
  // Free / total device memory now (false without CUDA).
  bool vramInfo(size_t& freeB, size_t& totalB) const;
  bool init(const EngineOptions& o, std::string& err);
  bool gpu() const { return gpu_; }
  // Vulkan compute backend in use (no CUDA): client memory is imported into Vulkan.
  bool vulkan() const { return vk_ != nullptr; }
  void* vkImport(int fd, uint64_t bufSize, uint64_t allocSize, bool dedicated, std::string& err);
  void vkRelease(void* h);
  bool runVk(void* h, uint64_t inOff, uint64_t outOff, RangeTracker& rt, std::string& err);
  // Vulkan backend only: raw model output of the last run (false otherwise), per-op GPU times
  // (REFRAKT_VK_PROFILE=1; empty otherwise).
  bool lastRaw(std::vector<float>& out) const;
  std::string profileReport() const;
  // Capability check without loading a model: which providers this machine can run, as JSON
  // ({"providers":[{"name":..,"available":..,"detail":..}],"auto":..}). For the GUI/CLI.
  // The vulkan entry also has "path" (vulkan-coopmat | vulkan-fma), "coopmat", "vendor" and
  // "device"; with `measureVk` it loads o.model on the Vulkan backend and adds "ms" (median
  // per frame at 518x294 or the model's fixed size; ~1-3 s).
  static std::string probeProviders(const EngineOptions& o, bool measureVk = false);
  // Provider of the session frames run on now ("tensorrt-fp16" once the
  // background TensorRT session is ready and the size is in its profile).
  const char* providerName() const;
  // TensorRT: the CUDA EP session serves at once; the TensorRT session (engine
  // build ~25-70 s the first time, cache load ~1-3 s after) is created on a
  // background thread and used for every frame size in its profile once ready.
  bool trtPending() const { return trtThread_.joinable() && !trtDone_.load(std::memory_order_acquire); }
  void waitTrt();  // bench: block until the TensorRT session is ready or failed
  bool deviceMatches(const uint8_t uuid[16]) const;

  // Allocate working buffers for a model resolution and warm up.
  bool prepare(uint32_t w, uint32_t h, std::string& err);
  uint32_t width() const { return w_; }
  uint32_t height() const { return h_; }
  // Model input resolution (fixed models: from the ONNX input; dynamic: = frame size).
  uint32_t modelWidth() const { return mw_; }
  uint32_t modelHeight() const { return mh_; }
  const ModelShape& modelShape() const { return shape_; }
  // True if prepare(w, h) would accept the size (cheap, no GPU work).
  bool sizeOk(uint32_t w, uint32_t h) const;
  const std::string& modelName() const { return modelName_; }

  // GPU only: rgba / out are CUDA device pointers (e.g. imported Vulkan memory).
  bool runDevice(cu::CUdeviceptr rgba, cu::CUdeviceptr outHalf, RangeTracker& rt, std::string& err);
  // Any provider: host memory in/out.
  bool runHost(const uint8_t* rgba, uint16_t* outHalf, RangeTracker& rt, std::string& err);

  // Scene far/near estimate of the last run (sceneFarRatio of the raw output's
  // 2nd/98th percentiles; 0 = far content or unknown).
  float lastFarRatio() const { return lastFarRatio_; }

  cu::Api& cuda() { return cu_; }
  cu::CUstream stream() const { return stream_; }

 private:
  bool check(OrtStatus* s, std::string& err, const char* what);
  bool loadOrt(const EngineOptions& o, std::string& err);
  bool initCuda(const EngineOptions& o, std::string& err);
  bool createSession(const EngineOptions& o, std::string& err);
  // One ORT session: TensorRT EP (+ CUDA fallback) when trt, else CUDA (or CPU).
  OrtSession* makeSession(const EngineOptions& o, bool trt, std::string& provider, bool& profiled, std::string& err);
  void buildTrt(EngineOptions o);  // background thread
  bool useTrt() const;
  bool trtSizeOk(uint32_t w, uint32_t h) const;
  bool probeInput(const EngineOptions& o, std::string& name, ModelShape& shape);
  bool runOrt(void* in, void* out, bool device, std::string& err);
  void freeBuffers();
  // CUDA result check: false + err on failure; sticky errors poison the engine.
  bool cuOk(cu::CUresult r, std::string& err, const char* what);
  // Enough free VRAM for `need` more bytes plus the reserve?
  bool vramAllows(uint64_t need, std::string& err) const;

  const OrtApi* ort_ = nullptr;
  OrtEnv* env_ = nullptr;
  OrtSession* sess_ = nullptr;      // CUDA EP (or CPU)
  OrtSession* trtSess_ = nullptr;   // TensorRT EP, valid once trtReady_
  std::atomic<bool> trtReady_{false}, trtDone_{false};
  std::thread trtThread_;
  std::string trtProvider_;
  bool trtLogged_ = false;
  OrtMemoryInfo* memInfo_ = nullptr;
  std::string inName_ = "pixel_values", outName_ = "predicted_depth";
  std::string provider_ = "none";
  std::string modelName_;
  std::string cudaLibDir_;
  bool trtLibs_ = false;
  bool profiled_ = false;  // TensorRT session has an explicit shape profile (set before trtReady_)
  static constexpr uint32_t kProfileMin = 112, kProfileMax = 1036;
  ModelShape shape_;
  size_t outRank_ = 3;
  bool gpu_ = false;
  std::atomic<bool> poisoned_{false};
  std::string poisonWhy_;
  bool shutDown_ = false;
  uint64_t reserveB_ = 0, gpuMemB_ = 0, trtWsB_ = 0, modelB_ = 0;
  int ortDevice_ = 0;  // ORT/CUDA runtime device id

  bool initVulkan(const EngineOptions& o, std::string& err);
  std::unique_ptr<VkDepth> vk_;

  cu::Api cu_;
  cu::CUdevice dev_ = 0;
  cu::CUcontext ctx_ = nullptr;
  cu::CUstream stream_ = nullptr;
  cu::Kernels k_;

  uint32_t w_ = 0, h_ = 0;    // frame (I/O) size
  uint32_t mw_ = 0, mh_ = 0;  // model size
  cu::CUdeviceptr dNchw_ = 0, dDepth_ = 0, dMm_ = 0, dIn_ = 0, dOut_ = 0;
  std::vector<float> hNchw_, hDepth_, hDepthIo_;
  std::vector<float> hScale_;  // GPU path: raw output copy for the scene-scale percentiles
  float lastFarRatio_ = 0.f;
};

}  // namespace refrakt::depthd
