// SPDX-License-Identifier: MIT-0
#include "engine.h"

#include <dlfcn.h>
#include <glob.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "model_registry.h"
#include "onnxruntime_c_api.h"
#include "vk_depth.h"

#ifndef REFRAKT_ORT_DIR
#define REFRAKT_ORT_DIR ""
#endif

namespace refrakt::depthd {

namespace {
std::string home() {
  const char* h = getenv("HOME");
  return h ? h : "";
}
bool exists(const std::string& p) { return !p.empty() && access(p.c_str(), R_OK) == 0; }
std::vector<std::string> globAll(const std::string& pat) {
  std::vector<std::string> out;
  glob_t g{};
  if (glob(pat.c_str(), 0, nullptr, &g) == 0)
    for (size_t i = 0; i < g.gl_pathc; ++i) out.emplace_back(g.gl_pathv[i]);
  globfree(&g);
  return out;
}
std::string dirOf(const std::string& p) {
  auto s = p.find_last_of('/');
  return s == std::string::npos ? "." : p.substr(0, s);
}
// Equivalent of onnxruntime.preload_dlls(): make the CUDA/cuDNN libraries of a
// pip-style install visible before ORT's CUDA provider is dlopen()ed.
std::string preloadCudaLibs(const std::string& ortLibPath, bool verbose, bool& haveTrt) {
  std::vector<std::string> dirs;
  if (const char* e = getenv("REFRAKT_CUDA_LIBS")) {
    std::string s = e;
    size_t a = 0;
    while (a <= s.size()) {
      size_t b = s.find(':', a);
      if (b == std::string::npos) b = s.size();
      if (b > a) dirs.push_back(s.substr(a, b - a));
      a = b + 1;
    }
  }
  // .../site-packages/onnxruntime/capi/libonnxruntime.so -> .../site-packages/nvidia/*/lib
  const std::string site = dirOf(dirOf(dirOf(ortLibPath)));
  for (auto& d : globAll(site + "/nvidia/*/lib")) dirs.push_back(d);
  for (auto& d : globAll(dirOf(ortLibPath) + "/cuda*")) dirs.push_back(d);
  // TensorRT (pip tensorrt-cu13-libs wheel): same site-packages, REFRAKT_TRT_LIBS, or refrakt's trt-venv.
  if (const char* e = getenv("REFRAKT_TRT_LIBS")) dirs.push_back(e);
  dirs.push_back(site + "/tensorrt_libs");
  for (auto& d : globAll(home() + "/.cache/refrakt/trt-venv/lib/python3*/site-packages/tensorrt_libs")) dirs.push_back(d);
  static const char* order[] = {"libcudart.so*", "libnvJitLink.so*", "libcublasLt.so*", "libcublas.so*",
                                "libcufft.so*", "libcurand.so*", "libnvrtc.so*", "libcudnn_graph.so*",
                                "libcudnn_ops.so*", "libcudnn_engines_precompiled.so*",
                                "libcudnn_engines_runtime_compiled.so*", "libcudnn_heuristic.so*",
                                "libcudnn_cnn.so*", "libcudnn_adv.so*", "libcudnn.so*",
                                "libnvinfer.so*", "libnvinfer_plugin.so*", "libnvonnxparser.so*"};
  std::string nvrtcDir;
  for (const char* pat : order)
    for (auto& d : dirs)
      for (auto& f : globAll(d + "/" + pat)) {
        if (dlopen(f.c_str(), RTLD_NOW | RTLD_GLOBAL)) {
          if (verbose) fprintf(stderr, "refraktd: preloaded %s\n", f.c_str());
          if (nvrtcDir.empty() && f.find("libnvrtc.so") != std::string::npos) nvrtcDir = d;
          if (f.find("libnvonnxparser.so") != std::string::npos) haveTrt = true;
        }
      }
  return nvrtcDir;
}
}  // namespace

std::string modelsDir() {
  const char* xdg = getenv("XDG_DATA_HOME");
  std::string data = xdg && *xdg ? xdg : home() + "/.local/share";
  return data + "/refrakt/models";
}

std::string resolveModel(const std::string& n) {
  if (n.find('/') != std::string::npos || n.ends_with(".onnx")) return n;
  if (const ModelInfo* m = findModel(n)) return modelsDir() + "/" + m->file;
  return modelsDir() + "/" + n + ".onnx";
}

std::string defaultModelPath() {
  if (const char* e = getenv("REFRAKT_DEPTH_MODEL")) return resolveModel(e);
  std::string p = modelsDir() + "/depth-anything-v2-small.onnx";
  if (exists(p)) return p;
  std::string legacy = home() + "/.local/share/dlssnr/models/depth-anything-v2-small.onnx";
  if (exists(legacy)) return legacy;
  return p;
}

std::vector<std::string> ortLibCandidates(const std::string& explicitPath) {
  std::vector<std::string> c;
  if (!explicitPath.empty()) c.push_back(explicitPath);
  if (const char* e = getenv("REFRAKT_ORT_LIB")) c.push_back(e);
  std::vector<std::string> dirs;
  if (const char* e = getenv("REFRAKT_ORT_DIR")) dirs.push_back(e);
  if (*REFRAKT_ORT_DIR) dirs.push_back(REFRAKT_ORT_DIR);
  dirs.push_back(home() + "/.local/share/refrakt/ort");
  for (auto& d : dirs) {
    for (auto& f : globAll(d + "/libonnxruntime.so*")) c.push_back(f);
    for (auto& f : globAll(d + "/lib/libonnxruntime.so*")) c.push_back(f);
    for (auto& f : globAll(d + "/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so*")) c.push_back(f);
  }
  for (auto& f : globAll(home() + "/.local/share/refrakt/venv/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so*"))
    c.push_back(f);
  for (auto& f : globAll(home() + "/.local/share/dlssnr/depthenv/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so*"))
    c.push_back(f);
  c.push_back("libonnxruntime.so.1");
  c.push_back("libonnxruntime.so");
  return c;
}

Engine::~Engine() { shutdown(0.0); }

const char* Engine::providerName() const {
  if (vk_) return vk_->providerName();
  return useTrt() ? trtProvider_.c_str() : provider_.c_str();
}

bool Engine::initVulkan(const EngineOptions& o, std::string& err) {
#ifdef REFRAKT_HAVE_VK_DEPTH
  auto vk = std::make_unique<VkDepth>();
  VkDepthOptions vo;
  vo.model = o.model;
  memcpy(vo.uuid, o.uuid, 16);
  vo.verbose = o.verbose;
  if (!vk->init(vo, err)) return false;
  shape_ = vk->modelShape();
  vk_ = std::move(vk);
  return true;
#else
  (void)o;
  err = "this refraktd was built without the Vulkan backend";
  return false;
#endif
}

void* Engine::vkImport(int fd, uint64_t bufSize, uint64_t allocSize, bool dedicated, std::string& err) {
#ifdef REFRAKT_HAVE_VK_DEPTH
  if (vk_) return vk_->importFd(fd, bufSize, allocSize, dedicated, err);
#else
  (void)fd, (void)bufSize, (void)allocSize, (void)dedicated;
#endif
  err = "no Vulkan backend";
  return nullptr;
}

void Engine::vkRelease(void* h) {
#ifdef REFRAKT_HAVE_VK_DEPTH
  if (vk_) vk_->releaseImport(h);
#else
  (void)h;
#endif
}

bool Engine::runVk(void* h, uint64_t inOff, uint64_t outOff, RangeTracker& rt, std::string& err) {
#ifdef REFRAKT_HAVE_VK_DEPTH
  if (vk_) {
    bool ok = vk_->runImported(h, inOff, outOff, rt, err);
    if (ok) lastFarRatio_ = vk_->lastFarRatio();
    return ok;
  }
#else
  (void)h, (void)inOff, (void)outOff, (void)rt;
#endif
  err = "no Vulkan backend";
  return false;
}

bool Engine::lastRaw(std::vector<float>& out) const {
#ifdef REFRAKT_HAVE_VK_DEPTH
  if (vk_) {
    out = vk_->lastRaw();
    return true;
  }
#endif
  (void)out;
  return false;
}

std::string Engine::profileReport() const {
#ifdef REFRAKT_HAVE_VK_DEPTH
  if (vk_) return vk_->profileReport();
#endif
  return {};
}

namespace {
std::string jsonEsc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (uint8_t(c) >= 0x20) o += c;
  }
  return o;
}
}  // namespace

std::string Engine::probeProviders(const EngineOptions& o, bool measureVk) {
  // ONNX Runtime + CUDA (NVIDIA) / TensorRT.
  bool ort = false, trt = false, cuda = false;
  std::string ortWhy = "libonnxruntime not found", cudaWhy;
  for (auto& c : ortLibCandidates(o.ortLib)) {
    bool t = false;
    if (c.find('/') != std::string::npos) preloadCudaLibs(c, false, t);
    if (void* lib = dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL)) {
      ort = true;
      trt = t;
      ortWhy = c;
      dlclose(lib);
      break;
    }
  }
  {
    cu::Api api;
    int n = 0;
    if (!api.load(cudaWhy)) {
    } else if (api.Init(0) != 0) {
      cudaWhy = "cuInit failed";
    } else if (api.DeviceGetCount(&n) != 0 || n <= 0) {
      cudaWhy = "no CUDA device";
    } else {
      cuda = true;
      char name[128] = {};
      cu::CUdevice d;
      if (api.DeviceGet(&d, 0) == 0) api.DeviceGetName(name, sizeof name, d);
      cudaWhy = name;
    }
  }
  std::string vkWhy = "built without the Vulkan backend", vkExtra;
  bool vk = false;
#ifdef REFRAKT_HAVE_VK_DEPTH
  {
    const VkDepthProbe p = vkDepthProbe();
    vk = p.ok;
    vkWhy = p.device;
    if (vk) {
      const char* vendor = p.vendorId == 0x10de ? "nvidia" : p.vendorId == 0x1002 ? "amd" : p.vendorId == 0x8086 ? "intel" : "";
      char vid[16];
      snprintf(vid, sizeof vid, "0x%04x", p.vendorId);
      vkExtra = std::string(",\"path\":\"") + (p.coopmat ? "vulkan-coopmat" : "vulkan-fma") + "\",\"coopmat\":" +
                (p.coopmat ? "true" : "false") + ",\"vendor\":\"" + (*vendor ? vendor : vid) + "\",\"device\":\"" +
                jsonEsc(p.device) + "\"";
    }
    if (vk && measureVk) {
      // Time the real network: model load, 2 warm-up frames, median of 10.
      VkDepth d;
      VkDepthOptions vo;
      vo.model = o.model;
      std::string err;
      if (d.init(vo, err)) {
        const ModelShape s = d.modelShape();
        const uint32_t w = s.fixed() ? s.w : 518, h = s.fixed() ? s.h : 294;
        if (d.prepare(w, h, err)) {
          std::vector<uint8_t> img(size_t(w) * h * 4);
          for (size_t i = 0; i < img.size(); ++i) img[i] = uint8_t((i * 2654435761u) >> 24);
          std::vector<uint16_t> out(size_t(w) * h);
          RangeTracker rt;
          std::vector<double> ms;
          for (int i = 0; i < 12; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            if (!d.runHost(img.data(), out.data(), rt, err)) break;
            if (i >= 2) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
          }
          if (!ms.empty()) {
            std::sort(ms.begin(), ms.end());
            char b[96];
            snprintf(b, sizeof b, ",\"ms\":%.2f,\"ms_size\":\"%ux%u\"", ms[ms.size() / 2], w, h);
            vkExtra += b;
          }
        }
        d.shutdown();
      }
      if (!err.empty()) vkExtra += ",\"ms_error\":\"" + jsonEsc(err) + "\"";
    }
  }
#else
  (void)measureVk;
#endif
  const bool hasCuda = ort && cuda;
  const char* autoP = hasCuda ? (trt ? "tensorrt" : "cuda") : vk ? "vulkan" : ort ? "cpu" : "none";
  std::string j = "{\"providers\":[";
  auto add = [&](const char* n, bool ok, const std::string& why, bool last = false, const std::string& extra = {}) {
    j += std::string("{\"name\":\"") + n + "\",\"available\":" + (ok ? "true" : "false") +
         ",\"detail\":\"" + jsonEsc(why) + "\"" + extra + "}" + (last ? "" : ",");
  };
  add("tensorrt", hasCuda && trt, !ort ? ortWhy : !cuda ? cudaWhy : trt ? cudaWhy : "TensorRT libraries not found");
  add("cuda", hasCuda, !ort ? ortWhy : cudaWhy);
  add("vulkan", vk, vkWhy, false, vkExtra);
  add("cpu", ort, ortWhy, true);
  j += std::string("],\"auto\":\"") + autoP + "\"}";
  return j;
}

bool Engine::shutdown(double maxWaitTrt) {
  if (shutDown_) return true;
  shutDown_ = true;
#ifdef REFRAKT_HAVE_VK_DEPTH
  if (vk_) {
    vk_->shutdown();
    vk_.reset();
    return true;
  }
#endif
  const bool haveCtx = cu_.lib && ctx_;
  if (trtThread_.joinable()) {
    auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(maxWaitTrt);
    while (!trtDone_.load(std::memory_order_acquire) && std::chrono::steady_clock::now() < end) usleep(20000);
    if (!trtDone_.load(std::memory_order_acquire)) {
      // Still building a TensorRT engine (tens of seconds). ORT objects can't be
      // released under the builder; make sure none of our own work is still in
      // flight and let the caller _exit (the driver tears the context down).
      if (haveCtx) {
        cu_.CtxSetCurrent(ctx_);
        cu_.CtxSynchronize();
      }
      trtThread_.detach();
      return false;
    }
    trtThread_.join();
  }
  // Nothing may be in flight when memory goes away: synchronise the whole
  // context (our stream, ORT's copies, the TensorRT warm-up), then free in the
  // reverse order of creation. After a sticky error the sync returns at once.
  if (haveCtx) {
    cu_.CtxSetCurrent(ctx_);
    cu::CUresult r = cu_.CtxSynchronize();
    if (r) fprintf(stderr, "refraktd: teardown: cuCtxSynchronize: %s\n", cu_.str(r).c_str());
  }
  if (poisoned()) {
    // Dead context: ORT's own frees would only fail (and may abort). Our work is
    // drained (the sync above returns at once); the caller _exits and the
    // driver releases the context with the process.
    return false;
  }
  freeBuffers();
  if (ort_) {
    if (memInfo_) ort_->ReleaseMemoryInfo(memInfo_);
    if (trtSess_) ort_->ReleaseSession(trtSess_);
    if (sess_) ort_->ReleaseSession(sess_);
    if (env_) ort_->ReleaseEnv(env_);
    memInfo_ = nullptr, trtSess_ = sess_ = nullptr, env_ = nullptr;
  }
  if (haveCtx) {
    k_.release();
    if (stream_) cu_.StreamDestroy(stream_);
    stream_ = nullptr;
    cu_.DevicePrimaryCtxRelease(dev_);
    ctx_ = nullptr;
  }
  return true;
}

bool Engine::cuOk(cu::CUresult r, std::string& err, const char* what) {
  if (!r) return true;
  err = std::string(what) + ": " + cu_.str(r);
  if (cu::isSticky(r) && !poisoned_.exchange(true, std::memory_order_acq_rel)) {
    poisonWhy_ = err;
    fprintf(stderr, "refraktd: fatal CUDA error, the context is unusable: %s\n", err.c_str());
  }
  return false;
}

bool Engine::syncStream() {
#ifdef REFRAKT_HAVE_VK_DEPTH
  if (vk_) {
    vk_->idle();
    return true;
  }
#endif
  if (!cu_.lib || !ctx_ || !stream_) return true;
  cu_.CtxSetCurrent(ctx_);
  std::string err;
  return cuOk(cu_.StreamSynchronize(stream_), err, "cuStreamSynchronize");
}

void Engine::syncContext() {
#ifdef REFRAKT_HAVE_VK_DEPTH
  if (vk_) {
    vk_->idle();
    return;
  }
#endif
  if (!cu_.lib || !ctx_) return;
  cu_.CtxSetCurrent(ctx_);
  std::string err;
  cuOk(cu_.CtxSynchronize(), err, "cuCtxSynchronize");
}

bool Engine::vramInfo(size_t& freeB, size_t& totalB) const {
  freeB = totalB = 0;
  if (!cu_.lib || !ctx_) return false;
  cu_.CtxSetCurrent(ctx_);
  return cu_.MemGetInfo(&freeB, &totalB) == 0;
}

bool Engine::vramAllows(uint64_t need, std::string& err) const {
  size_t fr = 0, tot = 0;
  if (!vramInfo(fr, tot)) return true;  // can't tell: let the allocation decide
  if (uint64_t(fr) >= need + reserveB_) return true;
  char b[200];
  snprintf(b, sizeof b, "not enough free VRAM: %llu MiB free, need %llu MiB + %llu MiB reserve",
           (unsigned long long)(fr >> 20), (unsigned long long)(need >> 20), (unsigned long long)(reserveB_ >> 20));
  err = b;
  return false;
}

bool Engine::check(OrtStatus* s, std::string& err, const char* what) {
  if (!s) return true;
  err = std::string(what) + ": " + ort_->GetErrorMessage(s);
  ort_->ReleaseStatus(s);
  return false;
}

bool Engine::loadOrt(const EngineOptions& o, std::string& err) {
  void* lib = nullptr;
  std::string used;
  for (auto& c : ortLibCandidates(o.ortLib)) {
    // Preload CUDA libs from the same install before ORT itself.
    if (!o.cpu && c.find('/') != std::string::npos) cudaLibDir_ = preloadCudaLibs(c, o.verbose, trtLibs_);
    lib = dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (lib) {
      used = c;
      break;
    }
  }
  if (!lib) {
    err = "libonnxruntime not found (use --ort-lib, REFRAKT_ORT_LIB or -Dort_dir)";
    return false;
  }
  using GetBase = const OrtApiBase* (*)();
  auto base = reinterpret_cast<GetBase>(dlsym(lib, "OrtGetApiBase"));
  if (!base) {
    err = "OrtGetApiBase missing in " + used;
    return false;
  }
  for (uint32_t v = ORT_API_VERSION; v >= 16 && !ort_; --v) ort_ = base()->GetApi(v);
  if (!ort_) {
    err = std::string("ONNX Runtime too old: ") + base()->GetVersionString();
    return false;
  }
  if (o.verbose) fprintf(stderr, "refraktd: ONNX Runtime %s from %s\n", base()->GetVersionString(), used.c_str());
  return check(ort_->CreateEnv(getenv("REFRAKT_ORT_VERBOSE") ? ORT_LOGGING_LEVEL_INFO : ORT_LOGGING_LEVEL_WARNING, "refraktd", &env_),
               err, "CreateEnv");
}

bool Engine::initCuda(const EngineOptions& o, std::string& err) {
  if (!cu_.load(err)) return false;
  cu::CUresult r = cu_.Init(0);
  if (r) {
    err = "cuInit: " + cu_.str(r);
    return false;
  }
  int n = 0;
  cu_.DeviceGetCount(&n);
  if (n <= 0) {
    err = "no CUDA device";
    return false;
  }
  int pick = o.device >= 0 && o.device < n ? o.device : 0;
  bool anyUuid = false;
  for (int i = 0; i < 16; ++i) anyUuid |= o.uuid[i] != 0;
  if (o.device < 0 && anyUuid) {
    for (int i = 0; i < n; ++i) {
      cu::CUdevice d;
      unsigned char u[16];
      if (cu_.DeviceGet(&d, i) == 0 && cu_.DeviceGetUuid(u, d) == 0 && !memcmp(u, o.uuid, 16)) pick = i;
    }
  }
  cu_.DeviceGet(&dev_, pick);
  if ((r = cu_.DevicePrimaryCtxRetain(&ctx_, dev_)) || (r = cu_.CtxSetCurrent(ctx_))) {
    err = "CUDA context: " + cu_.str(r);
    return false;
  }
  if ((r = cu_.StreamCreate(&stream_, 1 /*non-blocking*/))) {
    err = "cuStreamCreate: " + cu_.str(r);
    return false;
  }
  if (!k_.init(cu_, dev_, cudaLibDir_, err)) return false;
  if (o.verbose) {
    char name[128] = {};
    cu_.DeviceGetName(name, sizeof name, dev_);
    fprintf(stderr, "refraktd: CUDA device %d %s\n", pick, name);
  }
  return true;
}

bool Engine::deviceMatches(const uint8_t uuid[16]) const {
#ifdef REFRAKT_HAVE_VK_DEPTH
  if (vk_) return vk_->deviceMatches(uuid);
#endif
  bool any = false;
  for (int i = 0; i < 16; ++i) any |= uuid[i] != 0;
  if (!any || !gpu_) return true;
  unsigned char u[16];
  if (cu_.DeviceGetUuid(u, dev_) != 0) return true;
  return memcmp(u, uuid, 16) == 0;
}

// Input name + shape from a throwaway CPU session (no optimisation, ~0.3 s).
bool Engine::probeInput(const EngineOptions& o, std::string& name, ModelShape& shape) {
  OrtSessionOptions* so = nullptr;
  if (ort_->CreateSessionOptions(&so)) return false;
  auto drop = [this](OrtStatus* st) { if (st) ort_->ReleaseStatus(st); };
  drop(ort_->SetSessionGraphOptimizationLevel(so, ORT_DISABLE_ALL));
  OrtSession* s = nullptr;
  OrtStatus* st = ort_->CreateSession(env_, o.model.c_str(), so, &s);
  ort_->ReleaseSessionOptions(so);
  if (st) {
    ort_->ReleaseStatus(st);
    return false;
  }
  OrtAllocator* alloc = nullptr;
  drop(ort_->GetAllocatorWithDefaultOptions(&alloc));
  char* nm = nullptr;
  name = inName_;
  if (!ort_->SessionGetInputName(s, 0, alloc, &nm) && nm) {
    name = nm;
    drop(ort_->AllocatorFree(alloc, nm));
  }
  OrtTypeInfo* ti = nullptr;
  bool ok = false;
  if (!ort_->SessionGetInputTypeInfo(s, 0, &ti) && ti) {
    const OrtTensorTypeAndShapeInfo* tsi = nullptr;
    size_t nd = 0;
    if (!ort_->CastTypeInfoToTensorInfo(ti, &tsi) && tsi && !ort_->GetDimensionsCount(tsi, &nd) && nd <= 8) {
      int64_t d[8] = {};
      if (!ort_->GetDimensions(tsi, d, nd)) {
        shape = shapeFromDims(d, nd);
        ok = true;
      }
    }
    ort_->ReleaseTypeInfo(ti);
  }
  ort_->ReleaseSession(s);
  return ok;
}

bool Engine::sizeOk(uint32_t w, uint32_t h) const {
#ifdef REFRAKT_HAVE_VK_DEPTH
  if (vk_) return vk_->sizeOk(w, h);
#endif
  if (!shape_.fixed() && (w < 14 || h < 14 || w % 14 || h % 14)) return false;
  return w >= 1 && h >= 1 && w <= 4096 && h <= 4096;
}

OrtSession* Engine::makeSession(const EngineOptions& o, bool trt, std::string& provider, bool& profiled,
                                std::string& err) {
  OrtSessionOptions* so = nullptr;
  if (!check(ort_->CreateSessionOptions(&so), err, "CreateSessionOptions")) return nullptr;
  auto drop = [this](OrtStatus* st) { if (st) ort_->ReleaseStatus(st); };
  drop(ort_->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
  drop(ort_->SetIntraOpNumThreads(so, gpu_ ? 1 : 0));
  profiled = false;
  if (gpu_) {
    const std::string dev = std::to_string(ortDevice_);
    if (trt) {
      OrtTensorRTProviderOptionsV2* t = nullptr;
      if (!check(ort_->CreateTensorRTProviderOptions(&t), err, "TensorRT options")) {
        ort_->ReleaseSessionOptions(so);
        return nullptr;
      }
      // Engine cache per model file: ~/.cache/refrakt/trt/<model basename>/
      std::string base = o.model.substr(o.model.find_last_of('/') + 1);
      std::string cache = home() + "/.cache/refrakt/trt/" + base;
      // No system("mkdir -p"): never fork a process that holds a CUDA context.
      for (size_t p = cache.find('/', 1); ; p = cache.find('/', p + 1)) {
        mkdir(cache.substr(0, p).c_str(), 0755);
        if (p == std::string::npos) break;
      }
      std::vector<const char*> k = {"device_id",       "trt_fp16_enable",         "trt_engine_cache_enable",
                                    "trt_engine_cache_path", "trt_timing_cache_enable", "trt_timing_cache_path",
                                    "trt_max_workspace_size"};
      const std::string ws = std::to_string(trtWsB_);
      std::vector<const char*> v = {dev.c_str(), o.fp16 ? "1" : "0", "1", cache.c_str(), "1", cache.c_str(),
                                    ws.c_str()};
      // Dynamic model: explicit shape profile so one engine serves every frame size
      // (without it the EP rebuilds the engine, ~25-70 s, for each new input shape).
      // Sizes outside the profile run on the CUDA EP session instead.
      std::string pmin, popt, pmax;
      if (!shape_.fixed()) {
        auto dims = [&](uint32_t w, uint32_t h) {
          return inName_ + ":1x3x" + std::to_string(h) + "x" + std::to_string(w);
        };
        const uint32_t ow = std::clamp(roundToMultiple(o.optW, 14), kProfileMin, kProfileMax),
                       oh = std::clamp(roundToMultiple(o.optH, 14), kProfileMin, kProfileMax);
        pmin = dims(kProfileMin, kProfileMin);
        popt = dims(ow, oh);
        pmax = dims(kProfileMax, kProfileMax);
        for (const char* kk : {"trt_profile_min_shapes", "trt_profile_opt_shapes", "trt_profile_max_shapes"})
          k.push_back(kk);
        v.push_back(pmin.c_str());
        v.push_back(popt.c_str());
        v.push_back(pmax.c_str());
        profiled = true;
        if (o.verbose)
          fprintf(stderr, "refraktd: TensorRT profile %s .. %s (opt %ux%u)\n", pmin.c_str(), pmax.c_str(), ow, oh);
      }
      OrtStatus* st = ort_->UpdateTensorRTProviderOptions(t, k.data(), v.data(), k.size());
      if (!st) st = ort_->UpdateTensorRTProviderOptionsWithValue(t, "user_compute_stream", stream_);
      if (!st) st = ort_->SessionOptionsAppendExecutionProvider_TensorRT_V2(so, t);
      ort_->ReleaseTensorRTProviderOptions(t);
      if (!check(st, err, "TensorRT EP")) {
        ort_->ReleaseSessionOptions(so);
        return nullptr;
      }
      provider = o.fp16 ? "tensorrt-fp16" : "tensorrt";
      if (o.verbose) fprintf(stderr, "refraktd: TensorRT EP, engine cache %s (first run builds it)\n", cache.c_str());
    }
    OrtCUDAProviderOptionsV2* c = nullptr;
    OrtStatus* st = ort_->CreateCUDAProviderOptions(&c);
    if (!st) {
      // Capped arena that grows by what is asked (no doubling): under VRAM
      // pressure an uncapped arena + exhaustive cuDNN workspaces took the GPU
      // to its last pages (2026-12-09 Xid 31, see docs/contracts.md).
      const std::string lim = std::to_string(gpuMemB_);
      const char* k[] = {"device_id", "cudnn_conv_algo_search", "do_copy_in_default_stream", "gpu_mem_limit",
                         "arena_extend_strategy"};
      const char* v[] = {dev.c_str(), "EXHAUSTIVE", "1", lim.c_str(), "kSameAsRequested"};
      st = ort_->UpdateCUDAProviderOptions(c, k, v, 5);
    }
    if (!st) st = ort_->UpdateCUDAProviderOptionsWithValue(c, "user_compute_stream", stream_);
    if (!st) st = ort_->SessionOptionsAppendExecutionProvider_CUDA_V2(so, c);
    if (c) ort_->ReleaseCUDAProviderOptions(c);
    if (st) {
      if (trt) {  // no CUDA fallback for nodes TensorRT can't take: give up on TensorRT
        check(st, err, "CUDA EP");
        ort_->ReleaseSessionOptions(so);
        return nullptr;
      }
      fprintf(stderr, "refraktd: CUDA EP unavailable (%s), using CPU\n", ort_->GetErrorMessage(st));
      ort_->ReleaseStatus(st);
      gpu_ = false;
    } else if (!trt) {
      provider = "cuda";
    }
  }
  if (!gpu_) {
    provider = "cpu";
    drop(ort_->SetIntraOpNumThreads(so, 0));
  }
  OrtSession* sess = nullptr;
  if (!check(ort_->CreateSession(env_, o.model.c_str(), so, &sess), err, "CreateSession")) sess = nullptr;
  ort_->ReleaseSessionOptions(so);
  return sess;
}

void Engine::buildTrt(EngineOptions o) {
  auto t0 = std::chrono::steady_clock::now();
  std::string err, prov;
  bool profiled = false;
  // The builder needs its workspace plus a few copies of the weights on top of
  // the CUDA EP session: skip TensorRT when that would eat into the reserve.
  if (!vramAllows(trtWsB_ + modelB_ * 4, err)) {
    fprintf(stderr, "refraktd: TensorRT skipped (%s); staying on %s\n", err.c_str(), provider_.c_str());
    trtDone_.store(true, std::memory_order_release);
    return;
  }
  OrtSession* s = makeSession(o, true, prov, profiled, err);
  if (s) {
    // Warm up at the opt size with host tensors (ORT copies), so the first
    // frame after the switch does not pay the per-shape set-up.
    const uint32_t mw = shape_.fixed() ? shape_.w : std::clamp(roundToMultiple(o.optW, 14), kProfileMin, kProfileMax);
    const uint32_t mh = shape_.fixed() ? shape_.h : std::clamp(roundToMultiple(o.optH, 14), kProfileMin, kProfileMax);
    std::vector<float> in(size_t(mw) * mh * 3, 0.f), out(size_t(mw) * mh, 0.f);
    const int64_t inShape[4] = {1, 3, int64_t(mh), int64_t(mw)};
    const int64_t outShape4[4] = {1, 1, int64_t(mh), int64_t(mw)};
    OrtMemoryInfo* cpu = nullptr;
    OrtValue *vin = nullptr, *vout = nullptr;
    const char* inN = inName_.c_str();
    const char* outN = outName_.c_str();
    if (!ort_->CreateCpuMemoryInfo(OrtDeviceAllocator, OrtMemTypeDefault, &cpu) &&
        !ort_->CreateTensorWithDataAsOrtValue(cpu, in.data(), in.size() * 4, inShape, 4,
                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &vin) &&
        !ort_->CreateTensorWithDataAsOrtValue(cpu, out.data(), out.size() * 4,
                                              outRank_ == 4 ? outShape4 : outShape4 + 1, outRank_,
                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &vout)) {
      OrtStatus* st = ort_->Run(s, nullptr, &inN, &vin, 1, &outN, 1, &vout);
      if (st) {
        fprintf(stderr, "refraktd: TensorRT warm-up: %s\n", ort_->GetErrorMessage(st));
        ort_->ReleaseStatus(st);
      }
    }
    if (vin) ort_->ReleaseValue(vin);
    if (vout) ort_->ReleaseValue(vout);
    if (cpu) ort_->ReleaseMemoryInfo(cpu);
    trtSess_ = s;
    trtProvider_ = prov;
    profiled_ = profiled;
    trtReady_.store(true, std::memory_order_release);
    fprintf(stderr, "refraktd: %s session ready after %.1f s (was serving on %s)\n", prov.c_str(),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), provider_.c_str());
  } else {
    fprintf(stderr, "refraktd: TensorRT session failed (%s); staying on %s\n", err.c_str(), provider_.c_str());
  }
  trtDone_.store(true, std::memory_order_release);
}

bool Engine::trtSizeOk(uint32_t w, uint32_t h) const {
  if (shape_.fixed() || !profiled_) return true;
  uint32_t mw = 0, mh = 0;
  modelSizeFor(shape_, w, h, mw, mh);
  return mw >= kProfileMin && mh >= kProfileMin && mw <= kProfileMax && mh <= kProfileMax;
}

bool Engine::useTrt() const {
  return trtReady_.load(std::memory_order_acquire) && w_ && trtSizeOk(w_, h_);
}

void Engine::waitTrt() {
  if (trtThread_.joinable()) trtThread_.join();
}

bool Engine::createSession(const EngineOptions& o, std::string& err) {
  if (gpu_) {
    // Driver ordinal == runtime ordinal unless CUDA_VISIBLE_DEVICES reorders; good enough.
    ortDevice_ = o.device >= 0 ? o.device : 0;
    for (int i = 0; i < 16; ++i) {
      cu::CUdevice d;
      if (cu_.DeviceGet(&d, i) != 0) break;
      if (d == dev_) ortDevice_ = i;
    }
  }
  auto drop = [this](OrtStatus* st) { if (st) ort_->ReleaseStatus(st); };
  bool unused = false;
  sess_ = makeSession(o, false, provider_, unused, err);
  if (!sess_) return false;

  OrtAllocator* alloc = nullptr;
  drop(ort_->GetAllocatorWithDefaultOptions(&alloc));
  char* nm = nullptr;
  if (!ort_->SessionGetInputName(sess_, 0, alloc, &nm) && nm) {
    inName_ = nm;
    drop(ort_->AllocatorFree(alloc, nm));
  }
  nm = nullptr;
  if (!ort_->SessionGetOutputName(sess_, 0, alloc, &nm) && nm) {
    outName_ = nm;
    drop(ort_->AllocatorFree(alloc, nm));
  }
  // Model input/output shapes: fixed-size exports carry H/W in the graph.
  OrtTypeInfo* ti = nullptr;
  if (!ort_->SessionGetInputTypeInfo(sess_, 0, &ti) && ti) {
    const OrtTensorTypeAndShapeInfo* tsi = nullptr;
    size_t nd = 0;
    if (!ort_->CastTypeInfoToTensorInfo(ti, &tsi) && tsi && !ort_->GetDimensionsCount(tsi, &nd) && nd <= 8) {
      int64_t d[8] = {};
      if (!ort_->GetDimensions(tsi, d, nd)) shape_ = shapeFromDims(d, nd);
    }
    ort_->ReleaseTypeInfo(ti);
  }
  ti = nullptr;
  if (!ort_->SessionGetOutputTypeInfo(sess_, 0, &ti) && ti) {
    const OrtTensorTypeAndShapeInfo* tsi = nullptr;
    size_t nd = 0;
    if (!ort_->CastTypeInfoToTensorInfo(ti, &tsi) && tsi && !ort_->GetDimensionsCount(tsi, &nd) && (nd == 3 || nd == 4))
      outRank_ = nd;
    ort_->ReleaseTypeInfo(ti);
  }
  if (o.verbose) {
    if (shape_.fixed()) fprintf(stderr, "refraktd: model input fixed %ux%u (frames are resampled)\n", shape_.w, shape_.h);
    else fprintf(stderr, "refraktd: model input dynamic\n");
  }
  if (!gpu_)
    return check(ort_->CreateCpuMemoryInfo(OrtDeviceAllocator, OrtMemTypeDefault, &memInfo_), err,
                 "CreateCpuMemoryInfo");
  if (!check(ort_->CreateMemoryInfo("Cuda", OrtDeviceAllocator, ortDevice_, OrtMemTypeDefault, &memInfo_), err,
             "CreateMemoryInfo"))
    return false;
  // TensorRT: built in the background; the CUDA EP session above serves meanwhile.
  const bool tryTrt = o.trt == 1 || (o.trt < 0 && trtLibs_ && !getenv("REFRAKT_DEPTH_NO_TRT"));
  if (tryTrt) {
    if (o.verbose) fprintf(stderr, "refraktd: serving on %s while the TensorRT session is built\n", provider_.c_str());
    trtThread_ = std::thread(&Engine::buildTrt, this, o);
  }
  return true;
}

bool Engine::init(const EngineOptions& o, std::string& err) {
  modelName_ = o.model.substr(o.model.find_last_of('/') + 1);
  if (modelName_.ends_with(".onnx")) modelName_.resize(modelName_.size() - 5);
  if (!exists(o.model)) {
    err = "model not found: " + o.model + " (run `refrakt install` or pass --model)";
    return false;
  }
  std::string prov = o.provider;
  if (const char* e = getenv("REFRAKT_DEPTH_PROVIDER"); e && *e) prov = e;
  if (prov == "vulkan") return initVulkan(o, err);
  if (prov != "auto" && prov != "tensorrt" && prov != "cuda" && prov != "cpu") {
    err = "unknown depth provider '" + prov + "' (auto, tensorrt, cuda, cpu, vulkan)";
    return false;
  }
  if (prov == "auto" && !o.cpu) {
    // No CUDA device (AMD / Intel, or NVIDIA without the CUDA driver): ONNX Runtime could only
    // run on the CPU, so the Vulkan backend goes first (same choice as probeProviders' "auto").
    cu::Api api;
    std::string cerr;
    int n = 0;
    const bool cuda = api.load(cerr) && api.Init(0) == 0 && api.DeviceGetCount(&n) == 0 && n > 0;
    std::string verr;
    if (!cuda && initVulkan(o, verr)) {
      if (o.verbose) fprintf(stderr, "refraktd: no CUDA device; using the Vulkan backend\n");
      return true;
    }
  }
  if (!loadOrt(o, err)) {
    // auto: no ONNX Runtime (e.g. AMD/Intel without onnxruntime-cuda): the Vulkan backend.
    std::string verr;
    if (prov == "auto" && initVulkan(o, verr)) {
      fprintf(stderr, "refraktd: ONNX Runtime unavailable (%s); using the Vulkan backend\n", err.c_str());
      err.clear();
      return true;
    }
    if (prov == "auto") err += "; Vulkan backend: " + verr;
    return false;
  }
  auto envMB = [](const char* name, uint64_t def) {
    const char* e = getenv(name);
    return (e && *e ? strtoull(e, nullptr, 10) : def) << 20;
  };
  reserveB_ = envMB("REFRAKT_DEPTH_VRAM_RESERVE_MB", o.vramReserveMB);
  gpuMemB_ = envMB("REFRAKT_DEPTH_GPU_MEM_MB", o.gpuMemMB);
  trtWsB_ = envMB("REFRAKT_TRT_WORKSPACE_MB", o.trtWorkspaceMB);
  if (FILE* f = fopen(o.model.c_str(), "rb")) {
    fseek(f, 0, SEEK_END);
    modelB_ = uint64_t(std::max(0L, ftell(f)));
    fclose(f);
  }
  gpu_ = !o.cpu;
  if (gpu_) {
    std::string cerr;
    if (!initCuda(o, cerr)) {
      fprintf(stderr, "refraktd: CUDA unavailable (%s), using CPU\n", cerr.c_str());
      gpu_ = false;
    } else if (!vramAllows(modelB_ * 3 + (256ull << 20), cerr)) {
      // Starting a CUDA session on an almost full GPU is what faulted on
      // 2026-12-09 (Xid 31 while the driver could not get page-table memory).
      fprintf(stderr, "refraktd: %s; using CPU\n", cerr.c_str());
      gpu_ = false;
    }
  }
  return createSession(o, err);
}

void Engine::freeBuffers() {
  if (!cu_.lib || !ctx_) return;
  cu_.CtxSetCurrent(ctx_);
  if (stream_) cu_.StreamSynchronize(stream_);  // nothing queued may still touch them
  for (cu::CUdeviceptr* p : {&dNchw_, &dDepth_, &dMm_, &dIn_, &dOut_})
    if (*p) {
      cu_.MemFree(*p);
      *p = 0;
    }
}

bool Engine::prepare(uint32_t w, uint32_t h, std::string& err) {
  if (w == w_ && h == h_) return true;
#ifdef REFRAKT_HAVE_VK_DEPTH
  if (vk_) {
    if (!vk_->prepare(w, h, err)) {
      w_ = h_ = 0;
      return false;
    }
    w_ = w, h_ = h, mw_ = vk_->modelWidth(), mh_ = vk_->modelHeight();
    return true;
  }
#endif
  if (!sizeOk(w, h)) {
    err = shape_.fixed() ? "frame resolution must be in 1..4096"
                         : "model resolution must be a multiple of 14 in 14..4096";
    return false;
  }
  if (poisoned()) {
    err = "CUDA context lost: " + poisonWhy_;
    return false;
  }
  freeBuffers();
  w_ = h_ = 0;
  uint32_t mw = 0, mh = 0;
  modelSizeFor(shape_, w, h, mw, mh);
  if (!mw || !mh || mw > 4096 || mh > 4096) {
    err = "model size out of range";
    return false;
  }
  const size_t n = size_t(w) * h, m = size_t(mw) * mh;
  auto fail = [&] {
    freeBuffers();
    w_ = h_ = 0;
    return false;
  };
  if (gpu_) {
    cu_.CtxSetCurrent(ctx_);
    // Our buffers plus a rough share for ORT's activations (its arena is capped).
    if (!vramAllows(m * 16 + n * 6 + m * 64, err)) return false;
    if (!cuOk(cu_.MemAlloc(&dNchw_, m * 3 * 4), err, "cuMemAlloc") ||
        !cuOk(cu_.MemAlloc(&dDepth_, m * 4), err, "cuMemAlloc") || !cuOk(cu_.MemAlloc(&dMm_, 16), err, "cuMemAlloc") ||
        !cuOk(cu_.MemAlloc(&dIn_, n * 4), err, "cuMemAlloc") || !cuOk(cu_.MemAlloc(&dOut_, n * 2), err, "cuMemAlloc"))
      return fail();
  } else {
    hNchw_.resize(m * 3);
    hDepth_.resize(m);
    hDepthIo_.resize(n);
  }
  w_ = w, h_ = h, mw_ = mw, mh_ = mh;
  // Warm-up (first run with a new shape picks conv algorithms / builds engines).
  std::vector<uint8_t> grey(n * 4, 128);
  std::vector<uint16_t> out(n);
  RangeTracker rt;
  for (int i = 0; i < 2; ++i)
    if (!runHost(grey.data(), out.data(), rt, err)) return fail();
  return true;
}

bool Engine::runOrt(void* in, void* out, bool device, std::string& err) {
  (void)device;
  const int64_t inShape[4] = {1, 3, int64_t(mh_), int64_t(mw_)};
  const int64_t outShape4[4] = {1, 1, int64_t(mh_), int64_t(mw_)};
  const int64_t* outShape = outRank_ == 4 ? outShape4 : outShape4 + 1;
  const size_t n = size_t(mw_) * mh_;
  const bool trt = useTrt();
  OrtSession* sess = trt ? trtSess_ : sess_;
  if (trt && !trtLogged_) {
    fprintf(stderr, "refraktd: frames now run on %s\n", trtProvider_.c_str());
    trtLogged_ = true;
  }
  OrtValue *vin = nullptr, *vout = nullptr;
  OrtIoBinding* b = nullptr;
  bool ok = check(ort_->CreateTensorWithDataAsOrtValue(memInfo_, in, n * 3 * 4, inShape, 4,
                                                       ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &vin),
                  err, "input tensor") &&
            check(ort_->CreateTensorWithDataAsOrtValue(memInfo_, out, n * 4, outShape, outRank_,
                                                       ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &vout),
                  err, "output tensor") &&
            check(ort_->CreateIoBinding(sess, &b), err, "CreateIoBinding") &&
            check(ort_->BindInput(b, inName_.c_str(), vin), err, "BindInput") &&
            check(ort_->BindOutput(b, outName_.c_str(), vout), err, "BindOutput") &&
            check(ort_->RunWithBinding(sess, nullptr, b), err, "Run");
  if (b) ort_->ReleaseIoBinding(b);
  if (vin) ort_->ReleaseValue(vin);
  if (vout) ort_->ReleaseValue(vout);
  return ok;
}

bool Engine::runDevice(cu::CUdeviceptr rgba, cu::CUdeviceptr outHalf, RangeTracker& rt, std::string& err) {
  if (!gpu_) {
    err = "runDevice without GPU";
    return false;
  }
  if (poisoned()) {
    err = "CUDA context lost: " + poisonWhy_;
    return false;
  }
  if (!w_ || !dNchw_ || !rgba || !outHalf) {
    err = "engine not prepared";
    return false;
  }
  cu_.CtxSetCurrent(ctx_);
  cu::faultFrame();  // REFRAKT_DEPTH_FAULT (tests): no-op unless armed
  // Every early return below first drains the stream: work already queued
  // reads the caller's buffers (a client's imported memory), which may be
  // freed as soon as we return.
  auto bail = [&](const char* what) {
    if (err.empty()) err = what;
    syncStream();
    return false;
  };
  const uint32_t n = mw_ * mh_;
  const bool rs = mw_ != w_ || mh_ != h_;
  if (!(rs ? k_.prepResample(rgba, dNchw_, w_, h_, mw_, mh_, stream_) : k_.prep(rgba, dNchw_, w_, h_, stream_)))
    return bail("prep kernel launch failed");
  if (!runOrt(reinterpret_cast<void*>(dNchw_), reinterpret_cast<void*>(dDepth_), true, err)) return bail("Run");
  uint32_t mm[2] = {0xffffffffu, 0u};
  if (!cuOk(cu_.MemcpyHtoDAsync(dMm_, mm, 8, stream_), err, "cuMemcpyHtoDAsync")) return bail("");
  if (!k_.minmax(dDepth_, n, dMm_, stream_)) return bail("minmax kernel launch failed");
  if (!cuOk(cu_.MemcpyDtoHAsync(mm, dMm_, 8, stream_), err, "cuMemcpyDtoHAsync")) return bail("");
  cu::CUresult r = cu_.StreamSynchronize(stream_);
  if (!cuOk(r, err, "CUDA")) return false;
  rt.update(cu::keyToFloat(mm[0]), cu::keyToFloat(mm[1]));
  const float inv = 1.f / std::max(rt.hi - rt.lo, 1e-6f);
  if (!(rs ? k_.normResample(dDepth_, outHalf, mw_, mh_, w_, h_, rt.lo, inv, stream_)
           : k_.norm(dDepth_, outHalf, n, rt.lo, inv, stream_)))
    return bail("norm kernel launch failed");
  // Scene scale (fog): raw output to host (model res, ~0.6 MB), robust percentiles.
  hScale_.resize(n);
  const bool scaleOk = cu_.MemcpyDtoHAsync(hScale_.data(), dDepth_, size_t(n) * sizeof(float), stream_) == 0;
  if (!cuOk(cu_.StreamSynchronize(stream_), err, "CUDA")) return false;
  if (scaleOk) {
    float lo, hi;
    robustRange(hScale_.data(), n, lo, hi, 0.02f);
    lastFarRatio_ = sceneFarRatio(lo, hi);
  } else {
    lastFarRatio_ = 0.f;
  }
  return true;
}

bool Engine::runHost(const uint8_t* rgba, uint16_t* outHalf, RangeTracker& rt, std::string& err) {
#ifdef REFRAKT_HAVE_VK_DEPTH
  if (vk_) {
    bool ok = vk_->runHost(rgba, outHalf, rt, err);
    if (ok) lastFarRatio_ = vk_->lastFarRatio();
    return ok;
  }
#endif
  const size_t n = size_t(w_) * h_;
  if (gpu_) {
    if (poisoned()) {
      err = "CUDA context lost: " + poisonWhy_;
      return false;
    }
    if (!dIn_ || !dOut_) {
      err = "engine not prepared";
      return false;
    }
    cu_.CtxSetCurrent(ctx_);
    if (!cuOk(cu_.MemcpyHtoDAsync(dIn_, rgba, n * 4, stream_), err, "cuMemcpyHtoDAsync")) {
      syncStream();
      return false;
    }
    if (!runDevice(dIn_, dOut_, rt, err)) return false;
    bool ok = cuOk(cu_.MemcpyDtoHAsync(outHalf, dOut_, n * 2, stream_), err, "cuMemcpyDtoHAsync");
    // Always drain: outHalf is the caller's memory (possibly a client's mmap).
    std::string serr;
    if (!cuOk(cu_.StreamSynchronize(stream_), serr, "CUDA") && ok) err = serr, ok = false;
    return ok;
  }
  const size_t m = size_t(mw_) * mh_;
  const bool rs = mw_ != w_ || mh_ != h_;
  if (rs) {
    auto small = resizeRgba8(rgba, w_, h_, mw_, mh_);
    rgba8ToNchw(small.data(), mw_, mh_, hNchw_.data());
  } else {
    rgba8ToNchw(rgba, w_, h_, hNchw_.data());
  }
  if (!runOrt(hNchw_.data(), hDepth_.data(), false, err)) return false;
  float lo, hi;
  robustRange(hDepth_.data(), m, lo, hi);
  rt.update(lo, hi);
  {
    float slo, shi;
    robustRange(hDepth_.data(), m, slo, shi, 0.02f);
    lastFarRatio_ = sceneFarRatio(slo, shi);
  }
  if (rs) {
    resizeFloat(hDepth_.data(), mw_, mh_, hDepthIo_.data(), w_, h_);
    normalizeToHalf(hDepthIo_.data(), n, rt.lo, rt.hi, outHalf);
  } else {
    normalizeToHalf(hDepth_.data(), n, rt.lo, rt.hi, outHalf);
  }
  return true;
}

}  // namespace refrakt::depthd
