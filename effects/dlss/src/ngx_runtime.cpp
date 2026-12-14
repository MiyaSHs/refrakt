// SPDX-License-Identifier: MIT-0
#include "ngx_runtime.h"

#include "dlss_logic.h"

#include <dlfcn.h>
#include <pthread.h>
#include <sys/stat.h>

#include <condition_variable>
#include <mutex>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace refrakt::dlss {

std::wstring widen(const std::string& s) { return std::wstring(s.begin(), s.end()); }

NgxCore& core() {
  static NgxCore c;
  return c;
}

namespace {
struct NgxThread {
  std::mutex m;
  std::condition_variable cv;
  void (*fn)(void*) = nullptr;
  void* arg = nullptr;
  bool busy = false, done = false, ok = false;
  pthread_t tid{};
  std::mutex callers;  // one call at a time

  static void* main(void* self) {
    auto* t = static_cast<NgxThread*>(self);
    std::unique_lock lk(t->m);
    for (;;) {
      t->cv.wait(lk, [t] { return t->busy && !t->done; });
      t->fn(t->arg);
      t->done = true;
      t->cv.notify_all();
    }
    return nullptr;
  }
  bool start() {
    pthread_attr_t a;
    pthread_attr_init(&a);
    pthread_attr_setstacksize(&a, size_t(64) << 20);
    ok = pthread_create(&tid, &a, &NgxThread::main, this) == 0;
    pthread_attr_destroy(&a);
    if (ok) pthread_detach(tid);
    return ok;
  }
};
}  // namespace

void runOnNgxThread(void (*fn)(void*), void* arg) {
  static const bool inlineCalls = [] {
    const char* e = std::getenv("REFRAKT_NGX_THREAD");
    return e && e[0] == '0';
  }();
  static NgxThread* t = [] {
    auto* n = new NgxThread();  // never destroyed: lives as long as the process
    return inlineCalls || !n->start() ? nullptr : n;
  }();
  if (!t || pthread_equal(pthread_self(), t->tid)) {
    fn(arg);
    return;
  }
  std::lock_guard one(t->callers);
  std::unique_lock lk(t->m);
  t->fn = fn;
  t->arg = arg;
  t->done = false;
  t->busy = true;
  t->cv.notify_all();
  t->cv.wait(lk, [t] { return t->done; });
  t->busy = false;
}

static bool isDir(const std::string& p) {
  struct stat st {};
  return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

namespace {
// Minimal NVSDK_NGX_Parameter implementation for the Init_Ext2 route: a plain
// key/value store. REFRAKT_NGX_LOG=1 prints every key the core asks for.
class InitParams final : public NVSDK_NGX_Parameter {
 public:
  void Set(const char* n, unsigned long long v) override { u_[n] = v; }
  void Set(const char* n, float v) override { f_[n] = v; }
  void Set(const char* n, double v) override { f_[n] = v; }
  void Set(const char* n, unsigned int v) override { u_[n] = v; }
  void Set(const char* n, int v) override { u_[n] = static_cast<unsigned long long>(v); }
  void Set(const char* n, ID3D11Resource* v) override { p_[n] = v; }
  void Set(const char* n, ID3D12Resource* v) override { p_[n] = v; }
  void Set(const char* n, void* v) override { p_[n] = v; }
  NVSDK_NGX_Result Get(const char* n, unsigned long long* o) const override { return getU(n, o); }
  NVSDK_NGX_Result Get(const char* n, float* o) const override { return getF(n, o); }
  NVSDK_NGX_Result Get(const char* n, double* o) const override { return getF(n, o); }
  NVSDK_NGX_Result Get(const char* n, unsigned int* o) const override { return getU(n, o); }
  NVSDK_NGX_Result Get(const char* n, int* o) const override { return getU(n, o); }
  NVSDK_NGX_Result Get(const char* n, ID3D11Resource** o) const override { return getP(n, o); }
  NVSDK_NGX_Result Get(const char* n, ID3D12Resource** o) const override { return getP(n, o); }
  NVSDK_NGX_Result Get(const char* n, void** o) const override { return getP(n, o); }
  void Reset() override { u_.clear(); f_.clear(); p_.clear(); }
  bool verbose = false;

 private:
  template <class T> NVSDK_NGX_Result getU(const char* n, T* o) const {
    auto it = u_.find(n);
    trace(n, it != u_.end());
    if (it == u_.end()) return NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    *o = static_cast<T>(it->second);
    return NVSDK_NGX_Result_Success;
  }
  template <class T> NVSDK_NGX_Result getF(const char* n, T* o) const {
    auto it = f_.find(n);
    trace(n, it != f_.end());
    if (it == f_.end()) return NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    *o = static_cast<T>(it->second);
    return NVSDK_NGX_Result_Success;
  }
  template <class T> NVSDK_NGX_Result getP(const char* n, T** o) const {
    auto it = p_.find(n);
    trace(n, it != p_.end());
    if (it == p_.end()) return NVSDK_NGX_Result_FAIL_UnsupportedParameter;
    *o = static_cast<T*>(it->second);
    return NVSDK_NGX_Result_Success;
  }
  void trace(const char* n, bool hit) const {
    if (verbose) std::fprintf(stderr, "[refrakt ngx] init param query %s (%s)\n", n ? n : "?", hit ? "set" : "unset");
  }
  std::map<std::string, unsigned long long> u_;
  std::map<std::string, double> f_;
  std::map<std::string, void*> p_;
};
InitParams g_initParams;
}  // namespace

bool NgxCore::load() {
  if (lib) return true;
  byoDir = byoDirFromEnv(std::getenv("REFRAKT_NGX_DIR"), std::getenv("XDG_DATA_HOME"),
                         std::getenv("HOME"));
  for (const auto& cand : coreLibraryCandidates(byoDir)) {
    if (cand.find('/') != std::string::npos) {
      struct stat st {};
      if (::stat(cand.c_str(), &st) != 0) continue;
    }
    lib = ::dlopen(cand.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (lib) {
      path = cand;
      break;
    }
  }
  if (!lib) return false;
#define SYM(field, name) field = reinterpret_cast<decltype(field)>(::dlsym(lib, name))
  SYM(RequiredExtensions, "NVSDK_NGX_VULKAN_RequiredExtensions");
  SYM(Init, "NVSDK_NGX_VULKAN_Init");
  SYM(InitExt2, "NVSDK_NGX_VULKAN_Init_Ext2");
  SYM(Shutdown1, "NVSDK_NGX_VULKAN_Shutdown1");
  SYM(Shutdown0, "NVSDK_NGX_VULKAN_Shutdown");
  SYM(GetCapabilityParameters, "NVSDK_NGX_VULKAN_GetCapabilityParameters");
  SYM(AllocateParameters, "NVSDK_NGX_VULKAN_AllocateParameters");
  SYM(DestroyParameters, "NVSDK_NGX_VULKAN_DestroyParameters");
  SYM(CreateFeature1, "NVSDK_NGX_VULKAN_CreateFeature1");
  SYM(EvaluateFeature, "NVSDK_NGX_VULKAN_EvaluateFeature");
  SYM(ReleaseFeature, "NVSDK_NGX_VULKAN_ReleaseFeature");
#undef SYM
  if (!Init || !AllocateParameters || !CreateFeature1 || !EvaluateFeature || !ReleaseFeature) {
    unload();
    return false;
  }
  return true;
}

void NgxCore::unload() {
  if (lib) ::dlclose(lib);
  lib = nullptr;
}

void NgxCore::applyModelDir(const std::string& runtimeDir) {
  modelDir = modelDirFrom(std::getenv("REFRAKT_NGX_MODEL_DIR"), byoDir, isDir(byoDir + "/models"));
  if (modelDir.empty()) return;
  if (const char* c = std::getenv("__NGX_CONF_FILE"); c && *c) return;  // user's own config wins
  ::mkdir(modelDir.c_str(), 0700);
  const std::string conf = runtimeDir + "/nvidia-ngx-conf.json";
  if (FILE* f = std::fopen(conf.c_str(), "w")) {
    const std::string j = ngxConfJson(modelDir);
    std::fwrite(j.data(), 1, j.size(), f);
    std::fclose(f);
    ::setenv("__NGX_CONF_FILE", conf.c_str(), 1);
  }
}

bool NgxCore::shutdown() {
  if (!Shutdown0) return false;
  return succeeded(ngxCall([&] { return Shutdown0(); }));
}

std::vector<std::string> NgxCore::requiredDeviceExtensions() {
  std::vector<std::string> out;
  if (!RequiredExtensions) return out;
  unsigned int ni = 0, nd = 0;
  const char** ie = nullptr;
  const char** de = nullptr;
  if (!succeeded(ngxCall([&] { return RequiredExtensions(&ni, &ie, &nd, &de); }))) return out;
  for (unsigned i = 0; i < nd && de; ++i)
    if (de[i]) out.emplace_back(de[i]);
  return out;
}

std::vector<std::string> NgxCore::requiredInstanceExtensions() {
  std::vector<std::string> out;
  if (!RequiredExtensions) return out;
  unsigned int ni = 0, nd = 0;
  const char** ie = nullptr;
  const char** de = nullptr;
  if (!succeeded(ngxCall([&] { return RequiredExtensions(&ni, &ie, &nd, &de); }))) return out;
  for (unsigned i = 0; i < ni && ie; ++i)
    if (ie[i]) out.emplace_back(ie[i]);
  return out;
}

NVSDK_NGX_Result NgxCore::init(VkInstance inst, VkPhysicalDevice phys, VkDevice dev,
                               PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa,
                               const std::string& how) {
  // Logs/temp files: $XDG_RUNTIME_DIR/refrakt/ngx (fallback /tmp).
  const char* rt = std::getenv("XDG_RUNTIME_DIR");
  std::string dp = std::string(rt && *rt ? rt : "/tmp") + "/refrakt";
  ::mkdir(dp.c_str(), 0700);
  dp += "/ngx";
  ::mkdir(dp.c_str(), 0700);
  dataPath = widen(dp);
  applyModelDir(dp);

  std::string driverDir;
  Dl_info di{};
  if (Init && ::dladdr(reinterpret_cast<void*>(Init), &di) && di.dli_fname) {
    driverDir = di.dli_fname;
    auto slash = driverDir.rfind('/');
    driverDir = slash == std::string::npos ? std::string() : driverDir.substr(0, slash);
  }
  searchPathsW.clear();
  for (const auto& p : featureSearchPaths(byoDir, isDir(byoDir), driverDir))
    searchPathsW.push_back(widen(p));
  searchPathPtrs.clear();
  for (auto& w : searchPathsW) searchPathPtrs.push_back(w.c_str());
  featureInfo = {};
  featureInfo.PathListInfo.Path = searchPathPtrs.data();
  featureInfo.PathListInfo.Length = static_cast<unsigned>(searchPathPtrs.size());
  featureInfo.LoggingInfo.MinimumLoggingLevel =
      std::getenv("REFRAKT_NGX_LOG") ? NVSDK_NGX_LOGGING_LEVEL_VERBOSE : NVSDK_NGX_LOGGING_LEVEL_OFF;

  // Generic application id (no NVIDIA-issued id): any value; NGX falls back to
  // default per-app settings.
  constexpr unsigned long long kAppId = 0x52454652ull;  // "REFR"
  NVSDK_NGX_Result r = NVSDK_NGX_Result_Fail;
  if (how != "ext2" && Init)
    r = ngxCall([&] {
      return Init(kAppId, dataPath.c_str(), inst, phys, dev, gipa, gdpa, &featureInfo, NVSDK_NGX_Version_API);
    });
  if (!succeeded(r) && how != "init" && InitExt2)
  {
    g_initParams.Reset();
    g_initParams.verbose = std::getenv("REFRAKT_NGX_LOG") != nullptr;
    r = ngxCall([&] {
      return InitExt2(kAppId, dataPath.c_str(), inst, phys, dev, gipa, gdpa, NVSDK_NGX_Version_API, &g_initParams);
    });
  }
  return r;
}

}  // namespace refrakt::dlss
