// SPDX-License-Identifier: MIT-0
// Loader interface, instance/device dispatch chaining, queue tracking.
#include "layer.h"
#include "input_feed.h"
#include "probe.h"

#include "blockguard.h"
#include "injector.h"
#include "layer_order.h"

#include <refrakt/effect.h>
#include <refrakt/log.h>

#ifdef REFRAKT_HAVE_LATENCY
#include <refrakt/latency/device_ext.h>
#endif

#ifdef REFRAKT_HAVE_MOTION
#include <refrakt/motion/motion_layer.h>
#endif
#ifdef REFRAKT_HAVE_ANALYSIS
#include <refrakt_analysis/analysis.h>
#endif
#ifdef REFRAKT_HAVE_FX
#include <refrakt_fx/fx_effect.h>
#endif
#ifdef REFRAKT_HAVE_DEPTH
#include <vk_glue.h>
#endif
#ifdef REFRAKT_HAVE_DLSS
#include <refrakt_dlss/dlss_layer.h>
#endif

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>

#define REFRAKT_EXPORT extern "C" __attribute__((visibility("default")))

namespace refrakt::layer {

namespace {

std::mutex g_mapMtx;
// Deliberately leaked: apps (gamescope) often exit() without vkDestroyDevice. Static
// destructors would then tear down swapchain state and call vkDestroy* into lower
// layers/driver that are already gone (segfault at exit, seen under validation).
auto& g_instances = *new std::unordered_map<void*, std::unique_ptr<InstanceData>>;
auto& g_devices = *new std::unordered_map<void*, std::unique_ptr<DeviceData>>;
// physical device -> instance (physical devices share the instance's dispatch key
// with the loader, but keep an explicit map to be robust).
std::unordered_map<VkPhysicalDevice, InstanceData*> g_physToInst;
std::once_flag g_effectsOnce;

const char* processName() {
  static const std::string n = selfProcessName();  // survives Wine's argv rewrite
  return n.c_str();
}

VkLayerInstanceCreateInfo* findInstanceLink(const VkInstanceCreateInfo* ci) {
  auto* p = reinterpret_cast<VkLayerInstanceCreateInfo*>(const_cast<void*>(ci->pNext));
  while (p) {
    if (p->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && p->function == VK_LAYER_LINK_INFO)
      return p;
    p = reinterpret_cast<VkLayerInstanceCreateInfo*>(const_cast<void*>(p->pNext));
  }
  return nullptr;
}

VkLayerDeviceCreateInfo* findDeviceInfo(const VkDeviceCreateInfo* ci, VkLayerFunction fn) {
  auto* p = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(ci->pNext));
  while (p) {
    if (p->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && p->function == fn) return p;
    p = reinterpret_cast<VkLayerDeviceCreateInfo*>(const_cast<void*>(p->pNext));
  }
  return nullptr;
}

#ifdef REFRAKT_HAVE_MOTION
// The NVOF device patch (extension + extra optical-flow queue) is only applied
// when REFRAKT_MOTION_BACKEND / [provider.motion] backend ask for nvof or auto;
// the default compute backend needs none (same rule as the motion provider).
// Switching to nvof therefore needs an application restart.
bool wantMotionNvof(const refrakt::Config& cfg) {
  auto b = cfg.get("provider.motion", "backend");
  return refrakt::motion::parseBackendChoice(std::getenv("REFRAKT_MOTION_BACKEND"), b ? b->c_str() : nullptr) !=
         refrakt::motion::BackendChoice::Compute;
}
#endif

bool hasExt(const std::vector<VkExtensionProperties>& v, const char* name) {
  for (auto& e : v)
    if (std::strcmp(e.extensionName, name) == 0) return true;
  return false;
}

// Adds our optional device extensions and the storage-without-format features.
// Must outlive the vkCreateDevice call. restore() undoes the in-place write
// into the application's VkPhysicalDeviceFeatures2 (if any).
class DevicePatch {
 public:
  const VkDeviceCreateInfo* apply(const VkDeviceCreateInfo& in, InstanceData* inst,
                                  VkPhysicalDevice phys,
                                  const std::vector<VkExtensionProperties>& avail,
                                  const std::vector<std::string>* chain = nullptr) {
    ci_ = in;
    // --- extensions
    for (uint32_t i = 0; i < in.enabledExtensionCount; ++i) names_.push_back(in.ppEnabledExtensionNames[i]);
    auto requested = [&](const char* n) {
      for (auto* s : names_)
        if (std::strcmp(s, n) == 0) return true;
      return false;
    };
    VkPhysicalDeviceProperties pp{};
    inst->GetPhysicalDeviceProperties(phys, &pp);
    const bool v11 = inst->apiVersion >= VK_API_VERSION_1_1 && pp.apiVersion >= VK_API_VERSION_1_1;
    // External memory/semaphore fds: used by the depth daemon client (dma-buf / sync_file).
    const char* extra[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
                           VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
                           VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME};
    if (v11 && std::getenv("REFRAKT_NO_EXTERNAL_FD") == nullptr) {
      for (const char* n : extra) {
        if (!hasExt(avail, n)) break;  // dma_buf depends on memory_fd: stop at the first gap
        if (!requested(n)) {
          names_.push_back(n);
          modified_ = true;
        }
      }
    }
    // Mutable-format swapchains: sRGB swapchains are processed through a UNORM
    // view (needs VK_KHR_swapchain; maintenance2 + image_format_list are core in 1.2).
    if (requested(VK_KHR_SWAPCHAIN_EXTENSION_NAME) && hasExt(avail, VK_KHR_SWAPCHAIN_MUTABLE_FORMAT_EXTENSION_NAME)) {
      const bool v12 = inst->apiVersion >= VK_API_VERSION_1_2 && pp.apiVersion >= VK_API_VERSION_1_2;
      bool deps = v12;
      if (!deps && v11 && hasExt(avail, VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME)) {
        deps = true;
        if (!requested(VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME)) names_.push_back(VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME);
      }
      if (deps) {
        if (!requested(VK_KHR_SWAPCHAIN_MUTABLE_FORMAT_EXTENSION_NAME)) {
          names_.push_back(VK_KHR_SWAPCHAIN_MUTABLE_FORMAT_EXTENSION_NAME);
          modified_ = true;
        }
        mutableFormat_ = true;
      }
    }
#ifdef REFRAKT_HAVE_DLSS
    if (chain) refrakt::dlss::appendDeviceExtensions(*chain, avail, names_, modified_);
#else
    (void)chain;
#endif
    // --- features
    VkPhysicalDeviceFeatures supported{};
    inst->GetPhysicalDeviceFeatures(phys, &supported);
    const bool canRW = supported.shaderStorageImageReadWithoutFormat &&
                       supported.shaderStorageImageWriteWithoutFormat;
    if (canRW) {
      VkPhysicalDeviceFeatures2* f2 = nullptr;
      for (auto* p = reinterpret_cast<const VkBaseInStructure*>(in.pNext); p; p = p->pNext)
        if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)
          f2 = reinterpret_cast<VkPhysicalDeviceFeatures2*>(const_cast<VkBaseInStructure*>(p));
      if (f2) {
        f2_ = f2;
        saved_ = f2->features;
        // Widening a feature request only (same idiom as latency's DeviceCreatePatch).
        f2->features.shaderStorageImageReadWithoutFormat = VK_TRUE;
        f2->features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
      } else {
        if (in.pEnabledFeatures) feats_ = *in.pEnabledFeatures;
        feats_.shaderStorageImageReadWithoutFormat = VK_TRUE;
        feats_.shaderStorageImageWriteWithoutFormat = VK_TRUE;
        ci_.pEnabledFeatures = &feats_;
      }
      storageWithoutFormat_ = true;
      modified_ = true;
    }
    ci_.enabledExtensionCount = static_cast<uint32_t>(names_.size());
    ci_.ppEnabledExtensionNames = names_.data();
    externalMemoryFd_ = requested(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    return &ci_;
  }
  void restore() {
    if (f2_) f2_->features = saved_;
    f2_ = nullptr;
  }
  bool modified() const { return modified_; }
  bool storageWithoutFormat() const { return storageWithoutFormat_; }
  bool externalMemoryFd() const { return externalMemoryFd_; }
  bool swapchainMutableFormat() const { return mutableFormat_; }

 private:
  VkDeviceCreateInfo ci_{};
  std::vector<const char*> names_;
  VkPhysicalDeviceFeatures feats_{};
  VkPhysicalDeviceFeatures2* f2_ = nullptr;
  VkPhysicalDeviceFeatures saved_{};
  bool modified_ = false, storageWithoutFormat_ = false, externalMemoryFd_ = false;
  bool mutableFormat_ = false;
};

}  // namespace

InstanceData* getInstance(void* key) {
  std::lock_guard lk(g_mapMtx);
  auto it = g_instances.find(key);
  return it == g_instances.end() ? nullptr : it->second.get();
}

DeviceData* getDevice(void* key) {
  std::lock_guard lk(g_mapMtx);
  auto it = g_devices.find(key);
  return it == g_devices.end() ? nullptr : it->second.get();
}

// [fx] section -> ReShade preprocessor defines (fx module).
static void applyFxConfigHook([[maybe_unused]] const refrakt::Config& c) {
  applyInputConfig(c);  // [input] + .fx input feed (input_feed.cpp)
#ifdef REFRAKT_HAVE_FX
  auto it = c.sections.find("fx");
  refrakt::fx::applyFxConfig(it != c.sections.end() ? it->second : std::map<std::string, std::string>{});
#endif
}

GlobalConfig& globalConfig() {
  static GlobalConfig g;
  return g;
}

refrakt::Config pollConfig(uint64_t* generation) {
  GlobalConfig& g = globalConfig();
  std::lock_guard lk(g.mtx);
  if (!g.watcher) {
    g.watcher = std::make_unique<refrakt::LayeredConfigWatcher>(
        refrakt::defaultConfigPath(),
        refrakt::profileCandidates(refrakt::profileIdentityFromEnv(processName())));
    if (!g.watcher->activeProfile().empty())
      refrakt::log(Level::Info, "config: per-game profile %s", g.watcher->activeProfile().c_str());
    for (auto& w : g.watcher->warnings()) refrakt::log(Level::Warn, "config: %s", w.c_str());
    g.generation = 1;
    applyFxConfigHook(g.watcher->current());
  } else if (g.watcher->poll()) {
    ++g.generation;
    refrakt::log(Level::Info, "config reloaded from %s", g.watcher->path().c_str());
    for (auto& w : g.watcher->warnings()) refrakt::log(Level::Warn, "config: %s", w.c_str());
    applyFxConfigHook(g.watcher->current());
  }
  if (generation) *generation = g.generation;
  return g.watcher->current();
}

std::string activeProfilePath() {
  GlobalConfig& g = globalConfig();
  std::lock_guard lk(g.mtx);
  return g.watcher ? g.watcher->activeProfile() : std::string();
}

uint64_t pollConfigGeneration() {
  GlobalConfig& g = globalConfig();
  {
    std::lock_guard lk(g.mtx);
    if (g.watcher) {
      if (g.watcher->poll()) {
        ++g.generation;
        refrakt::log(Level::Info, "config reloaded from %s", g.watcher->path().c_str());
        for (auto& w : g.watcher->warnings()) refrakt::log(Level::Warn, "config: %s", w.c_str());
        applyFxConfigHook(g.watcher->current());
      }
      return g.generation;
    }
  }
  uint64_t gen = 0;
  pollConfig(&gen);
  return gen;
}

// ---------------------------------------------------------------------------
// Instance

static VKAPI_ATTR VkResult VKAPI_CALL CreateInstance(const VkInstanceCreateInfo* ci,
                                                     const VkAllocationCallbacks* alloc,
                                                     VkInstance* out) {
  VkLayerInstanceCreateInfo* link = findInstanceLink(ci);
  if (!link || !link->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  const WsiOrder wsi = gamescopeWsiOrder(link->u.pLayerInfo);
  link->u.pLayerInfo = link->u.pLayerInfo->pNext;  // advance for the next layer
  auto next = reinterpret_cast<PFN_vkCreateInstance>(gipa(VK_NULL_HANDLE, "vkCreateInstance"));
  if (!next) return VK_ERROR_INITIALIZATION_FAILED;
  VkResult r = next(ci, alloc, out);
  if (r != VK_SUCCESS) return r;

  auto id = std::make_unique<InstanceData>();
  id->instance = *out;
  id->gipa = gipa;
  id->apiVersion = (ci->pApplicationInfo && ci->pApplicationInfo->apiVersion)
                       ? ci->pApplicationInfo->apiVersion
                       : VK_API_VERSION_1_0;
  if (ci->pApplicationInfo && ci->pApplicationInfo->pEngineName) id->engineName = ci->pApplicationInfo->pEngineName;
  if (ci->pApplicationInfo && ci->pApplicationInfo->pApplicationName) id->appName = ci->pApplicationInfo->pApplicationName;
#define LOAD(name) id->name = reinterpret_cast<PFN_vk##name>(gipa(*out, "vk" #name));
  LOAD(DestroyInstance)
  LOAD(EnumerateDeviceExtensionProperties)
  LOAD(GetPhysicalDeviceProperties)
  LOAD(GetPhysicalDeviceFeatures)
  LOAD(GetPhysicalDeviceQueueFamilyProperties)
  LOAD(GetPhysicalDeviceFormatProperties)
  LOAD(GetPhysicalDeviceSurfaceCapabilitiesKHR)
#undef LOAD

  refrakt::Config cfg = pollConfig(nullptr);
  id->mode = selectMode(std::getenv("REFRAKT_MODE"), cfg.get("general", "mode"), processName());
  if (blockguard::atInstance()) id->mode = Mode::Off;  // injection blocklist (no override)
  id->belowGamescopeWsi = wsi == WsiOrder::Above;
  if (id->belowGamescopeWsi && id->mode != Mode::Off)
    refrakt::log(Level::Warn, "refrakt layer is below gamescope's WSI layer (e.g. enabled via VK_INSTANCE_LAYERS): "
                 "HDR swapchains look like sRGB here; use the implicit layer or REFRAKT_HDR_COLORSPACE=hdr10|scrgb");
  refrakt::log(Level::Info, "refrakt layer: instance created in '%s' (mode %s, api %u.%u, engine '%s')",
               processName(), modeName(id->mode), VK_API_VERSION_MAJOR(id->apiVersion),
               VK_API_VERSION_MINOR(id->apiVersion), id->engineName.c_str());

  std::lock_guard lk(g_mapMtx);
  g_instances[dispatchKey(*out)] = std::move(id);
  return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL DestroyInstance(VkInstance instance, const VkAllocationCallbacks* alloc) {
  if (!instance) return;
  std::unique_ptr<InstanceData> id;
  {
    std::lock_guard lk(g_mapMtx);
    auto it = g_instances.find(dispatchKey(instance));
    if (it == g_instances.end()) return;
    id = std::move(it->second);
    g_instances.erase(it);
    for (auto i = g_physToInst.begin(); i != g_physToInst.end();)
      i = (i->second == id.get()) ? g_physToInst.erase(i) : std::next(i);
  }
  id->DestroyInstance(instance, alloc);
}

static InstanceData* instanceForPhys(VkPhysicalDevice phys) {
  // Physical devices are dispatchable and share the instance dispatch table.
  if (InstanceData* id = getInstance(dispatchKey(phys))) return id;
  std::lock_guard lk(g_mapMtx);
  auto it = g_physToInst.find(phys);
  return it == g_physToInst.end() ? nullptr : it->second;
}

// ---------------------------------------------------------------------------
// Device

static VKAPI_ATTR VkResult VKAPI_CALL CreateDevice(VkPhysicalDevice phys, const VkDeviceCreateInfo* ci,
                                                   const VkAllocationCallbacks* alloc, VkDevice* out) {
  VkLayerDeviceCreateInfo* link = findDeviceInfo(ci, VK_LAYER_LINK_INFO);
  if (!link || !link->u.pLayerInfo) return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  PFN_vkGetDeviceProcAddr gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
  link->u.pLayerInfo = link->u.pLayerInfo->pNext;
  VkLayerDeviceCreateInfo* cb = findDeviceInfo(ci, VK_LOADER_DATA_CALLBACK);

  InstanceData* inst = instanceForPhys(phys);
  auto next = reinterpret_cast<PFN_vkCreateDevice>(
      gipa(inst ? inst->instance : VK_NULL_HANDLE, "vkCreateDevice"));
  if (!next || !inst) return VK_ERROR_INITIALIZATION_FAILED;

  if (blockguard::atDevice()) inst->mode = Mode::Off;  // injection blocklist
  const bool active = inst->mode != Mode::Off;
  refrakt::Config cfg = pollConfig(nullptr);
  bool storageWithoutFormat = false, nvLL2 = false, appNvLL2 = false, extMemFd = false, mutableFmt = false;
#ifdef REFRAKT_HAVE_MOTION
  refrakt::motion::DeviceCreatePatch mpatch;  // extra optical-flow queue; must outlive vkCreateDevice
  bool motionPatched = false;
#endif
  VkResult r;
  if (!active) {
    r = next(phys, ci, alloc, out);
  } else {
    uint32_t n = 0;
    std::vector<VkExtensionProperties> avail;
    if (inst->EnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr) == VK_SUCCESS) {
      avail.resize(n);
      inst->EnumerateDeviceExtensionProperties(phys, nullptr, &n, avail.data());
      avail.resize(n);
    }
    DevicePatch patch;
    const VkDeviceCreateInfo* pci = patch.apply(*ci, inst, phys, avail, &cfg.chain);
#ifdef REFRAKT_HAVE_LATENCY
    refrakt::latency::Context lctx;
    lctx.injector = inst->mode == Mode::Injector;
    const bool wantNv = refrakt::latency::wantNvExtension(latencyModeOf(cfg.lowLatency), lctx) &&
                        inst->apiVersion >= VK_API_VERSION_1_1;
    refrakt::latency::DeviceCreatePatch lpatch;
    pci = lpatch.apply(*pci, avail, wantNv);
    bool modified = patch.modified() || lpatch.modified();
#else
    bool modified = patch.modified();
#endif
#ifdef REFRAKT_HAVE_MOTION
    pci = mpatch.apply(inst->instance, gipa, phys, *pci, wantMotionNvof(cfg));
    motionPatched = mpatch.modified();
    modified = modified || motionPatched;
#endif
    r = next(phys, pci, alloc, out);
    patch.restore();
    if (r != VK_SUCCESS && modified) {
      refrakt::log(Level::Warn, "vkCreateDevice with refrakt extras failed (%d); retrying unmodified", r);
#ifdef REFRAKT_HAVE_LATENCY
      lpatch.markFallback();
#endif
#ifdef REFRAKT_HAVE_MOTION
      mpatch.markFallback();
#endif
      r = next(phys, ci, alloc, out);
#ifdef REFRAKT_HAVE_DLSS
      if (r == VK_SUCCESS) refrakt::dlss::onDeviceCreated(*out, phys, inst->instance, gipa, gdpa, *ci);
#endif
    } else if (r == VK_SUCCESS) {
#ifdef REFRAKT_HAVE_DLSS
      refrakt::dlss::onDeviceCreated(*out, phys, inst->instance, gipa, gdpa, *pci);
#endif
      storageWithoutFormat = patch.storageWithoutFormat();
      extMemFd = patch.externalMemoryFd();
      mutableFmt = patch.swapchainMutableFormat();
#ifdef REFRAKT_HAVE_LATENCY
      nvLL2 = lpatch.nvLowLatency2Enabled();
#endif
    }
#ifdef REFRAKT_HAVE_LATENCY
    appNvLL2 = lpatch.appEnablesNvLowLatency2();
#endif
  }
  if (r != VK_SUCCESS) return r;

  auto dd = std::make_unique<DeviceData>();
  dd->device = *out;
  dd->phys = phys;
  dd->inst = inst;
  dd->mode = inst->mode;
  dd->gdpa = gdpa;
  dd->setLoaderData = cb ? cb->u.pfnSetDeviceLoaderData : nullptr;
  dd->storageWithoutFormat = storageWithoutFormat;
  dd->nvLowLatency2 = nvLL2;
#ifdef REFRAKT_HAVE_LATENCY
  dd->appNvLowLatency2 = appNvLL2;
#else
  (void)appNvLL2;
#endif
  dd->externalMemoryFd = extMemFd;
  dd->swapchainMutableFormat = mutableFmt;
#define LOAD(name) dd->name = reinterpret_cast<PFN_vk##name>(gdpa(*out, "vk" #name));
  LOAD(DestroyDevice)
  LOAD(GetDeviceQueue2)
  LOAD(CreateSwapchainKHR)
  LOAD(DestroySwapchainKHR)
  LOAD(QueuePresentKHR)
  LOAD(WaitForPresentKHR)
#undef LOAD
  dd->dispatchOk = refrakt::loadDeviceDispatch(dd->vk, inst->instance, gipa, *out, gdpa);
  inst->GetPhysicalDeviceProperties(phys, &dd->props);
  uint32_t fc = 0;
  inst->GetPhysicalDeviceQueueFamilyProperties(phys, &fc, nullptr);
  dd->families.resize(fc);
  inst->GetPhysicalDeviceQueueFamilyProperties(phys, &fc, dd->families.data());

  // Pre-populate queue -> family for every queue the app created.
  if (dd->vk.GetDeviceQueue) {
    for (uint32_t i = 0; i < ci->queueCreateInfoCount; ++i) {
      const auto& q = ci->pQueueCreateInfos[i];
      if (q.flags != 0) continue;  // protected queues need vkGetDeviceQueue2
      for (uint32_t k = 0; k < q.queueCount; ++k) {
        VkQueue queue = VK_NULL_HANDLE;
        dd->vk.GetDeviceQueue(*out, q.queueFamilyIndex, k, &queue);
        if (queue) dd->queueFamily[queue] = q.queueFamilyIndex;
      }
    }
  }

#ifdef REFRAKT_HAVE_LATENCY
  if (active) {
    refrakt::latency::NvLowLatencyFns fns;
    fns.setLatencySleepModeNV = dd->vk.SetLatencySleepModeNV;
    fns.latencySleepNV = dd->vk.LatencySleepNV;
    fns.setLatencyMarkerNV = dd->vk.SetLatencyMarkerNV;
    fns.getLatencyTimingsNV = dd->vk.GetLatencyTimingsNV;
    fns.createSemaphore = dd->vk.CreateSemaphore;
    fns.destroySemaphore = dd->vk.DestroySemaphore;
    fns.waitSemaphores = dd->vk.WaitSemaphores
                             ? dd->vk.WaitSemaphores
                             : reinterpret_cast<PFN_vkWaitSemaphores>(gdpa(*out, "vkWaitSemaphoresKHR"));
    if (!dd->nv.init(*out, fns, nvLL2) && nvLL2)
      refrakt::log(Level::Warn, "VK_NV_low_latency2 enabled but NvLowLatency::init failed");
    if (dd->mode == Mode::Injector) {
      refrakt::latency::FrameGateFns gf;
      gf.queueSubmit = dd->vk.QueueSubmit;
      gf.createFence = dd->vk.CreateFence;
      gf.destroyFence = dd->vk.DestroyFence;
      gf.waitForFences = dd->vk.WaitForFences;
      gf.resetFences = dd->vk.ResetFences;
      if (!dd->gate.init(*out, gf)) dd->gateFailed = true;
      if (const char* lp = std::getenv("REFRAKT_LL_LOG"); lp && *lp) dd->frameLog.init(*out, gf, lp);
    }
  }
#endif

  if (active) {
    // Hand the next-in-chain loaders to modules that keep their own function tables.
    auto memPropsFn = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        gipa(inst->instance, "vkGetPhysicalDeviceMemoryProperties"));
    if (memPropsFn) memPropsFn(phys, &dd->memProps);
    if (auto props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            gipa(inst->instance, "vkGetPhysicalDeviceProperties2"))) {
      VkPhysicalDeviceIDProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
      VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
      p2.pNext = &idp;
      props2(phys, &p2);
      std::memcpy(dd->deviceUUID, idp.deviceUUID, VK_UUID_SIZE);
    }
#ifdef REFRAKT_HAVE_MOTION
    // NVOF when the patch enabled it (extra OF queue); the present path calls
    // collectSubmitSync()/afterSubmit() around its submits. Otherwise compute fallback.
    refrakt::motion::onDeviceCreated(*out, phys, inst->instance, gipa, gdpa, dd->setLoaderData,
                                     motionPatched ? &mpatch : nullptr);
#endif
#ifdef REFRAKT_HAVE_ANALYSIS
    refrakt::analysis::setDeviceLoader(*out, gdpa, dd->memProps);
#endif
#ifdef REFRAKT_HAVE_FX
    refrakt::fx::setDeviceProcAddr(gdpa);
    refrakt::fx::setPhysicalDeviceMemoryProperties(memPropsFn);
#endif
    if (dd->mode == Mode::Injector) inj::onDeviceCreated(dd.get());
    std::call_once(g_effectsOnce, [] {
      int n = refrakt::registerGenericEffectsFromDefaultDirs();
      refrakt::log(Level::Info, "registered %d generic effects", n);
    });
  }
  refrakt::log(Level::Info,
               "device created on %s: dispatch=%s storageWithoutFormat=%d nv_low_latency2=%d "
               "swapchain_mutable_format=%d",
               dd->props.deviceName, dd->dispatchOk ? "ok" : "INCOMPLETE (passthrough)",
               storageWithoutFormat, nvLL2, mutableFmt);
  if (!dd->dispatchOk) dd->lost = true;  // fail open

  std::lock_guard lk(g_mapMtx);
  g_devices[dispatchKey(*out)] = std::move(dd);
  return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL DestroyDevice(VkDevice device, const VkAllocationCallbacks* alloc) {
  if (!device) return;
  std::unique_ptr<DeviceData> dd;
  {
    std::lock_guard lk(g_mapMtx);
    auto it = g_devices.find(dispatchKey(device));
    if (it == g_devices.end()) return;
    dd = std::move(it->second);
    g_devices.erase(it);
  }
  if (dd->vk.DeviceWaitIdle) dd->vk.DeviceWaitIdle(device);
  destroyAllSwapchainState(dd.get());
  if (dd->mode == Mode::Injector) inj::onDeviceDestroyed(dd.get());
  dd->shaders.reset();
  if (dd->mode != Mode::Off) {
#ifdef REFRAKT_HAVE_MOTION
    refrakt::motion::onDeviceDestroyed(device);
#endif
#ifdef REFRAKT_HAVE_ANALYSIS
    refrakt::analysis::forgetDevice(device);
#endif
#ifdef REFRAKT_HAVE_DLSS
    refrakt::dlss::onDeviceDestroyed(device);
#endif
  }
#ifdef REFRAKT_HAVE_LATENCY
  dd->nv.destroy();
  dd->gate.destroy();
  dd->frameLog.destroy();
#endif
  dd->DestroyDevice(device, alloc);
}

static VKAPI_ATTR void VKAPI_CALL GetDeviceQueue(VkDevice device, uint32_t family, uint32_t index, VkQueue* q) {
  DeviceData* dd = getDevice(dispatchKey(device));
  dd->vk.GetDeviceQueue(device, family, index, q);
  if (*q) {
    std::lock_guard lk(dd->mtx);
    dd->queueFamily[*q] = family;
  }
}

static VKAPI_ATTR void VKAPI_CALL GetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2* info, VkQueue* q) {
  DeviceData* dd = getDevice(dispatchKey(device));
  dd->GetDeviceQueue2(device, info, q);
  if (*q) {
    std::lock_guard lk(dd->mtx);
    dd->queueFamily[*q] = info->queueFamilyIndex;
  }
}

static VKAPI_ATTR VkResult VKAPI_CALL CreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* ci,
                                                         const VkAllocationCallbacks* alloc,
                                                         VkSwapchainKHR* out) {
  DeviceData* dd = getDevice(dispatchKey(device));
  if (dd->mode == Mode::Off && !probe::enabled()) return dd->CreateSwapchainKHR(device, ci, alloc, out);
  if (blockguard::atSwapchain()) return dd->CreateSwapchainKHR(device, ci, alloc, out);  // blocklist: no probe either
  VkSwapchainCreateInfoKHR probeCi;
  ci = probe::patchSwapchainInfo(ci, &probeCi);
  VkResult r = dd->mode == Mode::Off ? dd->CreateSwapchainKHR(device, ci, alloc, out)
                                     : createSwapchain(dd, ci, alloc, out);
  if (r == VK_SUCCESS) probe::onSwapchainCreated(dd, ci, *out);
  if (r == VK_SUCCESS && dd->mode == Mode::Injector) inj::onSwapchainCreated(dd, ci, *out);
  return r;
}

static VKAPI_ATTR void VKAPI_CALL DestroySwapchainKHR(VkDevice device, VkSwapchainKHR sc,
                                                      const VkAllocationCallbacks* alloc) {
  DeviceData* dd = getDevice(dispatchKey(device));
  probe::onSwapchainDestroyed(dd, sc);
  if (dd->mode == Mode::Injector) inj::onSwapchainDestroyed(dd, sc);
  destroySwapchain(dd, sc, alloc);
}

static VKAPI_ATTR VkResult VKAPI_CALL QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR* info) {
  DeviceData* dd = getDevice(dispatchKey(queue));
  if (blockguard::atPresent()) return dd->QueuePresentKHR(queue, info);  // blocklist: pure passthrough
  if (dd->mode == Mode::Injector) info = inj::onPresent(dd, queue, info);
  if (probe::enabled())
    return probe::present(dd, queue, info, [&](const VkPresentInfoKHR* pi) {
      return dd->mode == Mode::Off ? dd->QueuePresentKHR(queue, pi) : queuePresent(dd, queue, pi);
    });
  if (dd->mode == Mode::Off) return dd->QueuePresentKHR(queue, info);
  return queuePresent(dd, queue, info);
}

// Bench probe only: timestamps the caller's (gamescope's) present-wait returns.
static VKAPI_ATTR VkResult VKAPI_CALL WaitForPresentKHR(VkDevice device, VkSwapchainKHR sc, uint64_t id,
                                                        uint64_t timeout) {
  DeviceData* dd = getDevice(dispatchKey(device));
  VkResult r = dd->WaitForPresentKHR(device, sc, id, timeout);
  probe::noteWaitForPresent(id, r);
  return r;
}

// ---------------------------------------------------------------------------
// Proc addr

static PFN_vkVoidFunction deviceHook(const char* name) {
#define HOOK(fn) \
  if (std::strcmp(name, "vk" #fn) == 0) return reinterpret_cast<PFN_vkVoidFunction>(&fn);
  HOOK(DestroyDevice)
  HOOK(GetDeviceQueue)
  HOOK(GetDeviceQueue2)
  HOOK(CreateSwapchainKHR)
  HOOK(DestroySwapchainKHR)
  HOOK(QueuePresentKHR)
  if (probe::enabled()) HOOK(WaitForPresentKHR)
#undef HOOK
  return nullptr;
}

}  // namespace refrakt::layer

using namespace refrakt::layer;

REFRAKT_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char* name);

REFRAKT_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance,
                                                                              const char* name) {
  if (!name) return nullptr;
  if (std::strcmp(name, "vkGetInstanceProcAddr") == 0)
    return reinterpret_cast<PFN_vkVoidFunction>(&vkGetInstanceProcAddr);
  if (std::strcmp(name, "vkCreateInstance") == 0)
    return reinterpret_cast<PFN_vkVoidFunction>(&refrakt::layer::CreateInstance);
  if (std::strcmp(name, "vkDestroyInstance") == 0)
    return reinterpret_cast<PFN_vkVoidFunction>(&refrakt::layer::DestroyInstance);
  if (std::strcmp(name, "vkCreateDevice") == 0)
    return reinterpret_cast<PFN_vkVoidFunction>(&refrakt::layer::CreateDevice);
  if (std::strcmp(name, "vkGetDeviceProcAddr") == 0)
    return reinterpret_cast<PFN_vkVoidFunction>(&vkGetDeviceProcAddr);
  if (PFN_vkVoidFunction f = deviceHook(name)) return f;
  if (!instance) return nullptr;
  InstanceData* id = getInstance(dispatchKey(instance));
  if (!id) return nullptr;
  PFN_vkVoidFunction next = id->gipa(instance, name);
  if (next && id->mode == Mode::Injector)
    if (PFN_vkVoidFunction f = inj::deviceHook(name)) return f;
  return next;
}

REFRAKT_EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char* name) {
  if (!name || !device) return nullptr;
  if (std::strcmp(name, "vkGetDeviceProcAddr") == 0)
    return reinterpret_cast<PFN_vkVoidFunction>(&vkGetDeviceProcAddr);
  DeviceData* dd = getDevice(dispatchKey(device));
  if (!dd) return nullptr;
  if (PFN_vkVoidFunction f = deviceHook(name)) {
    // Only hook functions the next layer actually provides (e.g. no swapchain ext).
    if (dd->gdpa(device, name) == nullptr) return nullptr;
    return f;
  }
  PFN_vkVoidFunction next = dd->gdpa(device, name);
  if (next && dd->mode == Mode::Injector)
    if (PFN_vkVoidFunction f = inj::deviceHook(name)) return f;
  return next;
}

REFRAKT_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* v) {
  if (!v || v->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) return VK_ERROR_INITIALIZATION_FAILED;
  if (v->loaderLayerInterfaceVersion >= 2) {
    v->pfnGetInstanceProcAddr = vkGetInstanceProcAddr;
    v->pfnGetDeviceProcAddr = vkGetDeviceProcAddr;
    v->pfnGetPhysicalDeviceProcAddr = nullptr;
    if (v->loaderLayerInterfaceVersion > 2) v->loaderLayerInterfaceVersion = 2;
  }
  return VK_SUCCESS;
}

#ifdef REFRAKT_HAVE_DEPTH
// Strong definition of the depth provider's host query (weak default disables it).
namespace refrakt::depth {
bool depthQueryVkHost(const FrameContext& ctx, VkHost& out) {
  using namespace refrakt::layer;
  if (!ctx.device) return false;
  DeviceData* dd = getDevice(dispatchKey(ctx.device));
  if (!dd) return false;
  out.getDeviceProcAddr = dd->gdpa;
  out.memProps = dd->memProps;
  std::memcpy(out.deviceUUID, dd->deviceUUID, sizeof out.deviceUUID);
  out.vendorID = dd->props.vendorID;
  out.externalMemoryFd = dd->externalMemoryFd;
  return true;
}
}  // namespace refrakt::depth
#endif
