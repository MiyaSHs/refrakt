// SPDX-License-Identifier: MIT-0
// Runtime binding to the driver's NGX core (libnvidia-ngx.so.1) via dlopen.
// Types come from the public NVIDIA DLSS SDK headers, fetched at configure time
// into the build dir (-Ddlss=enabled); nothing NVIDIA is linked or committed.
#pragma once

#include <vulkan/vulkan.h>

#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_defs_dlssd.h>

#include <string>
#include <type_traits>
#include <vector>

namespace refrakt::dlss {

// Snippet-side signature of Init_Ext2, as documented in nvsdk_ngx_vk.h
// (NGX_SNIPPET_BUILD branch). The driver core exports a symbol of this name.
using PFN_InitExt2 = NVSDK_NGX_Result (*)(unsigned long long, const wchar_t*, VkInstance,
                                          VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr,
                                          PFN_vkGetDeviceProcAddr, NVSDK_NGX_Version,
                                          const NVSDK_NGX_Parameter*);
// Public SDK signature of NVSDK_NGX_VULKAN_Init.
using PFN_Init = NVSDK_NGX_Result (*)(unsigned long long, const wchar_t*, VkInstance,
                                      VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr,
                                      PFN_vkGetDeviceProcAddr, const NVSDK_NGX_FeatureCommonInfo*,
                                      NVSDK_NGX_Version);

struct NgxCore {
  void* lib = nullptr;
  std::string path;
  NVSDK_NGX_Result (*RequiredExtensions)(unsigned int*, const char***, unsigned int*, const char***) = nullptr;
  PFN_Init Init = nullptr;
  PFN_InitExt2 InitExt2 = nullptr;
  NVSDK_NGX_Result (*Shutdown1)(VkDevice) = nullptr;
  NVSDK_NGX_Result (*Shutdown0)() = nullptr;  // deprecated NVSDK_NGX_VULKAN_Shutdown
  NVSDK_NGX_Result (*GetCapabilityParameters)(NVSDK_NGX_Parameter**) = nullptr;
  NVSDK_NGX_Result (*AllocateParameters)(NVSDK_NGX_Parameter**) = nullptr;
  NVSDK_NGX_Result (*DestroyParameters)(NVSDK_NGX_Parameter*) = nullptr;
  NVSDK_NGX_Result (*CreateFeature1)(VkDevice, VkCommandBuffer, NVSDK_NGX_Feature,
                                     NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**) = nullptr;
  NVSDK_NGX_Result (*EvaluateFeature)(VkCommandBuffer, const NVSDK_NGX_Handle*,
                                      const NVSDK_NGX_Parameter*, void* callback) = nullptr;
  NVSDK_NGX_Result (*ReleaseFeature)(NVSDK_NGX_Handle*) = nullptr;

  // dlopen the core (BYO dir first). Returns false if not found / incomplete.
  bool load();
  void unload();

  // Device extensions NGX wants (empty if the query fails).
  std::vector<std::string> requiredDeviceExtensions();
  std::vector<std::string> requiredInstanceExtensions();

  // Initialise NGX for a device. `how`: "init" (public signature), "ext2"
  // (documented snippet signature), or "auto" (init, then ext2). Feature
  // search paths: BYO dir + driver lib dir.
  // Point NGX at the user model dir (modelDirFrom) via a generated
  // $XDG_RUNTIME_DIR/refrakt/ngx/nvidia-ngx-conf.json + __NGX_CONF_FILE, unless
  // __NGX_CONF_FILE is already set. Called by init().
  void applyModelDir(const std::string& runtimeDir);
  // NVSDK_NGX_VULKAN_Shutdown() (the no-argument one; see shutdownAction()).
  bool shutdown();
  std::string modelDir;
  NVSDK_NGX_Result init(VkInstance, VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr,
                        PFN_vkGetDeviceProcAddr, const std::string& how);
  std::string byoDir;
  std::wstring dataPath;
  std::vector<std::wstring> searchPathsW;
  std::vector<const wchar_t*> searchPathPtrs;
  NVSDK_NGX_FeatureCommonInfo featureInfo{};
};

// Process-wide singleton (NGX keeps global state per process).
NgxCore& core();

std::wstring widen(const std::string&);

// Every NGX core call goes through ngxCall(): it runs on one process-wide worker
// thread with a 64 MiB stack while the caller blocks. Under Wine/Proton (injector
// mode) the layer runs on Wine's small Unix-side stack and NVSDK_NGX_VULKAN_Init_Ext2
// crashes the game there (GMod, 2026-12-11); on the worker it works. The caller is
// blocked meanwhile, so the command buffer NGX records into stays externally
// synchronised. REFRAKT_NGX_THREAD=0 calls inline.
void runOnNgxThread(void (*fn)(void*), void* arg);
template <class F>
auto ngxCall(F&& f) -> decltype(f()) {
  using R = decltype(f());
  if constexpr (std::is_void_v<R>) {
    auto t = [&] { f(); };
    runOnNgxThread([](void* p) { (*static_cast<decltype(t)*>(p))(); }, &t);
  } else {
    R r{};
    auto t = [&] { r = f(); };
    runOnNgxThread([](void* p) { (*static_cast<decltype(t)*>(p))(); }, &t);
    return r;
  }
}

}  // namespace refrakt::dlss
