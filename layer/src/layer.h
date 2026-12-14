// SPDX-License-Identifier: MIT-0
// Internal state of libVkLayer_refrakt.so.
#pragma once

#include "logic.h"

#include <refrakt/chain.h>
#include <refrakt/config.h>
#include <refrakt/profile.h>
#include <refrakt/dispatch.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>
#include <refrakt/stats.h>

#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef REFRAKT_HAVE_LATENCY
#include <refrakt/latency/frame_limiter.h>
#include <refrakt/latency/frame_gate.h>
#include <refrakt/latency/frame_log.h>
#include <refrakt/latency/mode.h>
#include <refrakt/latency/nv_low_latency.h>
#endif

namespace refrakt::layer {
#ifdef REFRAKT_HAVE_LATENCY
// [general] low_latency -> latency module mode (fps_limit handling is in makePlan).
inline refrakt::latency::Mode latencyModeOf(refrakt::LowLatency l) {
  switch (l) {
    case refrakt::LowLatency::NvSleep: return refrakt::latency::Mode::NvSleep;
    case refrakt::LowLatency::Limiter: return refrakt::latency::Mode::Limiter;
    case refrakt::LowLatency::Auto: return refrakt::latency::Mode::Auto;
    case refrakt::LowLatency::Off: break;
  }
  return refrakt::latency::Mode::Off;
}
#endif
}  // namespace refrakt::layer

namespace refrakt::layer {

// Dispatchable handles (instance, physical device, device, queue, command
// buffer) start with the loader's dispatch table pointer; that is our map key.
template <typename T>
inline void* dispatchKey(T h) {
  return *reinterpret_cast<void**>(h);
}

struct InstanceData {
  VkInstance instance = VK_NULL_HANDLE;
  uint32_t apiVersion = VK_API_VERSION_1_0;
  Mode mode = Mode::Off;
  bool belowGamescopeWsi = false;  // layer_order.h: app colour space hidden from us
  std::string engineName;          // VkApplicationInfo::pEngineName ("mesa zink" = OpenGL on Zink)
  std::string appName;             // VkApplicationInfo::pApplicationName (DXVK / vkd3d-proton: the .exe name)
  PFN_vkGetInstanceProcAddr gipa = nullptr;
  PFN_vkDestroyInstance DestroyInstance = nullptr;
  PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties = nullptr;
  PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
  PFN_vkGetPhysicalDeviceFeatures GetPhysicalDeviceFeatures = nullptr;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
  PFN_vkGetPhysicalDeviceFormatProperties GetPhysicalDeviceFormatProperties = nullptr;
  PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR GetPhysicalDeviceSurfaceCapabilitiesKHR = nullptr;
};

struct SwapchainState;  // swapchain.cpp

struct DeviceData {
  VkDevice device = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  InstanceData* inst = nullptr;
  Mode mode = Mode::Off;
  PFN_vkGetDeviceProcAddr gdpa = nullptr;
  PFN_vkSetDeviceLoaderData setLoaderData = nullptr;

  // Layer-only entry points of the next layer (not in refrakt::DeviceDispatch).
  PFN_vkDestroyDevice DestroyDevice = nullptr;
  PFN_vkGetDeviceQueue2 GetDeviceQueue2 = nullptr;
  PFN_vkCreateSwapchainKHR CreateSwapchainKHR = nullptr;
  PFN_vkDestroySwapchainKHR DestroySwapchainKHR = nullptr;
  PFN_vkQueuePresentKHR QueuePresentKHR = nullptr;
  PFN_vkWaitForPresentKHR WaitForPresentKHR = nullptr;  // probe.cpp (bench) only

  refrakt::DeviceDispatch vk{};  // handed to core/effects via FrameContext::vk
  bool dispatchOk = false;
  VkPhysicalDeviceProperties props{};
  std::vector<VkQueueFamilyProperties> families;
  bool storageWithoutFormat = false;
  bool nvLowLatency2 = false;
  bool externalMemoryFd = false;               // VK_KHR_external_memory_fd enabled
  bool swapchainMutableFormat = false;         // VK_KHR_swapchain_mutable_format enabled (sRGB path)
  VkPhysicalDeviceMemoryProperties memProps{};  // for modules with their own allocators
  uint8_t deviceUUID[VK_UUID_SIZE] = {};

  std::mutex mtx;  // guards queues/swapchains maps
  std::unordered_map<VkQueue, uint32_t> queueFamily;
  std::unordered_map<VkSwapchainKHR, std::shared_ptr<SwapchainState>> swapchains;
  std::unique_ptr<refrakt::ShaderCache> shaders;  // created lazily on first processed present
  std::atomic<bool> lost{false};                  // DEVICE_LOST or fatal: passthrough forever
  std::atomic<bool> released{false};              // releaseLostDevice() ran (once)

#ifdef REFRAKT_HAVE_LATENCY
  refrakt::latency::NvLowLatency nv;
  refrakt::latency::FrameLimiter limiter;
  refrakt::latency::FrameGate gate;  // injector: GPU queue gate (limiter / auto)
  refrakt::latency::FrameLog frameLog;  // bench: REFRAKT_LL_LOG (injector)
  bool appNvLowLatency2 = false;     // the app enabled VK_NV_low_latency2 itself
  bool nvFailed = false;             // fail-open: NV sleep errored / timed out -> not used again
  bool gateFailed = false;           // fail-open: the gate errored / timed out -> not used again
  std::atomic<uint32_t> latencyEpoch{0};
  uint64_t nvMarkerId = 0;  // Reflex marker ids when the app has no VkPresentIdKHR  // bumped on a fail-open switch: swapchains re-plan
  std::mutex latencyMtx;
#endif
};

// Global maps (layer.cpp).
InstanceData* getInstance(void* key);
DeviceData* getDevice(void* key);

// Process-wide config (hot reloaded; poll() on every present, <= 1 Hz disk).
struct GlobalConfig {
  std::mutex mtx;
  std::unique_ptr<refrakt::LayeredConfigWatcher> watcher;  // refrakt.ini + per-game profile
  uint64_t generation = 0;  // bumped on every change
};
GlobalConfig& globalConfig();
// Polls and returns a copy of the current config + generation.
refrakt::Config pollConfig(uint64_t* generation);
// Polls (cheap, no allocation) and returns only the generation.
uint64_t pollConfigGeneration();
// Active per-game profile file of this process ("" = none); for stats.json.
std::string activeProfilePath();

// swapchain.cpp
VkResult createSwapchain(DeviceData* dd, const VkSwapchainCreateInfoKHR* ci,
                         const VkAllocationCallbacks* alloc, VkSwapchainKHR* out);
void destroySwapchain(DeviceData* dd, VkSwapchainKHR sc, const VkAllocationCallbacks* alloc);
VkResult queuePresent(DeviceData* dd, VkQueue queue, const VkPresentInfoKHR* info);
void destroyAllSwapchainState(DeviceData* dd);
// After dd->lost was set (VK_ERROR_DEVICE_LOST or a fatal submit/fence error):
// releases, once, everything refrakt owns on the device (swapchain states with
// their chain, providers, depth client -> refraktd drops its import of our
// memory, NVOF sessions, semaphores, pools; the shader cache) so nothing of ours
// keeps GPU memory or channels of a dead device alive. Must be called without
// any swapchain lock held; `queue` (may be null) is waited idle first, bounded by
// the driver (returns at once on a lost device).
void releaseLostDevice(DeviceData* dd, VkQueue queue);
// Image usage the swapchain was really created with (after a retry without our
// extra usage it is the app's own); 0 when the layer does not track it.
VkImageUsageFlags swapchainUsage(DeviceData* dd, VkSwapchainKHR sc);

}  // namespace refrakt::layer
