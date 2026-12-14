// SPDX-License-Identifier: MIT-0
// VK_NV_low_latency2 (Reflex-style) sleep. Requirements set up by the layer:
//  1. vkCreateDevice: VK_NV_low_latency2 enabled + timelineSemaphore feature
//     (see device_ext.h: DeviceCreatePatch).
//  2. vkCreateSwapchainKHR: VkSwapchainLatencyCreateInfoNV{latencyModeEnable=TRUE}
//     in pNext (see device_ext.h: SwapchainCreatePatch).
//  3. per swapchain: setMode(); per frame in vkQueuePresentKHR: sleep(swapchain),
//     optionally markers.
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <unordered_map>

namespace refrakt::latency {

// Function table. Fill with fromGetDeviceProcAddr() or copy from the layer's
// DeviceDispatch (layer/dispatch.h) -- this module does not depend on the layer.
struct NvLowLatencyFns {
  PFN_vkSetLatencySleepModeNV setLatencySleepModeNV = nullptr;
  PFN_vkLatencySleepNV latencySleepNV = nullptr;
  PFN_vkSetLatencyMarkerNV setLatencyMarkerNV = nullptr;          // optional
  PFN_vkGetLatencyTimingsNV getLatencyTimingsNV = nullptr;        // optional
  PFN_vkCreateSemaphore createSemaphore = nullptr;
  PFN_vkDestroySemaphore destroySemaphore = nullptr;
  PFN_vkWaitSemaphores waitSemaphores = nullptr;  // core 1.2 or KHR alias

  // Must be called with the *next* layer's vkGetDeviceProcAddr.
  static NvLowLatencyFns fromGetDeviceProcAddr(VkDevice dev, PFN_vkGetDeviceProcAddr gdpa);
  bool complete() const {
    return setLatencySleepModeNV && latencySleepNV && createSemaphore && destroySemaphore &&
           waitSemaphores;
  }
};

struct NvSleepMode {
  bool lowLatency = true;
  bool boost = false;            // lowLatencyBoost: keep GPU clocks high
  uint32_t minimumIntervalUs = 0;  // 0 = no frame cap; 1e6/fps for a cap
};

class NvLowLatency {
 public:
  NvLowLatency() = default;
  ~NvLowLatency() { destroy(); }
  NvLowLatency(const NvLowLatency&) = delete;
  NvLowLatency& operator=(const NvLowLatency&) = delete;

  // `extensionEnabled` = VK_NV_low_latency2 was actually enabled on this device
  // (DeviceCreatePatch::nvLowLatency2Enabled). Returns false if unusable.
  bool init(VkDevice device, const NvLowLatencyFns& fns, bool extensionEnabled);
  bool init(VkDevice device, PFN_vkGetDeviceProcAddr gdpa, bool extensionEnabled) {
    return init(device, NvLowLatencyFns::fromGetDeviceProcAddr(device, gdpa), extensionEnabled);
  }
  bool available() const { return ok_; }
  void destroy();  // call before vkDestroyDevice

  // Call after swapchain creation and on config change. Only swapchains with a
  // mode set are slept on.
  VkResult setMode(VkSwapchainKHR sc, const NvSleepMode& mode);
  void disable(VkSwapchainKHR sc);           // lowLatencyMode = false
  void forgetSwapchain(VkSwapchainKHR sc);   // on vkDestroySwapchainKHR

  // Blocks the calling (present) thread until the driver says the next frame
  // should start. Call in vkQueuePresentKHR before calling down. Times out after
  // `timeoutNs` (default 100 ms) so a driver hiccup never stalls the compositor.
  VkResult sleep(VkSwapchainKHR sc, uint64_t timeoutNs = 100'000'000ull);

  // Optional markers (presentID must match VkPresentIdKHR if the app uses it).
  void marker(VkSwapchainKHR sc, uint64_t presentId, VkLatencyMarkerNV m);

  double lastSleepMs() const { return lastSleepMs_; }
  uint64_t timeouts() const { return timeouts_; }

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  NvLowLatencyFns fn_{};
  VkSemaphore timeline_ = VK_NULL_HANDLE;
  uint64_t value_ = 0;
  bool ok_ = false;
  std::unordered_map<VkSwapchainKHR, NvSleepMode> modes_;
  double lastSleepMs_ = 0;
  uint64_t timeouts_ = 0;
};

}  // namespace refrakt::latency
