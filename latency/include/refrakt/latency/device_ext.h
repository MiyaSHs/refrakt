// SPDX-License-Identifier: MIT-0
// Helpers for the layer's vkCreateDevice / vkCreateSwapchainKHR hooks to enable
// VK_NV_low_latency2 without disturbing the application's (gamescope's) request.
#pragma once

#include <vulkan/vulkan.h>

#include <string>
#include <vector>

namespace refrakt::latency {

// Does `exts` (from vkEnumerateDeviceExtensionProperties) contain `name`?
bool hasExtension(const std::vector<VkExtensionProperties>& exts, const char* name);
std::vector<VkExtensionProperties> enumerateDeviceExtensions(
    VkPhysicalDevice phys, PFN_vkEnumerateDeviceExtensionProperties enumerate);

// Usage in the layer's vkCreateDevice:
//   DeviceCreatePatch patch;
//   const VkDeviceCreateInfo* ci = patch.apply(*pCreateInfo, availableExts, want);
//   VkResult r = nextCreateDevice(phys, ci, pAllocator, pDevice);
//   if (r != VK_SUCCESS && patch.modified()) r = nextCreateDevice(phys, pCreateInfo, ...);
//   -> remember patch.nvLowLatency2Enabled() (false after the fallback).
// `patch` must outlive the vkCreateDevice call (it owns the arrays pointed to).
//
// It adds VK_NV_low_latency2 (+ VK_KHR_timeline_semaphore if the device lists it
// and it isn't requested), and turns the timelineSemaphore feature on:
//  - sets it in an existing VkPhysicalDeviceVulkan12Features or
//    VkPhysicalDeviceTimelineSemaphoreFeatures in the chain (const_cast write into
//    the caller's struct: widening a feature request only), or
//  - prepends our own VkPhysicalDeviceTimelineSemaphoreFeatures.
class DeviceCreatePatch {
 public:
  const VkDeviceCreateInfo* apply(const VkDeviceCreateInfo& in,
                                  const std::vector<VkExtensionProperties>& available,
                                  bool wantNvLowLatency2);
  bool modified() const { return modified_; }
  bool nvLowLatency2Enabled() const { return nvEnabled_; }
  // The app's own create info already enables VK_NV_low_latency2 (it does its
  // own Reflex-style sleep): refrakt then adds nothing and never sleeps.
  bool appEnablesNvLowLatency2() const { return appNv_; }
  // Call before retrying with the original create info.
  void markFallback() { nvEnabled_ = false; }

 private:
  VkDeviceCreateInfo ci_{};
  std::vector<std::string> owned_;
  std::vector<const char*> names_;
  VkPhysicalDeviceTimelineSemaphoreFeatures timeline_{};
  bool modified_ = false, nvEnabled_ = false, appNv_ = false;
};

// Usage in vkCreateSwapchainKHR when the device has the extension:
//   SwapchainCreatePatch sp; nextCreateSwapchain(dev, sp.apply(*pCreateInfo), ...)
// Prepends VkSwapchainLatencyCreateInfoNV{latencyModeEnable=TRUE} unless one is
// already in the chain (then it is forced to TRUE).
class SwapchainCreatePatch {
 public:
  const VkSwapchainCreateInfoKHR* apply(const VkSwapchainCreateInfoKHR& in);

 private:
  VkSwapchainCreateInfoKHR ci_{};
  VkSwapchainLatencyCreateInfoNV lat_{};
};

}  // namespace refrakt::latency
