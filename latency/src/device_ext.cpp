// SPDX-License-Identifier: MIT-0
#include "refrakt/latency/device_ext.h"

#include <cstring>

namespace refrakt::latency {

bool hasExtension(const std::vector<VkExtensionProperties>& exts, const char* name) {
  for (const auto& e : exts)
    if (std::strcmp(e.extensionName, name) == 0) return true;
  return false;
}

std::vector<VkExtensionProperties> enumerateDeviceExtensions(
    VkPhysicalDevice phys, PFN_vkEnumerateDeviceExtensionProperties enumerate) {
  std::vector<VkExtensionProperties> out;
  if (!enumerate) return out;
  uint32_t n = 0;
  if (enumerate(phys, nullptr, &n, nullptr) != VK_SUCCESS || n == 0) return out;
  out.resize(n);
  if (enumerate(phys, nullptr, &n, out.data()) < 0) return {};
  out.resize(n);
  return out;
}

static bool requested(const VkDeviceCreateInfo& in, const char* name) {
  for (uint32_t i = 0; i < in.enabledExtensionCount; ++i)
    if (in.ppEnabledExtensionNames[i] && std::strcmp(in.ppEnabledExtensionNames[i], name) == 0)
      return true;
  return false;
}

const VkDeviceCreateInfo* DeviceCreatePatch::apply(
    const VkDeviceCreateInfo& in, const std::vector<VkExtensionProperties>& available,
    bool wantNvLowLatency2) {
  modified_ = false;
  nvEnabled_ = false;
  ci_ = in;
  // The app enables it itself (its own Reflex, e.g. DXVK-NVAPI): it owns the
  // sleep; never add a second one.
  // VK_NV_low_latency (v1) is what NvAPI Vulkan Reflex uses (Proton's
  // dxvk-nvapi vkreflex layer, DXVK_NVAPI_VKREFLEX=1, turns it into v2).
  appNv_ = requested(in, VK_NV_LOW_LATENCY_2_EXTENSION_NAME) || requested(in, "VK_NV_low_latency");
  if (appNv_) return &in;
  if (!wantNvLowLatency2 || !hasExtension(available, VK_NV_LOW_LATENCY_2_EXTENSION_NAME))
    return &in;

  names_.assign(in.ppEnabledExtensionNames, in.ppEnabledExtensionNames + in.enabledExtensionCount);
  owned_.clear();
  owned_.reserve(2);
  auto add = [&](const char* n) {
    if (requested(in, n)) return;
    owned_.emplace_back(n);
    modified_ = true;
  };
  add(VK_NV_LOW_LATENCY_2_EXTENSION_NAME);
  if (hasExtension(available, VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME))
    add(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
  for (const auto& s : owned_) names_.push_back(s.c_str());
  ci_.enabledExtensionCount = static_cast<uint32_t>(names_.size());
  ci_.ppEnabledExtensionNames = names_.data();

  // Timeline semaphore feature.
  bool done = false;
  for (auto* p = static_cast<const VkBaseInStructure*>(in.pNext); p; p = p->pNext) {
    if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
      auto* f = const_cast<VkPhysicalDeviceVulkan12Features*>(
          reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(p));
      if (!f->timelineSemaphore) { f->timelineSemaphore = VK_TRUE; modified_ = true; }
      done = true;
    } else if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) {
      auto* f = const_cast<VkPhysicalDeviceTimelineSemaphoreFeatures*>(
          reinterpret_cast<const VkPhysicalDeviceTimelineSemaphoreFeatures*>(p));
      if (!f->timelineSemaphore) { f->timelineSemaphore = VK_TRUE; modified_ = true; }
      done = true;
    }
  }
  if (!done) {
    timeline_ = VkPhysicalDeviceTimelineSemaphoreFeatures{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
    timeline_.timelineSemaphore = VK_TRUE;
    timeline_.pNext = const_cast<void*>(in.pNext);
    ci_.pNext = &timeline_;
    modified_ = true;
  }
  nvEnabled_ = true;
  return &ci_;
}

const VkSwapchainCreateInfoKHR* SwapchainCreatePatch::apply(const VkSwapchainCreateInfoKHR& in) {
  for (auto* p = static_cast<const VkBaseInStructure*>(in.pNext); p; p = p->pNext) {
    if (p->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV) {
      auto* l = const_cast<VkSwapchainLatencyCreateInfoNV*>(
          reinterpret_cast<const VkSwapchainLatencyCreateInfoNV*>(p));
      l->latencyModeEnable = VK_TRUE;
      return &in;
    }
  }
  ci_ = in;
  lat_ = VkSwapchainLatencyCreateInfoNV{VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV};
  lat_.latencyModeEnable = VK_TRUE;
  lat_.pNext = in.pNext;
  ci_.pNext = &lat_;
  return &ci_;
}

}  // namespace refrakt::latency
