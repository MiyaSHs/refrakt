// SPDX-License-Identifier: MIT-0
// The few things the depth provider needs from the layer that FrameContext
// does not carry. The layer implements depthQueryVkHost() (strong symbol);
// the weak default in depth_provider.cpp returns false, which disables the
// provider with a log message instead of failing to link.
#pragma once
#include <vulkan/vulkan.h>

#include <cstdint>

namespace refrakt {
struct FrameContext;
}

namespace refrakt::depth {

struct VkHost {
  PFN_vkGetDeviceProcAddr getDeviceProcAddr = nullptr;  // next-in-chain device proc lookup
  VkPhysicalDeviceMemoryProperties memProps{};
  uint8_t deviceUUID[16] = {};   // VkPhysicalDeviceIDProperties::deviceUUID
  uint32_t vendorID = 0;
  bool externalMemoryFd = false;  // VK_KHR_external_memory_fd enabled on this VkDevice
};

bool depthQueryVkHost(const FrameContext& ctx, VkHost& out);

}  // namespace refrakt::depth
