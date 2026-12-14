// SPDX-License-Identifier: MIT-0
// Public entry points of the analysis providers (scene_cut, hud_mask, luma_pyramid).
#pragma once
#include <vulkan/vulkan.h>

namespace refrakt::analysis {

// Registers "scene_cut", "hud_mask" and "luma_pyramid" with core. Idempotent. Also run
// from a static initialiser, but static libs drop unreferenced objects, so the layer
// should call this (or link the lib with link_whole).
void registerProviders();

// The layer calls this from vkCreateDevice with the NEXT layer's vkGetDeviceProcAddr and
// the physical device memory properties. Providers use these for all their Vulkan calls.
// Without it a fallback resolves vkGetDeviceProcAddr from an already loaded
// libvulkan.so.1 (calls then go through the top of the layer chain).
void setDeviceLoader(VkDevice device, PFN_vkGetDeviceProcAddr nextGetDeviceProcAddr,
                     const VkPhysicalDeviceMemoryProperties& memoryProperties);
void forgetDevice(VkDevice device);  // call from vkDestroyDevice

}  // namespace refrakt::analysis
