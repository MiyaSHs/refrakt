// SPDX-License-Identifier: MIT-0
// Layer-side hooks of the dlss_dlaa effect (only compiled with -Ddlss=enabled;
// the layer calls these under #ifdef REFRAKT_HAVE_DLSS).
#pragma once

#include <vulkan/vulkan.h>

#include <string>
#include <vector>

namespace refrakt::dlss {

// vkCreateDevice: if the effect is wanted (config chain contains "dlss_dlaa" or
// REFRAKT_DLSS=1, and not REFRAKT_DLSS=0) and the NGX core loads, appends the
// device extensions NGX needs that are available and not already requested.
// The appended strings have static storage. Sets `modified` when anything was added.
void appendDeviceExtensions(const std::vector<std::string>& chain,
                            const std::vector<VkExtensionProperties>& avail,
                            std::vector<const char*>& names, bool& modified);

// After a successful vkCreateDevice (with the next layer's gipa/gdpa). The
// enabled extension list decides whether NGX can be initialised later.
void onDeviceCreated(VkDevice, VkPhysicalDevice, VkInstance, PFN_vkGetInstanceProcAddr,
                     PFN_vkGetDeviceProcAddr, const VkDeviceCreateInfo& usedCreateInfo);
void onDeviceDestroyed(VkDevice);

}  // namespace refrakt::dlss
