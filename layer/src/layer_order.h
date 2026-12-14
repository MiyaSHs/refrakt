// SPDX-License-Identifier: MIT-0
// gamescope's WSI layer (VK_LAYER_FROG_gamescope_wsi, implicit, enabled by
// ENABLE_GAMESCOPE_WSI=1 for gamescope's children) rewrites an app's HDR10 /
// scRGB swapchain to SRGB_NONLINEAR before calling down. refrakt only sees the
// real colour space when it is *above* that layer (closer to the app). The
// loader orders implicit layers by manifest search path (XDG_CONFIG_HOME ...
// XDG_DATA_HOME before /usr/share; VK_ADD_IMPLICIT_LAYER_PATH is also above), and
// layers enabled through VK_INSTANCE_LAYERS come after all implicit ones, so a
// normal or dev install is above it and VK_INSTANCE_LAYERS=VK_LAYER_REFRAKT_post
// is below. Checked once at vkCreateInstance.
#pragma once

#include <vulkan/vk_layer.h>

namespace refrakt::layer {

enum class WsiOrder { Absent, Below /* WSI is below refrakt: good */, Above /* refrakt below WSI */ };

// `ourLink` = our VkLayerInstanceLink (before advancing it for the next layer).
WsiOrder gamescopeWsiOrder(const VkLayerInstanceLink* ourLink);

}  // namespace refrakt::layer
