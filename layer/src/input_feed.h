// SPDX-License-Identifier: MIT-0
// Feeds refrakt::fx::setInputState (mouse point/delta/buttons/wheel, keys)
// from the shared evdev reader (effects/latewarp/src/input_evdev.h), which is
// the only input source that works inside gamescope. Also applies the
// [input] section:
//   [input]
//   mouse = auto       ; auto (most active mouse) | all | name substrings, comma separated
//   fx = on            ; on | off: feed .fx mouse/key uniforms while an fx:* effect is in the chain
//   keyboard = on      ; on | off: open keyboards for .fx `source = "key"` uniforms
// The mouse point is an estimate (relative counts integrated from the image
// centre, clamped to the image), post mode has no real cursor position.
#pragma once

#include <refrakt/config.h>

#include <vulkan/vulkan.h>

#include <cstdint>

namespace refrakt::layer {

// On every config (re)load.
void applyInputConfig(const refrakt::Config&);
// Once per recorded frame, before the chain records. Cheap no-op when inactive.
void feedFxInput(uint64_t frameIndex, VkExtent2D extent);

}  // namespace refrakt::layer
