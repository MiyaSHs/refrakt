// SPDX-License-Identifier: MIT-0
// Process-wide evdev input reader (/dev/input/event*), shared by late_warp
// (mouse motion) and the layer's .fx input feed (mouse buttons, wheel, keys).
// One background thread; started on the first acquire, stopped on the last
// release. Devices are never grabbed (the game/compositor still get every
// event). Needs read access to the event nodes: on most distros that means
// being in the `input` group (`sudo usermod -aG input $USER`, re-login).
//
// Keyboards are only opened while someone holds a keys reference (the layer
// does that only while an fx:* effect is in the chain); key state stays in
// memory, is never logged or written anywhere.
//
// Debug: REFRAKT_LATEWARP_FAKE="dx_per_s,dy_per_s" feeds synthetic motion
// instead of real mice (for tests without a mouse).
#pragma once

#include "input_logic.h"
#include "motion_history.h"

#include <cstdint>

namespace refrakt::input {

struct Config {
    MouseFilter mouse;  // [input] mouse = auto | all | name substrings
};
// Thread-safe; a changed filter re-opens the mice on the reader's next loop.
void configure(const Config&);

// Motion history of the mice that pass the filter / the auto picker.
latewarp::MotionHistory* acquire(bool keys);
void release(bool keys);

struct Snapshot {
    int64_t relX = 0, relY = 0;  // cumulative counts (same as history latest())
    int64_t wheel = 0;           // cumulative wheel steps (+ = away from the user)
    uint32_t buttons = 0;        // bit i = ReShade mouse button i
    uint64_t keys[4] = {};       // bit vk = Windows virtual-key code down (0..255)
};
void snapshot(Snapshot&);

int deviceCount();  // mice currently open
int keyboardCount();

}  // namespace refrakt::input
