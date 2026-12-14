// SPDX-License-Identifier: MIT-0
// late_warp's view of the shared evdev reader (input_evdev.h).
#pragma once

#include "input_evdev.h"
#include "motion_history.h"

#include <cstdint>

namespace refrakt::latewarp {

// CLOCK_MONOTONIC in ns (same clock as std::chrono::steady_clock on Linux and
// as the event timestamps, via EVIOCSCLOCKID).
int64_t monotonicNs();

class MouseInput {
public:
    static MotionHistory* acquire() { return input::acquire(false); }
    static void release() { input::release(false); }
    static int deviceCount() { return input::deviceCount(); }
};

}  // namespace refrakt::latewarp
