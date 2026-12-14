// SPDX-License-Identifier: MIT-0
// Injection blocklist enforcement inside the layer. The decision is made once per
// process (first call of any at*()), cached, and only read afterwards.
// Blocked -> the layer is passthrough for the whole process. No override.
#pragma once

#include <atomic>

namespace refrakt::layer::blockguard {

// true until evaluated (fail closed); see blockguard.cpp
extern std::atomic<bool> g_blocked;

bool atInstance();   // evaluates (once) and logs the reason
bool atDevice();     // cached (evaluates if somehow not done yet)
bool atSwapchain();  // cached (evaluates if somehow not done yet)
// Per-frame: a single relaxed atomic load, nothing else.
inline bool atPresent() { return g_blocked.load(std::memory_order_relaxed); }

}  // namespace refrakt::layer::blockguard
