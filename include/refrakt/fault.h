// SPDX-License-Identifier: MIT-0
// Fault injection for teardown tests (never a real GPU fault).
//
// REFRAKT_FAULT_DEVICE_LOST=N: the Nth call of faultDeviceLostNow() in this
// process returns true, once. The layer asks once per processed present (its
// own vkQueueSubmit then reports VK_ERROR_DEVICE_LOST without submitting), the
// gamescope hook once per processed composite (treated like a device-lost
// result of its own Vulkan calls). Nothing is sent to the GPU differently: the
// error is a mocked return value, so the device-loss teardown can be tested on a
// shared GPU without provoking an Xid.
#pragma once

#include <atomic>
#include <cstdlib>

namespace refrakt {

inline long faultDeviceLostAt() {
  static const long n = [] {
    const char* e = std::getenv("REFRAKT_FAULT_DEVICE_LOST");
    return e && *e ? std::strtol(e, nullptr, 10) : 0L;
  }();
  return n;
}

inline bool faultDeviceLostNow() {
  const long n = faultDeviceLostAt();
  if (n <= 0) return false;
  static std::atomic<long> calls{0};
  return calls.fetch_add(1, std::memory_order_relaxed) + 1 == n;
}

// REFRAKT_FAULT_KEEP=1 (tests only): after a device loss keep every resource, as
// refrakt did before the release-on-loss teardown (before/after comparisons).
inline bool faultKeepResources() {
  static const bool k = [] {
    const char* e = std::getenv("REFRAKT_FAULT_KEEP");
    return e && *e == '1';
  }();
  return k;
}

}  // namespace refrakt
