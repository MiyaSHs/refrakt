// SPDX-License-Identifier: MIT-0
#include "refrakt/latency/frame_gate.h"

#include "refrakt/latency/frame_limiter.h"

#include <algorithm>

namespace refrakt::latency {

bool FrameGate::init(VkDevice device, const FrameGateFns& fns) {
  destroy();
  if (device == VK_NULL_HANDLE || !fns.complete()) return false;
  fn_ = fns;
  VkFenceCreateInfo ci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  for (auto& f : fences_) {
    if (fn_.createFence(device, &ci, nullptr, &f) != VK_SUCCESS) {
      f = VK_NULL_HANDLE;
      device_ = device;
      destroy();
      return false;
    }
  }
  pending_.fill(false);
  frame_ = 0;
  device_ = device;
  return true;
}

void FrameGate::destroy() {
  if (device_ == VK_NULL_HANDLE) return;
  for (uint32_t i = 0; i < kRing; ++i) {
    if (fences_[i] == VK_NULL_HANDLE) continue;
    if (pending_[i]) fn_.waitForFences(device_, 1, &fences_[i], VK_TRUE, 1'000'000'000ull);
    fn_.destroyFence(device_, fences_[i], nullptr);
    fences_[i] = VK_NULL_HANDLE;
    pending_[i] = false;
  }
  device_ = VK_NULL_HANDLE;
}

bool FrameGate::afterPresent(VkQueue queue, uint32_t depth, uint64_t timeoutNs) {
  if (device_ == VK_NULL_HANDLE || queue == VK_NULL_HANDLE) return false;
  depth = std::clamp<uint32_t>(depth, 1, kMaxDepth);
  const uint32_t slot = uint32_t(frame_ % kRing);
  if (pending_[slot]) {  // never waited (the depth went down): retire it first
    if (fn_.waitForFences(device_, 1, &fences_[slot], VK_TRUE, timeoutNs) != VK_SUCCESS) return false;
    fn_.resetFences(device_, 1, &fences_[slot]);
    pending_[slot] = false;
  }
  // Empty batch: the fence signals once all earlier work on this queue is done.
  if (fn_.queueSubmit(queue, 0, nullptr, fences_[slot]) != VK_SUCCESS) return false;
  pending_[slot] = true;
  ++frame_;
  lastWaitMs_ = 0;
  if (frame_ <= depth) return true;
  const uint32_t old = uint32_t((frame_ - 1 - depth) % kRing);
  if (!pending_[old]) return true;
  const Nanos t0 = monotonicNowNs();
  const VkResult r = fn_.waitForFences(device_, 1, &fences_[old], VK_TRUE, timeoutNs);
  lastWaitMs_ = double(monotonicNowNs() - t0) / 1e6;
  if (r != VK_SUCCESS) return false;  // VK_TIMEOUT included: the caller fails open
  fn_.resetFences(device_, 1, &fences_[old]);
  pending_[old] = false;
  return true;
}

}  // namespace refrakt::latency
