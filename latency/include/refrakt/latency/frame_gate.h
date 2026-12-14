// SPDX-License-Identifier: MIT-0
// GPU queue gate (injector mode, `low_latency = limiter|auto` without NV sleep).
//
// A GPU-bound game queues frames ahead of the GPU (driver / DXVK frame latency,
// usually 2-3): each of them is input-to-photon latency. After the game's
// present of frame N the layer submits an empty batch with a fence on the
// present queue (it signals when everything submitted to that queue so far,
// i.e. frame N, is done) and waits for the fence of frame N - depth. With
// depth 1 the game can build frame N+1 while the GPU renders N, but never
// queue more: the GPU stays busy, the queue stays at one frame.
// The wait happens after the present call, so it delays the game's next input
// sample, not the frame that was just presented.
// Fail-open: any error or a wait longer than the timeout returns false; the
// caller then stops using the gate.
#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>

namespace refrakt::latency {

struct FrameGateFns {
  PFN_vkQueueSubmit queueSubmit = nullptr;
  PFN_vkCreateFence createFence = nullptr;
  PFN_vkDestroyFence destroyFence = nullptr;
  PFN_vkWaitForFences waitForFences = nullptr;
  PFN_vkResetFences resetFences = nullptr;
  bool complete() const {
    return queueSubmit && createFence && destroyFence && waitForFences && resetFences;
  }
};

class FrameGate {
 public:
  static constexpr uint32_t kRing = 4;
  static constexpr uint32_t kMaxDepth = kRing - 1;

  FrameGate() = default;
  ~FrameGate() { destroy(); }
  FrameGate(const FrameGate&) = delete;
  FrameGate& operator=(const FrameGate&) = delete;

  bool init(VkDevice device, const FrameGateFns& fns);
  bool ready() const { return device_ != VK_NULL_HANDLE; }
  void destroy();  // waits (bounded) for pending fences; call before vkDestroyDevice

  // Call right after the down-call of vkQueuePresentKHR returned, on the
  // present queue (still externally synchronised by the app's present call).
  // depth: 1..kMaxDepth frames the game may run ahead of the GPU.
  bool afterPresent(VkQueue queue, uint32_t depth = 1, uint64_t timeoutNs = 100'000'000ull);

  double lastWaitMs() const { return lastWaitMs_; }

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  FrameGateFns fn_{};
  std::array<VkFence, kRing> fences_{};
  std::array<bool, kRing> pending_{};
  uint64_t frame_ = 0;
  double lastWaitMs_ = 0;
};

}  // namespace refrakt::latency
