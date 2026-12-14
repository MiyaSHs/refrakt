// SPDX-License-Identifier: MIT-0
// Bench only (REFRAKT_LL_LOG=<file>, injector): per-frame timing of the game,
// for the latency comparison in docs/latency-results.md.
//   start    = when vkQueuePresentKHR of the previous frame returned to the game
//              (after any refrakt pacing): the game's next input sample / simulation start
//   present  = when the game called vkQueuePresentKHR for this frame
//   gpu_done = when the GPU finished everything submitted to the present queue
//              up to this present (empty submit + fence, waited on a worker thread)
// CSV: start_ns,present_ns,gpu_done_ns (CLOCK_MONOTONIC). gpu_done - start is the
// game's render latency (input sample -> frame rendered); display adds the
// compositor's part on top, which is the same for every injector config.
#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#include "refrakt/latency/frame_gate.h"

namespace refrakt::latency {

class FrameLog {
 public:
  ~FrameLog() { destroy(); }
  bool init(VkDevice device, const FrameGateFns& fns, const std::string& path);
  bool ready() const { return file_ != nullptr; }
  // Right after the present down-call (and pacing) returned, on the present queue.
  void afterPresent(VkQueue queue, int64_t presentCallNs, int64_t returnNs);
  void destroy();

 private:
  static constexpr uint32_t kRing = 8;
  struct Slot {
    VkFence fence = VK_NULL_HANDLE;
    std::atomic<bool> busy{false};
    int64_t start = 0, present = 0;
  };
  void worker();
  VkDevice device_ = VK_NULL_HANDLE;
  FrameGateFns fn_{};
  std::array<Slot, kRing> slots_{};
  uint32_t next_ = 0;
  int64_t lastReturn_ = 0;
  FILE* file_ = nullptr;
  std::mutex mtx_;
  std::condition_variable cv_;
  std::deque<uint32_t> queue_;
  bool stop_ = false;
  std::thread thread_;
};

}  // namespace refrakt::latency
