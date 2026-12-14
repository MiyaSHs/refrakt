// SPDX-License-Identifier: MIT-0
#include "refrakt/latency/frame_log.h"

#include "refrakt/latency/frame_limiter.h"

namespace refrakt::latency {

bool FrameLog::init(VkDevice device, const FrameGateFns& fns, const std::string& path) {
  destroy();
  if (device == VK_NULL_HANDLE || !fns.complete() || path.empty()) return false;
  fn_ = fns;
  device_ = device;
  VkFenceCreateInfo ci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  for (auto& s : slots_)
    if (fn_.createFence(device, &ci, nullptr, &s.fence) != VK_SUCCESS) {
      destroy();
      return false;
    }
  file_ = std::fopen(path.c_str(), "w");
  if (!file_) {
    destroy();
    return false;
  }
  std::fputs("start_ns,present_ns,gpu_done_ns\n", file_);
  stop_ = false;
  thread_ = std::thread([this] { worker(); });
  return true;
}

void FrameLog::afterPresent(VkQueue queue, int64_t presentCallNs, int64_t returnNs) {
  if (!file_) return;
  const int64_t start = lastReturn_;
  lastReturn_ = returnNs;
  if (!start) return;
  Slot& s = slots_[next_];
  if (s.busy.load()) return;  // worker behind: skip this frame
  if (fn_.queueSubmit(queue, 0, nullptr, s.fence) != VK_SUCCESS) return;
  s.start = start;
  s.present = presentCallNs;
  s.busy = true;
  {
    std::lock_guard lk(mtx_);
    queue_.push_back(next_);
  }
  cv_.notify_one();
  next_ = (next_ + 1) % kRing;
}

void FrameLog::worker() {
  for (;;) {
    uint32_t i;
    {
      std::unique_lock lk(mtx_);
      cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
      if (queue_.empty()) return;
      i = queue_.front();
      queue_.pop_front();
    }
    Slot& s = slots_[i];
    const VkResult r = fn_.waitForFences(device_, 1, &s.fence, VK_TRUE, 2'000'000'000ull);
    const int64_t done = monotonicNowNs();
    if (r == VK_SUCCESS) {
      std::fprintf(file_, "%lld,%lld,%lld\n", (long long)s.start, (long long)s.present, (long long)done);
      fn_.resetFences(device_, 1, &s.fence);
      s.busy = false;
    }  // on timeout the slot stays busy (never reused)
  }
}

void FrameLog::destroy() {
  if (thread_.joinable()) {
    {
      std::lock_guard lk(mtx_);
      stop_ = true;
    }
    cv_.notify_one();
    thread_.join();
  }
  queue_.clear();
  if (device_ != VK_NULL_HANDLE)
    for (auto& s : slots_)
      if (s.fence != VK_NULL_HANDLE) {
        if (s.busy) fn_.waitForFences(device_, 1, &s.fence, VK_TRUE, 1'000'000'000ull);
        fn_.destroyFence(device_, s.fence, nullptr);
        s.fence = VK_NULL_HANDLE;
        s.busy = false;
      }
  if (file_) std::fclose(file_);
  file_ = nullptr;
  device_ = VK_NULL_HANDLE;
}

}  // namespace refrakt::latency
