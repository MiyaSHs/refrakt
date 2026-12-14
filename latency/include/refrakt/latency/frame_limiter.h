// SPDX-License-Identifier: MIT-0
// CPU frame limiter: absolute-deadline clock_nanosleep(CLOCK_MONOTONIC) followed by
// a short spin tail for sub-100us accuracy. Called by the layer in vkQueuePresentKHR
// right before calling down the chain.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace refrakt::latency {

using Nanos = int64_t;

Nanos monotonicNowNs();

// Pure deadline logic (no clock access) so it can be unit tested.
struct LimiterSchedule {
  Nanos interval = 0;   // 0 = disabled
  Nanos deadline = 0;   // next allowed present time; 0 = not started

  void setInterval(Nanos ns) { interval = ns; deadline = 0; }
  // Returns the time to wait until (<= now means "don't wait"), and advances the
  // schedule. If we are more than one interval late, re-anchor to `now` instead of
  // trying to catch up with a burst of fast frames.
  Nanos next(Nanos now);
};

// Fixed-size ring of samples with percentile queries.
class IntervalStats {
 public:
  static constexpr size_t kCap = 256;
  void push(Nanos v);
  size_t count() const { return n_; }
  Nanos percentile(double p) const;  // p in [0,1]; 0 when empty
  double meanNs() const;
  void clear() { n_ = 0; head_ = 0; }

 private:
  std::array<Nanos, kCap> buf_{};
  size_t n_ = 0, head_ = 0;
};

struct LimiterStats {
  uint64_t frames = 0;
  uint64_t lateFrames = 0;     // frames that arrived after their deadline (no wait)
  double targetFps = 0;
  double intervalP50Ms = 0;    // present-to-present interval as seen by the limiter
  double intervalP99Ms = 0;
  double meanFps = 0;
  double sleepMeanMs = 0;      // time spent waiting per frame
  double overshootP99Us = 0;   // wake-up error after the deadline
};

class FrameLimiter {
 public:
  // Spin tail before the deadline (default 300 us; kernel timer slack is ~50 us,
  // the rest covers scheduler wake-up jitter).
  explicit FrameLimiter(Nanos spinTailNs = 300'000) : spinTail_(spinTailNs) {}

  void setTarget(double fps);          // <= 0 disables
  double target() const { return fps_; }
  bool enabled() const { return sched_.interval > 0; }

  // Blocks until the next frame deadline. Always records stats, even if disabled.
  void waitBeforePresent();

  LimiterStats stats() const;
  void resetStats();

 private:
  Nanos spinTail_;
  double fps_ = 0;
  LimiterSchedule sched_;
  Nanos lastReturn_ = 0;
  uint64_t frames_ = 0, late_ = 0;
  IntervalStats intervals_, sleeps_, overshoot_;
};

}  // namespace refrakt::latency
