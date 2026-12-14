// SPDX-License-Identifier: MIT-0
#include "refrakt/latency/frame_limiter.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <ctime>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define REFRAKT_CPU_RELAX() _mm_pause()
#elif defined(__aarch64__)
#define REFRAKT_CPU_RELAX() asm volatile("yield")
#else
#define REFRAKT_CPU_RELAX() ((void)0)
#endif

namespace refrakt::latency {

Nanos monotonicNowNs() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<Nanos>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

Nanos LimiterSchedule::next(Nanos now) {
  if (interval <= 0) return now;
  if (deadline == 0 || now - deadline > interval) {
    // First frame or far behind: re-anchor, no wait this frame.
    deadline = now + interval;
    return now;
  }
  const Nanos wakeAt = deadline;
  deadline += interval;
  return wakeAt;
}

void IntervalStats::push(Nanos v) {
  buf_[head_] = v;
  head_ = (head_ + 1) % kCap;
  if (n_ < kCap) ++n_;
}

Nanos IntervalStats::percentile(double p) const {
  if (n_ == 0) return 0;
  std::array<Nanos, kCap> tmp;
  std::copy(buf_.begin(), buf_.begin() + n_, tmp.begin());
  p = std::clamp(p, 0.0, 1.0);
  const size_t idx = std::min(n_ - 1, static_cast<size_t>(std::llround(p * double(n_ - 1))));
  std::nth_element(tmp.begin(), tmp.begin() + idx, tmp.begin() + n_);
  return tmp[idx];
}

double IntervalStats::meanNs() const {
  if (n_ == 0) return 0;
  double s = 0;
  for (size_t i = 0; i < n_; ++i) s += double(buf_[i]);
  return s / double(n_);
}

void FrameLimiter::setTarget(double fps) {
  if (!(fps > 0) || !std::isfinite(fps)) {
    fps_ = 0;
    sched_.setInterval(0);
    return;
  }
  if (fps == fps_) return;
  fps_ = fps;
  sched_.setInterval(static_cast<Nanos>(std::llround(1e9 / fps)));
}

static void sleepUntil(Nanos t) {
  timespec ts{};
  ts.tv_sec = t / 1'000'000'000;
  ts.tv_nsec = t % 1'000'000'000;
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
  }
}

void FrameLimiter::waitBeforePresent() {
  const Nanos start = monotonicNowNs();
  Nanos end = start;
  if (sched_.interval > 0) {
    const Nanos wakeAt = sched_.next(start);
    if (wakeAt > start) {
      if (wakeAt - start > spinTail_) sleepUntil(wakeAt - spinTail_);
      while ((end = monotonicNowNs()) < wakeAt) REFRAKT_CPU_RELAX();
      overshoot_.push(end - wakeAt);
    } else {
      ++late_;
    }
  }
  sleeps_.push(end - start);
  if (lastReturn_ != 0) intervals_.push(end - lastReturn_);
  lastReturn_ = end;
  ++frames_;
}

LimiterStats FrameLimiter::stats() const {
  LimiterStats s;
  s.frames = frames_;
  s.lateFrames = late_;
  s.targetFps = fps_;
  s.intervalP50Ms = double(intervals_.percentile(0.5)) / 1e6;
  s.intervalP99Ms = double(intervals_.percentile(0.99)) / 1e6;
  const double mean = intervals_.meanNs();
  s.meanFps = mean > 0 ? 1e9 / mean : 0;
  s.sleepMeanMs = sleeps_.meanNs() / 1e6;
  s.overshootP99Us = double(overshoot_.percentile(0.99)) / 1e3;
  return s;
}

void FrameLimiter::resetStats() {
  frames_ = late_ = 0;
  intervals_.clear();
  sleeps_.clear();
  overshoot_.clear();
}

}  // namespace refrakt::latency
