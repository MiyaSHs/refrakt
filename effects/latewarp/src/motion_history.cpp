// SPDX-License-Identifier: MIT-0
#include "motion_history.h"

namespace refrakt::latewarp {

void MotionHistory::push(int64_t tNs, int32_t dx, int32_t dy)
{
    cx_ += dx;
    cy_ += dy;
    const uint64_t h = head_.load(std::memory_order_relaxed);
    Slot& s = slots_[h % kSize];
    const uint32_t q = s.seq.load(std::memory_order_relaxed);
    s.seq.store(q + 1, std::memory_order_relaxed);  // odd: writing
    std::atomic_thread_fence(std::memory_order_release);
    s.t.store(tNs, std::memory_order_relaxed);
    s.x.store(cx_, std::memory_order_relaxed);
    s.y.store(cy_, std::memory_order_relaxed);
    s.seq.store(q + 2, std::memory_order_release);
    head_.store(h + 1, std::memory_order_release);
}

bool MotionHistory::read(uint64_t idx, Sample* out) const
{
    const Slot& s = slots_[idx % kSize];
    for (int tries = 0; tries < 4; ++tries) {
        const uint32_t q0 = s.seq.load(std::memory_order_acquire);
        if (q0 & 1) continue;
        Sample r;
        r.tNs = s.t.load(std::memory_order_relaxed);
        r.x = s.x.load(std::memory_order_relaxed);
        r.y = s.y.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (s.seq.load(std::memory_order_relaxed) == q0) {
            *out = r;
            return true;
        }
    }
    return false;
}

MotionHistory::Sample MotionHistory::latest() const
{
    const uint64_t h = head_.load(std::memory_order_acquire);
    Sample s;
    for (uint64_t i = h; i > 0 && h - i < kSize / 2; --i)
        if (read(i - 1, &s)) return s;
    return {};
}

MotionHistory::Sample MotionHistory::at(int64_t tNs) const
{
    const uint64_t h = head_.load(std::memory_order_acquire);
    if (h == 0) return {};
    // Leave a margin so the writer cannot lap the slots we read.
    const uint64_t span = h < kSize - 64 ? h : kSize - 64;
    Sample s, oldest;
    bool haveOldest = false;
    for (uint64_t k = 0; k < span; ++k) {
        if (!read(h - 1 - k, &s)) continue;
        if (s.tNs <= tNs) return s;
        oldest = s;
        haveOldest = true;
    }
    if (!haveOldest) return {};
    // Every sample is newer than t. If nothing has been overwritten yet, the
    // state before the first sample was zero; otherwise the oldest retained
    // sample is the best estimate.
    if (h <= kSize - 64) return {oldest.tNs, 0, 0};
    return oldest;
}

void MotionHistory::atMany(const int64_t* tNs, Sample* out, int n) const
{
    const uint64_t h = head_.load(std::memory_order_acquire);
    const uint64_t span = h < kSize - 64 ? h : kSize - 64;
    Sample s, oldest;
    bool haveOldest = false;
    int i = 0;
    for (uint64_t k = 0; k < span && i < n; ++k) {
        if (!read(h - 1 - k, &s)) continue;
        while (i < n && s.tNs <= tNs[i]) out[i++] = s;
        oldest = s;
        haveOldest = true;
    }
    Sample rest{};
    if (haveOldest) rest = h <= kSize - 64 ? Sample{oldest.tNs, 0, 0} : oldest;
    for (; i < n; ++i) out[i] = rest;
}

}  // namespace refrakt::latewarp
