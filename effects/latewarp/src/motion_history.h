// SPDX-License-Identifier: MIT-0
// Lock-free, single-writer / multi-reader history of accumulated relative
// mouse motion with CLOCK_MONOTONIC timestamps (ns). Pure, no Vulkan.
#pragma once

#include <atomic>
#include <cstdint>

namespace refrakt::latewarp {

class MotionHistory {
public:
    static constexpr uint32_t kSize = 2048;  // ~2 s at 1 kHz polling

    struct Sample {
        int64_t tNs = 0;
        int64_t x = 0, y = 0;  // cumulative counts
    };

    // Writer thread only.
    void push(int64_t tNs, int32_t dx, int32_t dy);

    // Any thread. Cumulative counts up to now.
    Sample latest() const;
    // Cumulative counts at time t (last sample with tNs <= t). If t is older than
    // the history, the oldest retained sample; if empty, zeros.
    Sample at(int64_t tNs) const;
    // at() for n times in descending order (newest first), one scan.
    void atMany(const int64_t* tNs, Sample* out, int n) const;
    uint64_t count() const { return head_.load(std::memory_order_acquire); }

private:
    struct Slot {
        std::atomic<uint32_t> seq{0};
        std::atomic<int64_t> t{0}, x{0}, y{0};
    };
    bool read(uint64_t idx, Sample* out) const;

    Slot slots_[kSize];
    std::atomic<uint64_t> head_{0};
    int64_t cx_ = 0, cy_ = 0;  // writer-private
};

}  // namespace refrakt::latewarp
