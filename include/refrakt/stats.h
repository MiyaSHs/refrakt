// SPDX-License-Identifier: MIT-0
// stats.json writer ($XDG_RUNTIME_DIR/refrakt/stats.json, at most 1 Hz, atomic).
#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <string>
#include <utility>
#include <vector>

namespace refrakt {

struct Stats {
    bool enabled = false;
    double fps = 0;
    double presentP50Ms = 0, presentP99Ms = 0;
    double gpuTotalMs = 0;
    std::vector<std::pair<std::string, double>> gpuPasses;  // per effect/provider
    std::vector<std::string> chain;
    std::vector<std::string> warnings;
    std::string mode = "post";
    // Where the live depth / motion come from (provider.h depthSourceName /
    // motionSourceName); empty = not reported (field omitted).
    std::string depthSource, motionSource;
    // Camera jitter in injector mode: "refrakt (...)", "game (...)" or "none: <why>"; empty = omitted.
    std::string jitterSource;
    std::string profile;  // active per-game profile file (empty = refrakt.ini only)
    unsigned width = 0, height = 0;
    // Monotonic counters since swapchain creation: every vkQueuePresentKHR seen,
    // and those that went through the effect chain (smoke tests check processed > 0).
    uint64_t presents = 0, processed = 0;
    std::string governorJson;  // raw JSON object (Chain::governorJson()); omitted if empty
    std::string fpsTargetJson;  // raw JSON object (Chain::fpsTargetJson()); omitted if empty
};

std::string statsToJson(const Stats& s);

// Tracks present intervals (rolling window) and writes stats.json <= 1 Hz.
class StatsWriter {
public:
    explicit StatsWriter(std::string path = {});  // empty -> runtimeDir()/stats.json
    // Call on every present.
    void notePresent(std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now());
    // Fills fps/p50/p99 into `s` and writes when >= 1 s since the last write.
    bool maybeWrite(Stats& s, std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now());
    bool writeNow(Stats& s);
    void fillTiming(Stats& s) const;
    const std::string& path() const { return path_; }

private:
    std::string path_;
    std::deque<double> intervalsMs_;
    std::chrono::steady_clock::time_point last_{}, lastWrite_{};
    bool haveLast_ = false;
};

}  // namespace refrakt
