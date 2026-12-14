// SPDX-License-Identifier: MIT-0
// Frame-rate target (opt-in `[general] fps_target = N`): holds N fps by
// stepping effect quality down (AO / SSR / GI resolution and sample quality,
// the AI depth model's inference rate) and back up with hysteresis. Never
// above the user's own settings: every step only lowers something the user
// configured higher. Pure logic (no Vulkan), unit tested (core/tests/test_fps_target.cpp);
// Chain feeds it every frame and applies the engaged steps.
//
// Controller adapted from Photon's DYN dynamic quality (github.com/MiyaSHs/photon,
// MIT-0, src/proxy_shaderapi/dynq.c); only the rules are ported, the steps are refrakt's:
//   - per frame: the present interval (ms); hitches (> 250 ms, or 6x the recent median)
//     are left out and give 1.5 s to settle;
//   - engage before the budget is crossed: the 99th percentile of the last 1.5 s
//     over 90 % of the budget (1000 / N ms), or rising so fast (last 0.75 s vs the
//     0.75 s before) that it passes the budget within a second;
//   - which step: the one expected to save the most now (refrakt's measured GPU ms
//     of that effect x a correction each step's checks learn) above 3 % of the
//     budget, near-ties (within 20 %) by the default order; unmeasured steps by the
//     order when nothing measured is worth it;
//   - each engaged step is checked for 2 s: no >= 2 % faster median (and no >= 10 %
//     better p99) = it did not help (the game is CPU-bound or something else bounds
//     the frame): undone, and nothing is engaged for 10 s (doubling to 160 s while
//     steps keep not helping);
//   - release the last engaged step (LIFO) only after 4 s with the 99th percentile
//     under 75 % of the budget; for 2 s after, a p99 over 90 % engages it again and
//     bars its release for 30 s (doubling to 240 s): no ping-pong;
//   - 0.5 s between moves; only samples since the last move count.
#pragma once

#include <refrakt/config.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace refrakt {

// [general] fps_target (0 / off / missing = off). Clamped to 10..1000.
double fpsTargetFromConfig(const Config& cfg);

enum class StepKind : uint8_t {
    Scale,      // effect resolution factor <= value (Effect::setScaleFactor)
    Param,      // effect parameter capped at value (e.g. quality 1 = medium samples)
    DepthRate,  // AI depth inference rate capped at value Hz ([depth] rate_hz)
};

struct QualityStep {
    std::string name;    // unique, e.g. "refrakt_gtao:scale:0.75", "refrakt_ssr:quality:1", "depth:rate:30"
    StepKind kind = StepKind::Scale;
    std::string effect;  // Scale / Param
    std::string param;   // Param
    float value = 1.f;
    double expectedMs = -1;  // saving per frame if engaged now; < 0 = unknown
    bool available = true;   // something to act on now (above the user's own setting, effect running)
};

// Steps the chain offers for one effect (in their default order). `minScale` from
// EffectInfo (1 = not scalable). Quality knobs come from a built-in table
// (refrakt_gtao / refrakt_ssgi / refrakt_ssr "quality").
std::vector<QualityStep> qualityStepsFor(const std::string& effect, float minScale);
// Depth-rate steps (30 Hz, then 20 Hz).
std::vector<QualityStep> depthRateSteps();

// A quality knob of an effect: param, the level each step caps it at, and how
// the user's value maps to a level (`autoValue` = "auto", counted as `autoMeans`).
struct QualityKnob {
    const char* effect;
    const char* param;
    float autoValue;  // < 0: none
    float autoMeans;
};
const QualityKnob* qualityKnob(const std::string& effect);
// User value as a comparable level (auto -> autoMeans).
float knobLevel(const QualityKnob& k, float userValue);

// The depth-rate cap the controller wants (0 = none); read by the depth provider
// every frame (process-wide, one controller per process in practice).
void setFpsTargetDepthRateCap(float hz);
float fpsTargetDepthRateCap();

class FpsController {
public:
    void configure(double targetFps);  // 0 = off (releases everything)
    double target() const { return fps_; }
    bool enabled() const { return fps_ > 0; }

    // New step list (chain rebuilt): engaged state of steps that stay (same name) is kept,
    // engaged steps that are gone are dropped. Order = default order.
    void setSteps(std::vector<QualityStep> steps);
    // Live estimate / availability (from the GPU timer, the user's settings).
    void setExpected(const std::string& name, double ms);
    void setAvailable(const std::string& name, bool on);

    // One presented frame at monotonic time t (s) with the interval since the last
    // one (ms). Returns true when the set of engaged steps changed.
    bool onFrame(double t, double intervalMs);

    const std::vector<QualityStep>& steps() const { return steps_; }
    bool engaged(size_t i) const { return i < eng_.size() && eng_[i]; }
    bool engaged(const std::string& name) const;
    size_t engagedCount() const { return top_.size(); }
    const std::string& lastAction() const { return lastAction_; }
    std::string statusJson() const;  // stats.json "fps_target"

private:
    static constexpr size_t kRing = 2048;
    struct Win {
        size_t n = 0;
        double p99 = 0, median = 0, mean = 0;
    };
    Win range(double from, double to, bool sinceMove = true) const;  // samples since the last move
    Win window(double t, double w) const { return range(t - w, t); }
    double expected(size_t s) const;
    void move(size_t s, bool on, double t, const std::string& why, const Win& w);
    void releaseAll();
    int index(const std::string& name) const;

    double fps_ = 0;
    std::vector<QualityStep> steps_;
    std::vector<uint8_t> eng_;
    std::vector<size_t> top_;  // engaged, in engage order (LIFO release)
    std::vector<double> barUntil_, barLen_, corr_, meas_, measT_;
    double holdUntil_ = 0, holdLen_ = 10;
    double ms_[kRing] = {}, t_[kRing] = {};
    size_t n_ = 0, i_ = 0;
    double now_ = 0, tMove_ = -1e9;
    double lastMedian_ = 0;  // median interval of the last judged window (hitch test)
    bool wasOn_ = false;
    int check_ = -1;
    double checkUntil_ = 0, checkPre_ = 0, checkPre99_ = 0, checkExp_ = -1;
    int prob_ = -1;
    double probUntil_ = 0;
    uint64_t engages_ = 0, releases_ = 0, useless_ = 0, reverts_ = 0;
    std::string lastAction_ = "none";
    std::string state_ = "off";
};

}  // namespace refrakt
