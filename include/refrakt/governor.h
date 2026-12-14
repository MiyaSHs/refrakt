// SPDX-License-Identifier: MIT-0
// Frame-time governor: keeps refrakt's GPU time inside a budget derived from a
// target fps by lowering the resolution of scalable effects first, then
// switching off the least important effects; restores quality with hysteresis
// when there is headroom again. Pure logic (no Vulkan), unit tested.
//
// Config (refrakt.ini):
//   [governor]
//   enabled = true
//   target_fps = 60          ; 0 -> [general] fps_limit, else 60
//   budget_ms = 0            ; 0 -> budget_fraction * 1000 / target_fps
//   budget_fraction = 0.25   ; share of the frame time refrakt may use
//   low_water = 0.6          ; restore quality only below this share of the budget
//   hold_samples = 30        ; timing samples between two actions
//   protect = sharpen, taa   ; never switched off (debug_* and split_view never are)
#pragma once

#include <refrakt/config.h>

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace refrakt {

struct GovernorSettings {
    bool enabled = false;
    double targetFps = 60;
    double budgetMs = 0;
    double budgetFraction = 0.25;
    double lowWater = 0.6;
    uint32_t holdSamples = 30;
    float scaleStep = 0.75f;  // multiply the scale by this per step
    std::set<std::string> protect;

    double effectiveBudgetMs() const;
};

GovernorSettings governorSettingsFromConfig(const Config& cfg);

struct GovernorEffect {
    std::string name;
    float minScale = 1.0f;  // governor factor floor; 1 = not scalable
    int importance = 50;    // lower dropped first; >= 100 never dropped
};

class Governor {
public:
    void configure(const GovernorSettings& s);
    const GovernorSettings& settings() const { return s_; }
    bool enabled() const { return s_.enabled; }

    // New effect list (chain rebuilt). State of effects that stay is kept.
    void setEffects(const std::vector<GovernorEffect>& effects);

    // Feed one new timing sample (refrakt total GPU ms, per-pass ms).
    // Returns true if any scale/disable decision changed.
    bool update(double totalMs, const std::vector<std::pair<std::string, double>>& passes);

    float scale(const std::string& name) const;  // governor factor, 1 = untouched
    bool disabled(const std::string& name) const;
    double smoothedMs() const { return emaMs_; }
    const std::string& lastAction() const { return lastAction_; }
    uint64_t actions() const { return actions_; }

    // JSON object for stats.json ("governor": {...}).
    std::string statusJson() const;

private:
    struct State {
        GovernorEffect fx;
        float scale = 1.0f;
        bool disabled = false;
        double costMs = 0;  // smoothed cost at the current scale (or at disabling)
        bool haveCost = false;
    };
    bool stepDown();
    bool stepUp();
    bool droppable(const State& st) const;

    GovernorSettings s_;
    std::vector<State> fx_;
    std::vector<std::string> disabledStack_;  // LIFO, re-enabled in reverse order
    double emaMs_ = 0;
    bool haveEma_ = false;
    uint32_t sinceAction_ = 0;
    uint32_t overStreak_ = 0, underStreak_ = 0;
    uint64_t actions_ = 0;
    std::string lastAction_ = "none";
    std::string state_ = "ok";
};

}  // namespace refrakt
