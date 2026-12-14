// SPDX-License-Identifier: MIT-0
// Frame-time governor (see include/refrakt/governor.h).
#include <refrakt/cnum.h>
#include "json.h"

#include <refrakt/governor.h>
#include <refrakt/log.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace refrakt {
namespace {

constexpr double kEmaAlpha = 0.1;
constexpr double kRestoreMargin = 0.85;  // predicted cost after a restore must fit in this share of budget

bool num(const Config& c, const char* key, double* out)
{
    auto v = c.get("governor", key);
    if (!v || v->empty()) return false;
    double d = 0;
    if (parseDouble(v->c_str(), &d) == v->c_str() || !std::isfinite(d)) return false;
    *out = d;
    return true;
}

std::string fmt(double v)
{
    return formatFixed(std::isfinite(v) ? v : 0.0, 3);
}

bool neverDrop(const std::string& n)
{
    return n == "split_view" || n.rfind("debug_", 0) == 0;
}

}  // namespace

double GovernorSettings::effectiveBudgetMs() const
{
    if (budgetMs > 0) return budgetMs;
    double fps = targetFps > 0 ? targetFps : 60.0;
    return std::clamp(budgetFraction, 0.01, 1.0) * 1000.0 / fps;
}

GovernorSettings governorSettingsFromConfig(const Config& cfg)
{
    GovernorSettings s;
    if (auto v = cfg.get("governor", "enabled")) parseBool(*v, &s.enabled);
    double d;
    s.targetFps = cfg.fpsLimit > 0 ? cfg.fpsLimit : 60.0;
    if (num(cfg, "target_fps", &d) && d > 0) s.targetFps = d;
    if (num(cfg, "budget_ms", &d) && d >= 0) s.budgetMs = d;
    if (num(cfg, "budget_fraction", &d) && d > 0) s.budgetFraction = std::min(d, 1.0);
    if (num(cfg, "low_water", &d) && d > 0) s.lowWater = std::clamp(d, 0.1, 0.95);
    if (num(cfg, "hold_samples", &d) && d >= 1) s.holdSamples = static_cast<uint32_t>(std::min(d, 10000.0));
    if (auto v = cfg.get("governor", "protect"))
        for (auto& n : splitList(*v)) s.protect.insert(n);
    return s;
}

void Governor::configure(const GovernorSettings& s)
{
    const bool wasEnabled = s_.enabled;
    s_ = s;
    if (wasEnabled && !s_.enabled) {
        for (auto& st : fx_) {
            st.scale = 1.0f;
            st.disabled = false;
        }
        disabledStack_.clear();
        state_ = "off";
    }
}

void Governor::setEffects(const std::vector<GovernorEffect>& effects)
{
    std::vector<State> next;
    for (const auto& e : effects) {
        State st;
        st.fx = e;
        st.fx.minScale = std::clamp(e.minScale, 0.0625f, 1.0f);
        for (const auto& old : fx_)
            if (old.fx.name == e.name) {
                st.scale = std::max(old.scale, st.fx.minScale);
                st.disabled = old.disabled;
                st.costMs = old.costMs;
                st.haveCost = old.haveCost;
            }
        next.push_back(std::move(st));
    }
    fx_ = std::move(next);
    std::vector<std::string> stack;
    for (const auto& n : disabledStack_)
        if (disabled(n)) stack.push_back(n);
    disabledStack_ = std::move(stack);
    sinceAction_ = 0;
    overStreak_ = underStreak_ = 0;
}

bool Governor::droppable(const State& st) const
{
    return !st.disabled && st.fx.importance < 100 && !neverDrop(st.fx.name) && !s_.protect.count(st.fx.name);
}

bool Governor::update(double totalMs, const std::vector<std::pair<std::string, double>>& passes)
{
    if (!s_.enabled || !std::isfinite(totalMs) || totalMs < 0) return false;
    emaMs_ = haveEma_ ? emaMs_ + kEmaAlpha * (totalMs - emaMs_) : totalMs;
    haveEma_ = true;
    for (const auto& [name, ms] : passes)
        for (auto& st : fx_)
            if (st.fx.name == name && !st.disabled) {
                st.costMs = st.haveCost ? st.costMs + kEmaAlpha * (ms - st.costMs) : ms;
                st.haveCost = true;
            }
    ++sinceAction_;
    const double budget = s_.effectiveBudgetMs();
    if (emaMs_ > budget) {
        ++overStreak_;
        underStreak_ = 0;
        state_ = "over";
    } else if (emaMs_ < budget * s_.lowWater) {
        ++underStreak_;
        overStreak_ = 0;
        state_ = disabledStack_.empty() && std::all_of(fx_.begin(), fx_.end(), [](const State& s) { return s.scale >= 1.f; })
                     ? "ok"
                     : "under";
    } else {
        overStreak_ = underStreak_ = 0;
        state_ = "ok";
    }
    const uint32_t hold = std::max<uint32_t>(1, s_.holdSamples);
    bool changed = false;
    if (overStreak_ >= hold && sinceAction_ >= hold) changed = stepDown();
    else if (underStreak_ >= 2 * hold && sinceAction_ >= 2 * hold) changed = stepUp();
    if (changed) {
        sinceAction_ = 0;
        overStreak_ = underStreak_ = 0;
        ++actions_;
        log(Level::Info, "governor: %s (gpu %.2f ms, budget %.2f ms)", lastAction_.c_str(), emaMs_, budget);
    }
    return changed;
}

bool Governor::stepDown()
{
    // 1. Lower the resolution of the most expensive scalable effect.
    State* best = nullptr;
    for (auto& st : fx_)
        if (!st.disabled && st.fx.minScale < 1.f && st.scale > st.fx.minScale + 1e-3f &&
            (!best || st.costMs > best->costMs))
            best = &st;
    if (best) {
        float ns = std::max(best->fx.minScale, best->scale * s_.scaleStep);
        double r = ns / best->scale;
        best->costMs *= r * r;
        emaMs_ -= best->costMs / (r * r) - best->costMs;  // anticipate the saving
        best->scale = ns;
        lastAction_ = "scale " + best->fx.name + " to " + fmt(ns);
        return true;
    }
    // 2. Switch off the least important (then most expensive) effect.
    for (auto& st : fx_)
        if (droppable(st) && (!best || st.fx.importance < best->fx.importance ||
                              (st.fx.importance == best->fx.importance && st.costMs > best->costMs)))
            best = &st;
    if (best) {
        best->disabled = true;
        disabledStack_.push_back(best->fx.name);
        emaMs_ = std::max(0.0, emaMs_ - best->costMs);
        lastAction_ = "disable " + best->fx.name;
        return true;
    }
    lastAction_ = "over budget, nothing left to lower";
    return false;
}

bool Governor::stepUp()
{
    const double room = s_.effectiveBudgetMs() * kRestoreMargin;
    // 1. Re-enable the most recently disabled effect if its last cost fits.
    if (!disabledStack_.empty()) {
        const std::string name = disabledStack_.back();
        for (auto& st : fx_)
            if (st.fx.name == name) {
                if (emaMs_ + st.costMs > room) return false;
                st.disabled = false;
                disabledStack_.pop_back();
                emaMs_ += st.costMs;
                lastAction_ = "enable " + name;
                return true;
            }
        disabledStack_.pop_back();
        return false;
    }
    // 2. Raise the scale of the most important scaled-down effect.
    State* best = nullptr;
    for (auto& st : fx_)
        if (!st.disabled && st.scale < 1.f && (!best || st.fx.importance > best->fx.importance)) best = &st;
    if (!best) return false;
    float ns = std::min(1.0f, best->scale / s_.scaleStep);
    double r = ns / best->scale;
    double extra = best->costMs * (r * r - 1.0);
    if (emaMs_ + extra > room) return false;
    best->costMs += extra;
    emaMs_ += extra;
    best->scale = ns;
    lastAction_ = "scale " + best->fx.name + " to " + fmt(ns);
    return true;
}

float Governor::scale(const std::string& name) const
{
    if (!s_.enabled) return 1.0f;
    for (const auto& st : fx_)
        if (st.fx.name == name) return st.scale;
    return 1.0f;
}

bool Governor::disabled(const std::string& name) const
{
    if (!s_.enabled) return false;
    for (const auto& st : fx_)
        if (st.fx.name == name) return st.disabled;
    return false;
}

std::string Governor::statusJson() const
{
    std::string o = "{\"enabled\": ";
    o += s_.enabled ? "true" : "false";
    o += ", \"state\": " + json::quote(s_.enabled ? state_ : "off");
    o += ", \"target_fps\": " + fmt(s_.targetFps);
    o += ", \"budget_ms\": " + fmt(s_.effectiveBudgetMs());
    o += ", \"gpu_ms_smoothed\": " + fmt(emaMs_);
    o += ", \"actions\": " + std::to_string(actions_);
    o += ", \"last_action\": " + json::quote(lastAction_);
    o += ", \"effects\": {";
    bool first = true;
    for (const auto& st : fx_) {
        o += (first ? "" : ", ") + json::quote(st.fx.name) + ": {\"scale\": " + fmt(st.scale) +
             ", \"disabled\": " + (st.disabled ? "true" : "false") + ", \"ms\": " + fmt(st.costMs) + "}";
        first = false;
    }
    return o + "}}";
}

}  // namespace refrakt
