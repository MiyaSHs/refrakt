// SPDX-License-Identifier: MIT-0
// Frame-rate target controller (include/refrakt/fps_target.h). The rules are
// adapted from Photon's DYN dynamic quality (github.com/MiyaSHs/photon, MIT-0,
// src/proxy_shaderapi/dynq.c): engage on the 1 % lows before the budget is
// crossed, check each step, hold when steps do not help, LIFO release with
// probation. The steps are refrakt's (effect resolution / samples, depth rate).
#include <refrakt/cnum.h>
#include "json.h"

#include <refrakt/fps_target.h>
#include <refrakt/log.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

namespace refrakt {
namespace {

std::atomic<float> g_depthRateCap{0.f};

constexpr QualityKnob kKnobs[] = {
    // quality: 0 low .. 3 ultra, 4 auto (= high, medium above 1440p)
    {"refrakt_gtao", "quality", 4.f, 2.f},
    {"refrakt_ssgi", "quality", 4.f, 2.f},
    {"refrakt_ssr", "quality", 4.f, 2.f},
};

std::string fmtV(double v)
{
    return formatFixed(std::isfinite(v) ? v : 0.0, 2);
}

double nthOf(std::vector<double>& v, double q)
{
    const size_t k = std::min(v.size() - 1, size_t(q * double(v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(k), v.end());
    return v[k];
}

}  // namespace

double fpsTargetFromConfig(const Config& cfg)
{
    auto v = cfg.get("general", "fps_target");
    if (!v || v->empty()) return 0;
    bool b = true;
    if (parseBool(*v, &b) && !b) return 0;  // "off" / "false"
    double d = 0;
    if (parseDouble(v->c_str(), &d) == v->c_str() || !std::isfinite(d) || d <= 0) return 0;
    return std::clamp(d, 10.0, 1000.0);
}

const QualityKnob* qualityKnob(const std::string& effect)
{
    for (const auto& k : kKnobs)
        if (effect == k.effect) return &k;
    return nullptr;
}

float knobLevel(const QualityKnob& k, float v)
{
    if (k.autoValue >= 0 && std::fabs(v - k.autoValue) < 0.5f) return k.autoMeans;
    return v;
}

std::vector<QualityStep> qualityStepsFor(const std::string& effect, float minScale)
{
    std::vector<QualityStep> out;
    // samples first (cheaper in looks than resolution), then resolution
    if (const QualityKnob* k = qualityKnob(effect))
        for (float lvl : {1.f, 0.f}) {
            QualityStep s;
            s.kind = StepKind::Param;
            s.effect = effect;
            s.param = k->param;
            s.value = lvl;
            s.name = effect + ":" + k->param + ":" + std::to_string(int(lvl));
            out.push_back(std::move(s));
        }
    if (minScale < 0.999f)
        for (float f : {0.75f, 0.5f}) {
            const float v = std::max(f, minScale);
            if (!out.empty() && out.back().kind == StepKind::Scale && out.back().value <= v + 1e-3f) break;
            QualityStep s;
            s.kind = StepKind::Scale;
            s.effect = effect;
            s.value = v;
            s.name = effect + ":scale:" + formatFixed(v, 2);
            out.push_back(std::move(s));
        }
    return out;
}

std::vector<QualityStep> depthRateSteps()
{
    std::vector<QualityStep> out;
    for (float hz : {30.f, 20.f}) {
        QualityStep s;
        s.kind = StepKind::DepthRate;
        s.value = hz;
        s.name = "depth:rate:" + std::to_string(int(hz));
        out.push_back(std::move(s));
    }
    return out;
}

void setFpsTargetDepthRateCap(float hz)
{
    g_depthRateCap.store(std::isfinite(hz) && hz > 0 ? hz : 0.f, std::memory_order_relaxed);
}

float fpsTargetDepthRateCap()
{
    return g_depthRateCap.load(std::memory_order_relaxed);
}

// ---------------------------------------------------------------- controller

void FpsController::configure(double targetFps)
{
    const double f = std::isfinite(targetFps) && targetFps > 0 ? targetFps : 0;
    if (f == fps_) return;
    fps_ = f;
    if (fps_ <= 0 && wasOn_) {
        releaseAll();
        wasOn_ = false;
        state_ = "off";
        log(Level::Info, "fps target: off (engaged %llu, released %llu, did not help %llu, re-engaged after a dip %llu)",
            (unsigned long long)engages_, (unsigned long long)releases_, (unsigned long long)useless_,
            (unsigned long long)reverts_);
    }
}

int FpsController::index(const std::string& name) const
{
    for (size_t i = 0; i < steps_.size(); ++i)
        if (steps_[i].name == name) return int(i);
    return -1;
}

bool FpsController::engaged(const std::string& name) const
{
    const int i = index(name);
    return i >= 0 && eng_[size_t(i)];
}

void FpsController::setSteps(std::vector<QualityStep> steps)
{
    const auto old = std::move(steps_);
    const auto oldEng = eng_;
    const auto oldTop = top_;
    const auto oldBar = barUntil_, oldBarLen = barLen_, oldCorr = corr_, oldMeas = meas_, oldMeasT = measT_;
    steps_ = std::move(steps);
    const size_t n = steps_.size();
    eng_.assign(n, 0);
    barUntil_.assign(n, 0);
    barLen_.assign(n, 0);
    corr_.assign(n, 0);
    meas_.assign(n, 0);
    measT_.assign(n, 0);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < old.size(); ++j)
            if (old[j].name == steps_[i].name) {
                eng_[i] = oldEng[j];
                barUntil_[i] = oldBar[j];
                barLen_[i] = oldBarLen[j];
                corr_[i] = oldCorr[j];
                meas_[i] = oldMeas[j];
                measT_[i] = oldMeasT[j];
            }
    top_.clear();
    for (size_t j : oldTop) {
        const int i = index(old[j].name);
        if (i >= 0 && eng_[size_t(i)]) top_.push_back(size_t(i));
    }
    check_ = prob_ = -1;  // a rebuilt chain changes the frame time: measure afresh
}

void FpsController::setExpected(const std::string& name, double ms)
{
    const int i = index(name);
    if (i >= 0) steps_[size_t(i)].expectedMs = std::isfinite(ms) ? ms : -1;
}

void FpsController::setAvailable(const std::string& name, bool on)
{
    const int i = index(name);
    if (i >= 0) steps_[size_t(i)].available = on;
}

void FpsController::releaseAll()
{
    std::fill(eng_.begin(), eng_.end(), 0);
    top_.clear();
    check_ = prob_ = -1;
}

FpsController::Win FpsController::range(double from, double to, bool sinceMove) const
{
    Win w;
    if (sinceMove && from < tMove_) from = tMove_;
    std::vector<double> v;
    v.reserve(std::min(n_, kRing));
    double sum = 0;
    for (size_t j = 0; j < n_; ++j) {
        const size_t i = (i_ + kRing - 1 - j) % kRing;
        if (t_[i] <= from) break;
        if (t_[i] > to) continue;
        v.push_back(ms_[i]);
        sum += ms_[i];
    }
    w.n = v.size();
    if (v.empty()) return w;
    w.mean = sum / double(v.size());
    w.p99 = nthOf(v, 0.99);
    w.median = nthOf(v, 0.5);
    return w;
}

// The ms a frame engaging step s is expected to save now: the live estimate x what
// its checks learned; else what its last check measured (within a minute); < 0 unknown.
double FpsController::expected(size_t s) const
{
    const double e = steps_[s].expectedMs;
    if (e >= 0) return e * (corr_[s] > 0 ? corr_[s] : 1.0);
    if (measT_[s] > 0 && now_ - measT_[s] < 60.0) return meas_[s] > 0 ? meas_[s] : 0;
    return -1;
}

void FpsController::move(size_t s, bool on, double t, const std::string& why, const Win& w)
{
    eng_[s] = on ? 1 : 0;
    tMove_ = t;
    lastAction_ = std::string(on ? "engage " : "release ") + steps_[s].name + " (" + why + ")";
    log(Level::Info, "fps target: %s (p99 %.2f ms, mean %.2f ms, target %.0f fps)", lastAction_.c_str(), w.p99,
        w.mean, fps_);
}

bool FpsController::onFrame(double t, double ms)
{
    now_ = t;
    if (fps_ <= 0) return false;
    if (!wasOn_) {
        wasOn_ = true;
        tMove_ = t + 2.5;  // settle after switching on
        state_ = "settling";
        log(Level::Info, "fps target: on, %.0f fps, %zu steps", fps_, steps_.size());
    }
    const double budget = 1000.0 / fps_;
    // A hitch (load, streaming, a pause) is not something a step can fix: left out, 1.5 s to settle.
    // Photon used 6 budgets; relative to the recent median here, so a game far below the
    // target (20 fps for a 144 target) still counts.
    if (!(ms > 0) || ms > 250 || (lastMedian_ > 0 && ms > 6 * lastMedian_)) {
        tMove_ = std::max(tMove_, t + 1.5);
        return false;
    }
    ms_[i_] = ms;
    t_[i_] = t;
    i_ = (i_ + 1) % kRing;
    if (n_ < kRing) ++n_;
    if (t - tMove_ < 0.5) return false;
    {
        const Win w = window(t, 1.5);
        if (w.n) lastMedian_ = w.median;
        if (w.n < 8 || (w.n < 20 && t - tMove_ < 1.5)) return false;  // too few frames to judge
    }

    // The step released last, on probation: a dip engages it again and bars its release.
    if (prob_ >= 0) {
        const size_t s = size_t(prob_);
        const Win w = window(t, 2.0);
        if (w.n && w.p99 > 0.9 * budget) {
            barLen_[s] = barLen_[s] > 0 ? std::min(barLen_[s] * 2, 240.0) : 30.0;
            barUntil_[s] = t + barLen_[s];
            top_.push_back(s);
            ++reverts_;
            prob_ = -1;
            move(s, true, t, "its release made a dip: back on, release barred " + fmtV(barLen_[s]) + " s", w);
            state_ = "holding";
            return true;
        }
        if (t >= probUntil_) prob_ = -1;
    }

    // The step engaged last is measured for 2 s; nothing else moves meanwhile.
    if (check_ >= 0 && t < checkUntil_) return false;
    if (check_ >= 0) {
        const size_t s = size_t(check_);
        check_ = -1;
        const Win w = window(t, 1.5);
        // conclusive only if it started near the budget and the scene did not change under it
        if (w.n && checkPre_ >= 0.5 * budget && w.median <= 1.5 * checkPre_) {
            meas_[s] = checkPre_ - w.median;
            measT_[s] = t;
        }
        if (w.n && checkExp_ > 0.05) {  // learn: measured / expected (smoothed, 0.2..2)
            const double r = std::clamp((checkPre_ - w.median) / checkExp_, 0.2, 2.0);
            corr_[s] = corr_[s] > 0 ? 0.5 * corr_[s] + 0.5 * r : r;
        }
        if (w.n && w.median > checkPre_ * 0.98 && w.p99 > checkPre99_ * 0.9) {
            holdUntil_ = t + holdLen_;
            const double held = holdLen_;
            if (holdLen_ < 160) holdLen_ *= 2;
            if (!top_.empty() && top_.back() == s) top_.pop_back();
            ++useless_;
            move(s, false, t,
                 "did not help: median " + fmtV(checkPre_) + " -> " + fmtV(w.median) + " ms; held " + fmtV(held) +
                     " s (the game or another part bounds the frame)",
                 w);
            state_ = "held";
            return true;
        }
        holdLen_ = 10;
    }

    // Engage before the budget is crossed: the 1 % lows over 90 % of it, or rising
    // so fast they would pass it within a second.
    bool early = false;
    if (t - tMove_ >= 1.5) {
        const Win a = range(t - 1.5, t - 0.75), b = range(t - 0.75, t);
        if (a.n >= 8 && b.n >= 8) early = b.p99 > 0.75 * budget && b.p99 + (b.p99 - a.p99) / 0.75 > budget;
    }
    Win w = window(t, 1.5);
    if (w.n && (w.p99 > 0.9 * budget || early)) {
        state_ = "over";
        if (t < holdUntil_) return false;
        // costliest first: the largest expected saving above 3 % of the budget, near-ties
        // (within 20 %) by order; an unmeasured step by order only when nothing measured is worth it
        double best = -1;
        for (size_t s = 0; s < steps_.size(); ++s)
            if (!eng_[s] && steps_[s].available) best = std::max(best, expected(s));
        int pick = -1;
        for (size_t s = 0; s < steps_.size() && pick < 0; ++s) {
            if (eng_[s] || !steps_[s].available) continue;
            const double e = expected(s);
            if (best >= 0.03 * budget) {
                if (e >= 0.8 * best) pick = int(s);
            } else if (e < 0) {
                pick = int(s);
            }
        }
        if (pick < 0) {
            lastAction_ = "over budget, nothing left to lower";
            return false;
        }
        const size_t s = size_t(pick);
        top_.push_back(s);
        check_ = pick;
        checkPre_ = w.median;
        checkPre99_ = w.p99;
        checkUntil_ = t + 2.0;
        checkExp_ = expected(s);
        ++engages_;
        prob_ = -1;
        std::string why = early && w.p99 <= 0.9 * budget ? "1% lows rising toward the budget"
                                                          : "1% lows over 90% of the budget";
        if (checkExp_ >= 0) why += ", expected saving " + fmtV(checkExp_) + " ms";
        move(s, true, t, why, w);
        return true;
    }

    // Release the last engaged step after 4 s with the 1 % lows under 75 % of the budget.
    if (!top_.empty() && t - tMove_ >= 4.0) {
        w = window(t, 4.0);
        if (w.n && w.p99 < 0.75 * budget) {
            const size_t s = top_.back();
            if (t < barUntil_[s]) {
                state_ = "holding";
                return false;
            }
            top_.pop_back();
            ++releases_;
            prob_ = int(s);
            probUntil_ = t + 2.0;
            check_ = -1;
            move(s, false, t, "4 s under 75% of the budget", w);
            state_ = top_.empty() ? "ok" : "lowered";
            return true;
        }
    }
    state_ = top_.empty() ? "ok" : "lowered";
    return false;
}

std::string FpsController::statusJson() const
{
    std::string o = "{\"target_fps\": " + fmtV(fps_);
    o += ", \"state\": " + json::quote(fps_ > 0 ? state_ : "off");
    const Win w = range(now_ - 1.5, now_, false);
    o += ", \"p99_ms\": " + fmtV(w.p99) + ", \"median_ms\": " + fmtV(w.median);
    o += ", \"engaged\": [";
    for (size_t k = 0; k < top_.size(); ++k) o += (k ? ", " : "") + json::quote(steps_[top_[k]].name);
    o += "], \"last_action\": " + json::quote(lastAction_);
    o += ", \"engages\": " + std::to_string(engages_) + ", \"releases\": " + std::to_string(releases_);
    o += ", \"did_not_help\": " + std::to_string(useless_) + ", \"reverts\": " + std::to_string(reverts_);
    return o + "}";
}

}  // namespace refrakt
