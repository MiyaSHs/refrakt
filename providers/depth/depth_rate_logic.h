// SPDX-License-Identifier: MIT-0
// Adaptive-rate AI depth (`[depth] rate_hz`): host-side scheduling of refraktd
// requests. Between results the provider warps the last filtered depth with the
// motion provider (shaders/depth_warp.comp) at the game's frame rate; a new
// inference is requested at `rate_hz` or early when the warp gets unreliable
// (disocclusion, low motion confidence, fast motion, scene cut).
// Pure logic, unit tested in test_depth_temporal.cpp.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <string>

namespace refrakt::depth {

struct RateSettings {
  float hz = 60.f;         // target inference rate; 0 = every frame (a request whenever a slot is free)
  float holes = 0.04f;     // fraction of model pixels that are warp holes (disoccluded) -> refresh
  float minConf = 0.4f;    // mean motion confidence below this -> refresh
  float fast = 0.008f;     // mean |motion| per frame, fraction of the image width -> refresh
  bool enabled() const { return hz > 0.f; }
};

inline float parseFloatOr(const std::optional<std::string>& v, const char* env, float def) {
  float out = def;
  auto apply = [&](const char* s) {
    char* end = nullptr;
    const float f = strtof(s, &end);
    if (end != s && std::isfinite(f)) out = f;
  };
  if (v) apply(v->c_str());
  if (env && *env) apply(env);
  return out;
}

// ini [depth] rate_hz (default 60; 0 / off = every frame), rate_holes, rate_min_conf,
// rate_fast; env REFRAKT_DEPTH_RATE_HZ overrides rate_hz.
inline RateSettings parseRateSettings(const std::optional<std::string>& hz, const char* envHz,
                                      const std::optional<std::string>& holes = std::nullopt,
                                      const std::optional<std::string>& minConf = std::nullopt,
                                      const std::optional<std::string>& fast = std::nullopt) {
  RateSettings s;
  auto off = [](const char* x) {
    const std::string t = x ? x : "";
    return t == "off" || t == "false" || t == "no" || t == "every" || t == "every_frame";
  };
  if (hz && off(hz->c_str())) s.hz = 0.f;
  else s.hz = parseFloatOr(hz, nullptr, s.hz);
  if (envHz && *envHz) s.hz = off(envHz) ? 0.f : parseFloatOr(std::nullopt, envHz, s.hz);
  s.hz = std::clamp(s.hz, 0.f, 1000.f);
  s.holes = std::clamp(parseFloatOr(holes, nullptr, s.holes), 0.f, 1.f);
  s.minConf = std::clamp(parseFloatOr(minConf, nullptr, s.minConf), 0.f, 1.f);
  s.fast = std::max(parseFloatOr(fast, nullptr, s.fast), 0.f);
  return s;
}

// Per-frame statistics of the warp pass (read back a few frames late).
struct WarpStats {
  bool valid = false;
  float holeFrac = 0.f;  // model pixels with no usable history (disoccluded / outside)
  float meanConf = 1.f;  // mean motion confidence
  float meanMv = 0.f;    // mean |motion| in px per frame / image width
};

enum class Refresh { None, Every, Due, Cut, Holes, Conf, Fast };
inline const char* refreshName(Refresh r) {
  switch (r) {
    case Refresh::None: return "none";
    case Refresh::Every: return "every";
    case Refresh::Due: return "due";
    case Refresh::Cut: return "cut";
    case Refresh::Holes: return "holes";
    case Refresh::Conf: return "conf";
    case Refresh::Fast: return "fast";
  }
  return "?";
}

class RateController {
 public:
  // now/dt in seconds; canWarp: temporal filter on and motion available (else every frame);
  // pending: a request is already in flight (early refreshes then wait for it).
  Refresh decide(double now, double dt, bool cut, const WarpStats& st, const RateSettings& s, bool canWarp,
                 bool pending) const {
    if (!s.enabled() || !canWarp) return Refresh::Every;
    if (cut) return Refresh::Cut;
    // half a frame of slack keeps the average at hz when frames don't divide it
    if (now + 0.5 * std::max(dt, 0.0) >= next_) return Refresh::Due;
    if (pending || !st.valid) return Refresh::None;
    if (st.holeFrac > s.holes) return Refresh::Holes;
    if (st.meanConf < s.minConf) return Refresh::Conf;
    if (st.meanMv > s.fast) return Refresh::Fast;
    return Refresh::None;
  }
  void submitted(double now, Refresh why, const RateSettings& s) {
    if (!s.enabled()) return;
    const double period = 1.0 / double(s.hz);
    // on schedule: keep the phase (average rate = hz); early or after a gap: restart
    next_ = (why == Refresh::Due && now - next_ < period) ? next_ + period : now + period;
  }
  void reset() { next_ = 0.0; }

 private:
  double next_ = 0.0;
};

}  // namespace refrakt::depth
