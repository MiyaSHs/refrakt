// SPDX-License-Identifier: MIT-0
// CPU mirror of shaders/depth_temporal.comp (per-pixel blend) + the settings
// parsing for [depth] smooth / smooth_reject. Pure, unit tested.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <string>

namespace refrakt::depth {

struct TemporalSettings {
  float histWeight = 0.f;  // 0 = off
  float reject = 0.1f;
  bool enabled() const { return histWeight > 0.f; }
};

// ini [depth] smooth = 0..0.95 (history weight), smooth_reject = 0.01..1;
// env REFRAKT_DEPTH_SMOOTH overrides smooth.
inline TemporalSettings parseTemporalSettings(const std::optional<std::string>& smooth,
                                              const std::optional<std::string>& reject, const char* env) {
  TemporalSettings s;
  auto num = [](const std::string& v, float& out) {
    char* end = nullptr;
    float f = strtof(v.c_str(), &end);
    if (end != v.c_str() && std::isfinite(f)) out = f;
  };
  if (smooth) {
    if (*smooth == "true" || *smooth == "on") s.histWeight = 0.6f;
    else num(*smooth, s.histWeight);
  }
  if (reject) num(*reject, s.reject);
  if (env && *env) num(env, s.histWeight);
  s.histWeight = std::clamp(s.histWeight, 0.f, 0.95f);
  s.reject = std::clamp(s.reject, 0.01f, 1.f);
  return s;
}

// ---- `[depth] temporal`: model-resolution filter with affine alignment -------
// Mirrors shaders/depth_tstats.comp, depth_tsolve.comp, depth_tblend.comp
// (NumPy reference + flicker measurements: tools/depth-flicker/).
struct TemporalFilterSettings {
  float strength = 0.85f;  // max history weight; 0 = off
  float colorTol = 0.06f;
  float depthTol = 0.10f;
  float gradTol = 0.03f;
  float robust = 0.05f;
  float damp = 0.1f;
  float minStable = 0.05f;
  float maxCount = 16.f;
  bool enabled() const { return strength > 0.f; }
};

// ini [depth] temporal = on|off|0..0.95 (default on = 0.85); env REFRAKT_DEPTH_TEMPORAL overrides.
inline TemporalFilterSettings parseTemporalFilterSettings(const std::optional<std::string>& v, const char* env) {
  TemporalFilterSettings s;
  auto apply = [&](const std::string& x) {
    if (x == "off" || x == "false" || x == "no") s.strength = 0.f;
    else if (x == "on" || x == "true" || x == "yes") s.strength = 0.85f;
    else {
      char* end = nullptr;
      float f = strtof(x.c_str(), &end);
      if (end != x.c_str() && std::isfinite(f)) s.strength = f;
    }
  };
  if (v) apply(*v);
  if (env && *env) apply(env);
  s.strength = std::clamp(s.strength, 0.f, 0.95f);
  return s;
}

// Weighted sums over stable pixels (depth_tstats.comp).
struct AlignSums {
  double S = 0, Sx = 0, Sy = 0, Sxx = 0, Sxy = 0, stable = 0, total = 0;
  void add(float s, float cur, float hist) {
    S += s, Sx += s * cur, Sy += s * hist, Sxx += double(s) * cur * cur, Sxy += double(s) * cur * hist;
    stable += s > 0.25f ? 1 : 0;
    total += 1;
  }
};

struct Alignment {
  float a = 1.f, b = 0.f;
  bool cut = true;
};

// depth_tsolve.comp: least squares hist ~ a*cur + b, clamped, damped towards identity.
inline Alignment solveAlignment(const AlignSums& m, const TemporalFilterSettings& s, bool reset = false) {
  Alignment r;
  if (reset || m.total <= 0 || m.stable < s.minStable * m.total || m.S < 1e-3) return r;
  const double det = m.S * m.Sxx - m.Sx * m.Sx;
  double a = 1, b;
  if (det < 1e-6 * m.S * m.S) b = (m.Sy - m.Sx) / m.S;
  else a = (m.S * m.Sxy - m.Sx * m.Sy) / det, b = (m.Sy - a * m.Sx) / m.S;
  a = std::clamp(a, 0.67, 1.5);
  b = std::clamp(b, -0.3, 0.3);
  r.a = float(a + (1 - a) * s.damp);
  r.b = float(b * (1 - s.damp));
  r.cut = false;
  return r;
}

// Robust (Cauchy) weight of a pixel for the alignment, from the previous fit (depth_tstats.comp).
inline float alignWeight(float cur, float hist, float count, float agreeC, bool flat, const Alignment& prev,
                         const TemporalFilterSettings& s) {
  const float res = prev.a * cur + prev.b - hist;
  const float rw = 1.f / (1.f + (res / s.robust) * (res / s.robust));
  return (flat && count > 0.5f) ? agreeC * rw : 0.f;
}

// Colour agreement (max-channel difference) used for disocclusion.
inline float colorAgree(float maxChannelDiff, const TemporalFilterSettings& s) {
  return std::clamp(2.f - maxChannelDiff / s.colorTol, 0.f, 1.f);
}

// depth_tblend.comp, one pixel: returns {depth, sample count}.
struct BlendOut {
  float depth, count;
};
inline BlendOut temporalBlendPixel(float cur, float hist, float count, float agreeC, const Alignment& al,
                                   const TemporalFilterSettings& s) {
  if (al.cut) return {cur, 1.f};
  const float c = std::clamp(al.a * cur + al.b, 0.f, 1.f);
  const float agreeD = std::clamp(2.f - std::fabs(c - hist) / s.depthTol, 0.f, 1.f);
  const float n = count * agreeC * agreeD;
  const float w = std::min(n / (n + 1.f), s.strength);
  return {c + (hist - c) * w, std::min(n + 1.f, s.maxCount)};
}

// ---- `[depth] refine`: edge snapping in the upsample (shaders/depth_upsample.comp) ----
// Fog scene scale (depth.2 G channel = 1 / scene far/near ratio, 0 = far content
// or unknown). Smoothed over results (alpha per result), reset on scene cuts.
struct SceneScale {
  float invRatio = 0.f;
  bool valid = false;
  float alpha = 0.1f;
  void reset() {
    invRatio = 0.f;
    valid = false;
  }
  void update(float farRatio, bool cut) {
    const float x = farRatio > 1.f ? 1.f / farRatio : 0.f;
    if (!valid || cut) {
      invRatio = x;
      valid = true;
    } else {
      invRatio += alpha * (x - invRatio);
    }
  }
};

// Wide near/far window of the refine ([depth] edge_radius, model texels): the models ramp a
// silhouette over ~2 low-res texels 10-90 % (p90 ~4, tools/depth-flicker/edge_snap.py ramp), wider
// than the 4x4 footprint's inner taps, so the layer depths are taken from this window instead.
constexpr int kEdgeRadiusAuto = 2;
constexpr int kEdgeRadiusMax = 6;

struct RefineSettings {
  float strength = 1.f;   // 0 = joint-bilateral upsample only
  float edgeTol = 0.02f;  // near/far spread of the footprint that counts as a discontinuity
  int radius = kEdgeRadiusAuto;  // near/far window radius, model texels (0 = footprint only)
  float extend = 1.f;     // cap of the window max past the footprint's own, x its spread (near layer)
  float extendFar = 1.f;  // same for the window min (far layer)
  bool enabled() const { return strength > 0.f; }
};

// ini [depth] edge_radius = auto|off|0..6 (default auto); env REFRAKT_DEPTH_EDGE_RADIUS overrides.
inline int parseEdgeRadius(const std::optional<std::string>& v, const char* env) {
  int r = kEdgeRadiusAuto;
  auto apply = [&](const std::string& x) {
    if (x == "auto" || x == "on") r = kEdgeRadiusAuto;
    else if (x == "off" || x == "false" || x == "no") r = 0;
    else {
      char* end = nullptr;
      long n = strtol(x.c_str(), &end, 10);
      if (end != x.c_str()) r = int(std::clamp(n, 0L, long(kEdgeRadiusMax)));
    }
  };
  if (v) apply(*v);
  if (env && *env) apply(env);
  return r;
}

// ini [depth] refine = on|off|0..1 (default on = 1); env REFRAKT_DEPTH_REFINE overrides.
inline RefineSettings parseRefineSettings(const std::optional<std::string>& v, const char* env) {
  RefineSettings s;
  auto apply = [&](const std::string& x) {
    if (x == "off" || x == "false" || x == "no") s.strength = 0.f;
    else if (x == "on" || x == "true" || x == "yes") s.strength = 1.f;
    else {
      char* end = nullptr;
      float f = strtof(x.c_str(), &end);
      if (end != x.c_str() && std::isfinite(f)) s.strength = f;
    }
  };
  if (v) apply(*v);
  if (env && *env) apply(env);
  s.strength = std::clamp(s.strength, 0.f, 1.f);
  return s;
}

// One pixel: history already reprojected (hist) and whether it lies inside the frame.
inline float temporalBlend(float cur, float hist, bool inside, float conf, const TemporalSettings& s) {
  float w = inside ? s.histWeight * std::clamp(conf, 0.f, 1.f) : 0.f;
  float diff = std::fabs(cur - hist);
  w *= std::clamp(2.f - 2.f * diff / std::max(s.reject, 1e-4f), 0.f, 1.f);
  return cur + (hist - cur) * w;
}

}  // namespace refrakt::depth
