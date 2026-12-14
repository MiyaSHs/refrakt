// SPDX-License-Identifier: MIT-0
// Pure helper math for the motion provider. Mirrored in shaders/motion_common.glsl;
// keep both in sync (unit-tested here).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace refrakt::motion {

struct Dim {
  uint32_t w = 0, h = 0;
  bool operator==(const Dim&) const = default;
};

struct Vec2 {
  float x = 0, y = 0;
};

// Sub-pixel offset of the minimum of a parabola through (-1,a) (0,b) (1,c).
// Returns a value in [-0.5, 0.5]; 0 when the fit is degenerate (flat or concave).
inline float parabolaOffset(float a, float b, float c) {
  float den = a - 2.0f * b + c;
  if (!(den > 1e-6f)) return 0.0f;
  float off = 0.5f * (a - c) / den;
  return std::clamp(off, -0.5f, 0.5f);
}

// Forward/backward consistency confidence (Sundaram-style test, soft version).
// f = forward flow at p (current -> previous), b = backward flow sampled at p+f
// (previous -> current). Perfectly consistent: f + b = 0 -> 1. Returns 0..1.
inline float consistencyConfidence(float fx, float fy, float bx, float by,
                                   float alpha = 0.01f, float beta = 0.5f) {
  float ex = fx + bx, ey = fy + by;
  float err2 = ex * ex + ey * ey;
  float tol = alpha * (fx * fx + fy * fy + bx * bx + by * by) + beta;
  float r = err2 / tol;
  return std::clamp(1.0f - r, 0.0f, 1.0f);
}

// Luma resolution for a working extent and divisor (2 or 4), rounded up, >= 1.
inline Dim lumaDim(Dim work, uint32_t divisor) {
  divisor = std::max<uint32_t>(divisor, 1);
  return {std::max<uint32_t>(1, (work.w + divisor - 1) / divisor),
          std::max<uint32_t>(1, (work.h + divisor - 1) / divisor)};
}

// Pyramid of halved levels starting at `base` (level 0 = base). Stops before a
// level would be smaller than `minSide` in either dimension, max `maxLevels`.
inline std::vector<Dim> pyramidDims(Dim base, uint32_t minSide = 32, uint32_t maxLevels = 6) {
  std::vector<Dim> out;
  Dim d = base;
  out.push_back(d);
  while (out.size() < maxLevels) {
    Dim n{std::max<uint32_t>(1, (d.w + 1) / 2), std::max<uint32_t>(1, (d.h + 1) / 2)};
    if (n.w < minSide || n.h < minSide) break;
    out.push_back(n);
    d = n;
  }
  return out;
}

// Number of blocks covering `d` with square blocks of `block` px.
inline Dim blockGrid(Dim d, uint32_t block) {
  return {(d.w + block - 1) / block, (d.h + block - 1) / block};
}

// Pixel stride of the global-motion SAD so a level is sampled at ~4096 points.
inline int gmStep(Dim d) {
  int s = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(d.w) * d.h / 4096.0)));
  return std::max(1, s);
}

// NVOF output grid for the given luma size and grid cell size.
inline Dim nvofGrid(Dim luma, uint32_t grid) { return blockGrid(luma, grid); }

// NVOF output grid from REFRAKT_MOTION_NVOF_GRID: `want` (1,2,4,8) if the device
// supports it (VkOpticalFlowGridSizeFlagsNV: bit value == cell size), else 4.
inline uint32_t chooseNvofGrid(uint32_t want, uint32_t supportedMask) {
  if ((want == 1 || want == 2 || want == 4 || want == 8) && (supportedMask & want)) return want;
  return 4;
}

// REFRAKT_MOTION_NVOF_PERF: VkOpticalFlowPerformanceLevelNV value (1 slow, 2 medium, 3 fast);
// unknown / unset -> medium.
inline uint32_t parsePerfLevel(const char* s) {
  if (!s) return 2;
  auto eq = [&](const char* t) {
    const char* a = s;
    for (; *a && *t; ++a, ++t)
      if ((*a | 0x20) != *t) return false;
    return *a == 0 && *t == 0;
  };
  if (eq("slow")) return 1;
  if (eq("fast")) return 3;
  return 2;
}
inline const char* perfName(uint32_t level) {
  return level == 1 ? "slow" : level == 3 ? "fast" : "medium";
}

// "0" / "1" style env flag; anything else (or unset) -> def.
inline bool parseFlag(const char* s, bool def) {
  if (!s || !*s) return def;
  if (s[0] == '0' || s[0] == 'n' || s[0] == 'N' || s[0] == 'f' || s[0] == 'F') return false;
  if (s[0] == '1' || s[0] == 'y' || s[0] == 'Y' || s[0] == 't' || s[0] == 'T') return true;
  return def;
}

// NVOF sessions. Luma slot c holds the current frame (parity c), 1-c the previous one.
// Without hints: 2 sessions, session k = input slot k, reference slot 1-k; it plays
// forward (cur -> prev) at parity k and backward (prev -> cur) at parity 1-k.
// With hints: 4 sessions, each always in one role so its temporal hints (its own
// previous output) point the right way: 0/1 forward at parity 0/1, 2/3 backward at
// parity 0/1 (session 2+c: input slot 1-c, reference slot c). Session k writes flow k.
inline uint32_t nvofSessionCount(bool hints) { return hints ? 4u : 2u; }
inline uint32_t fwdSession(uint32_t c, bool /*hints*/) { return c & 1u; }
inline uint32_t bwdSession(uint32_t c, bool hints) { return hints ? 2u + (c & 1u) : 1u - (c & 1u); }
inline uint32_t sessionInputSlot(uint32_t k) { return k < 2 ? k : 1u - (k - 2u); }

// Local texture confidence from the (averaged, contrast-normalised) structure tensor
// [sxx sxy; sxy syy] of the luma over the matching window. Energy = sqrt(lmin + 0.1 lmax):
// mostly the smaller eigenvalue (aperture problem), a little of the larger one so
// strong single edges are not treated as flat. smoothstep(lo, hi, energy).
// Mirrored in shaders/motion_common.glsl (textureConfidence).
inline float textureConfidence(float sxx, float sxy, float syy, float lo, float hi) {
  float tr = 0.5f * (sxx + syy);
  float d = std::sqrt(std::max(0.25f * (sxx - syy) * (sxx - syy) + sxy * sxy, 0.0f));
  float lmax = tr + d, lmin = std::max(tr - d, 0.0f);
  float e = std::sqrt(lmin + 0.1f * lmax);
  float t = std::clamp((e - lo) / std::max(hi - lo, 1e-6f), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

// NVOF matching cost -> 0..1 (cost 0 = 1, cost >= scale = 0).
inline float costConfidence(float cost, float scale) {
  return std::clamp(1.0f - cost / std::max(scale, 1e-6f), 0.0f, 1.0f);
}

// Smoothness prior (shaders/motion_smooth.comp): result = mix(avg, v, c) where avg is
// the weighted mean of v (weight c) and its neighbours (weights w_i) plus the global
// vector (weight gw). Returns v when the total weight is ~0.
struct WeightedVec {
  float x, y, w;
};
inline Vec2 smoothVector(Vec2 v, float c, const std::vector<WeightedVec>& nb, Vec2 global,
                         float gw) {
  float sx = v.x * c, sy = v.y * c, sw = c;
  for (const auto& n : nb) {
    sx += n.x * n.w;
    sy += n.y * n.w;
    sw += n.w;
  }
  sx += global.x * gw;
  sy += global.y * gw;
  sw += gw;
  if (!(sw > 1e-4f)) return v;
  Vec2 a{sx / sw, sy / sw};
  return {a.x + (v.x - a.x) * c, a.y + (v.y - a.y) * c};
}

// VK_FORMAT_R16G16_SFIXED5_NV component -> pixels (S10.5 fixed point).
inline float sfixed5ToFloat(int16_t v) { return static_cast<float>(v) / 32.0f; }

// Integer SAD search: index of candidate (dx,dy) in a (2r+1)^2 grid, row-major.
inline uint32_t candIndex(int dx, int dy, int r) {
  return static_cast<uint32_t>((dy + r) * (2 * r + 1) + (dx + r));
}

// Argmin + parabola refinement over a (2r+1)^2 SAD table (row-major, as the
// global-motion shader writes it). Returns the vector in level pixels.
inline Vec2 refineArgmin(const std::vector<float>& sad, int r) {
  int n = 2 * r + 1;
  int best = 0;
  for (int i = 1; i < n * n; ++i)
    if (sad[i] < sad[best]) best = i;
  int bx = best % n - r, by = best / n - r;
  float ox = 0, oy = 0;
  if (bx > -r && bx < r)
    ox = parabolaOffset(sad[candIndex(bx - 1, by, r)], sad[best], sad[candIndex(bx + 1, by, r)]);
  if (by > -r && by < r)
    oy = parabolaOffset(sad[candIndex(bx, by - 1, r)], sad[best], sad[candIndex(bx, by + 1, r)]);
  return {bx + ox, by + oy};
}

}  // namespace refrakt::motion
