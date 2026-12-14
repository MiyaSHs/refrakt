// SPDX-License-Identifier: MIT-0
// refrakt_ssgi: pure logic (no Vulkan) shared by the effect and unit tests:
// quality table, resolution rule, scene depth ratio, history caps, and a C++
// reference of the visibility-bitmask maths in shaders/ssgi_bitmask.glsl
// (docs/ssgi.md section 2). Re-derived from the SSILVB paper idea (Therrien et
// al. 2023) on top of the GTAO slice integral (Jimenez et al. 2016); no code
// from the CDRIN sample.
#pragma once

#include "ss_logic.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace refrakt::ss::ssgi {

// Extra push flags (ss_common.glsl uses bits 0..5).
inline constexpr uint32_t kFlagGi = 64u;          // GI variant / colour atlas live
inline constexpr uint32_t kFlagEngine = 128u;     // engine depth (no AI-depth heuristics)
inline constexpr uint32_t kFlagTemporal = 256u;   // jittered + temporal accumulation
inline constexpr uint32_t kFlagNormalChk = 512u;  // GI emitter normal check (High+)
inline constexpr uint32_t kFlagDepthConf = 1024u; // depth.2 bound
inline constexpr uint32_t kFlagGuard = 2048u;     // far-side silhouette guard in the march

// Resolution: 0 full, 1 half, 2 auto = half above 1080p (with GI: from 1080p
// on; full-res AO+GI at 1080p measured 3.5 ms). Governor < 0.99 forces half.
inline bool useHalfRes(int mode, Extent full, float governorFactor, bool gi = false)
{
    if (governorFactor < 0.99f) return true;
    if (mode == 1) return true;
    if (mode == 2) return gi ? full.h >= 1080 : full.h > 1080;
    return false;
}

struct Quality {
    int slices, steps;  // steps per side
    bool normalCheck;   // GI: emitter normal term
};
inline constexpr int kQualityAuto = 4;
// Auto: high up to 1440p, medium above; with GI at full res, medium (the GI
// march is ~2.5x the AO-only one).
inline int qualityLevel(int param, Extent full, bool gi = false, bool half = true)
{
    if (param == kQualityAuto) return (full.h > 1440 || (gi && !half)) ? 1 : 2;
    return std::clamp(param, 0, 3);
}
// Valid auto-ratio state (1x1 image): smoothed ratio in [2, 256]; anything
// else (never written, NaN, Inf, garbage) falls back. Mirrors ssgi_ratios().
inline bool ratioStateValid(float r) { return r >= 2.f && r <= 256.f; }
// docs/ssgi.md section 11: temporal (with motion) vs stable (no motion).
// Stable mode uses GTAO's own counts at Low..High (measured: the bitmask
// sample costs ~2x a GTAO horizon sample, and the design's 2x4 / 3x4 put
// AO-only at 4K over GTAO's cost; see docs/ssgi.md implementation notes).
inline Quality quality(int level, bool temporal)
{
    switch (std::clamp(level, 0, 3)) {
        case 0: return temporal ? Quality{1, 4, false} : Quality{1, 2, false};
        case 1: return temporal ? Quality{1, 6, false} : Quality{2, 2, false};
        case 2: return temporal ? Quality{2, 6, true} : Quality{3, 3, true};
        default: return temporal ? Quality{3, 8, true} : Quality{4, 4, true};
    }
}

// Scene far/near ratio from depth.2 G (= 1 / refraktd's estimate, which runs
// ~2x high: halved as fog_depth does). 0 / missing -> 40. User value > 0 wins.
inline constexpr float kDefaultRatio = 40.f;
inline float autoRatio(float g)
{
    if (!(g > 0.f)) return kDefaultRatio;
    return std::clamp(0.5f / g, 8.f, 60.f);
}
inline float depthRatio(float param, float g) { return param > 0.f ? std::max(param, 1.01f) : autoRatio(g); }
// Per-frame smoothing of the ratio (the provider's own alpha); reset on cuts.
inline float smoothRatio(float prev, float target, bool reset, float alpha = 0.1f)
{
    if (reset || !(prev >= 2.f)) return target;
    return prev + (target - prev) * alpha;
}

// History caps: params with motion; no motion = AO 4, GI 6.
struct Caps {
    float ao, gi;
};
inline Caps historyCaps(int historyAo, int historyGi, bool motion)
{
    if (!motion) return {4.f, 6.f};
    return {float(std::clamp(historyAo, 1, 32)), float(std::clamp(historyGi, 1, 64))};
}
// Accumulation step: new history length and blend factors for AO and GI.
struct Accum {
    float n, alphaAo, alphaGi;
};
inline Accum accumulate(float nPrev, float keep, Caps c)
{
    const float cap = std::max(c.ao, c.gi);
    const float n = std::min(nPrev * keep + 1.f, cap);
    return {n, std::max(1.f / n, 1.f / c.ao), std::max(1.f / n, 1.f / c.gi)};
}

// Spatial denoise: GI a-trous step for iteration i (0-based), doubled while the
// history is short (n < 4, disocclusion).
inline int atrousStep(int iteration, float historyLen) { return (1 << iteration) * (historyLen < 4.f ? 2 : 1); }

// ---- bitmask reference -----------------------------------------------------
inline constexpr int kSectors = 32;
inline constexpr float kPi = 3.14159265358979f;

// GTAO's per-side slice integral from 0 to h of cos(t - n)|sin t| dt (XeGTAO
// "iarc" form, the same for both signs of h).
inline float iarc(float h, float n) { return (std::cos(n) + 2.f * h * std::sin(n) - std::cos(2.f * h - n)) * 0.25f; }
// Signed antiderivative, monotonic over the hemisphere [n - pi/2, n + pi/2].
inline float cumulative(float h, float n) { return (h < 0.f ? -1.f : 1.f) * iarc(h, n); }
// Unoccluded slice weight (before projLen): integral over the whole hemisphere.
inline float sliceTotal(float n) { return std::cos(n) + n * std::sin(n); }
// Angle (from the view vector, signed towards the slice direction) -> sector
// coordinate in [0,1], uniform in the cosine-weighted slice measure, so every
// sector carries the same share of the slice's (projected) visibility.
inline float sectorCoord(float theta, float n)
{
    const float lo = n - 0.5f * kPi, hi = n + 0.5f * kPi;
    const float t = std::clamp(theta, lo, hi);
    const float f0 = cumulative(lo, n), f1 = cumulative(hi, n);
    return std::clamp((cumulative(t, n) - f0) / std::max(f1 - f0, 1e-6f), 0.f, 1.f);
}
// sectorCoord without trigonometry (what the shader march uses): angle with
// its cosine c and signed sine s.
inline float sectorCoordCS(float theta, float c, float s, float n)
{
    if (theta <= n - 0.5f * kPi) return 0.f;
    if (theta >= n + 0.5f * kPi) return 1.f;
    const float lo = n - 0.5f * kPi, hi = n + 0.5f * kPi;
    const float f0 = cumulative(lo, n), f1 = cumulative(hi, n);
    const float cos2 = 2.f * c * c - 1.f, sin2 = 2.f * s * c;
    const float ia = (std::cos(n) + 2.f * theta * std::sin(n) - (cos2 * std::cos(n) + sin2 * std::sin(n))) * 0.25f;
    const float f = s < 0.f ? -ia : ia;
    return std::clamp((f - f0) / std::max(f1 - f0, 1e-6f), 0.f, 1.f);
}
// Bits [s, e) set (0 <= s, e <= 32).
inline uint32_t rangeMask(int s, int e)
{
    s = std::clamp(s, 0, kSectors);
    e = std::clamp(e, 0, kSectors);
    if (e <= s) return 0u;
    const uint32_t hiBits = e >= 32 ? 0xffffffffu : ((1u << e) - 1u);
    const uint32_t loBits = s >= 32 ? 0xffffffffu : ((1u << s) - 1u);
    return hiBits & ~loBits;
}
// Occlusion of the angular interval [a, b] (a <= b) as sector bits (rounded ends).
inline uint32_t occluderBits(float a, float b, float n)
{
    const float x0 = sectorCoord(a, n), x1 = sectorCoord(b, n);
    return rangeMask(int(std::lround(x0 * kSectors)), int(std::lround(x1 * kSectors)));
}
inline int popcount(uint32_t m) { return std::popcount(m); }
// Slice visibility (before projLen) from a mask.
inline float maskVisibility(uint32_t mask, float n) { return sliceTotal(n) * (1.f - float(popcount(mask)) / kSectors); }
// GTAO horizon visibility for horizons h0 <= 0 <= h1 (clamped to the hemisphere).
inline float horizonVisibility(float h0, float h1, float n)
{
    h0 = std::clamp(h0, n - 0.5f * kPi, n + 0.5f * kPi);
    h1 = std::clamp(h1, n - 0.5f * kPi, n + 0.5f * kPi);
    return iarc(h0, n) + iarc(h1, n);
}

}  // namespace refrakt::ss::ssgi
