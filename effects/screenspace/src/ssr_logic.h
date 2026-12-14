// SPDX-License-Identifier: MIT-0
// refrakt_ssr: pure logic (no Vulkan) shared by the effect and unit tests:
// the synthetic camera handed to AMD FidelityFX SSSR (a post-process has no
// camera matrices), the SDK's per-frame resource ping-pong (ffx_sssr.cpp +
// ffx_denoiser.cpp sssrDispatch / denoiserDispatchReflections, mirrored here so
// it can be tested), trace sizes and the auto parameter rules.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace refrakt::ss::ssr {

// ---- camera -------------------------------------------------------------------
// View space: x right, y up, z forward (positive distance), the same as
// ss_view.glsl. Depth provider value `invd` (affine inverse depth, 1 = nearest
// thing in view, 0 = far) is used directly as SSSR's *inverted* device depth:
// with an assumed far/near ratio `far` and near = 1,
//   invd = A + B / z,  B = 1 / (1 - 1/far),  A = -B / far
// which is exactly a reversed-Z perspective projection (z = 1 -> 1, z = far -> 0).
// Matrices are column-major (GLSL mat4, FFX_MATRIX_MULTIPLY(m, v) = m * v).
using Mat4 = std::array<float, 16>;
inline float& at(Mat4& m, int row, int col) { return m[col * 4 + row]; }
inline float at(const Mat4& m, int row, int col) { return m[col * 4 + row]; }

struct Camera {
    float tx = 1.f, ty = 1.f;  // tan of the half FOV, x and y
    float a = 0.f, b = 1.f;    // device depth = a + b / z
};
inline Camera camera(float vfovDeg, float aspect, float far)
{
    Camera c;
    const float f = std::max(far, 1.01f);
    c.ty = std::tan(std::clamp(vfovDeg, 20.f, 140.f) * 0.5f * 3.14159265f / 180.f);
    c.tx = c.ty * std::max(aspect, 0.1f);
    c.b = 1.f / (1.f - 1.f / f);
    c.a = -c.b / f;
    return c;
}
inline Mat4 identity()
{
    Mat4 m{};
    m[0] = m[5] = m[10] = m[15] = 1.f;
    return m;
}
// clip = (x / tx, y / ty, a z + b, z): ndc.z = a + b / z
inline Mat4 projection(const Camera& c)
{
    Mat4 m{};
    at(m, 0, 0) = 1.f / c.tx;
    at(m, 1, 1) = 1.f / c.ty;
    at(m, 2, 2) = c.a;
    at(m, 2, 3) = c.b;
    at(m, 3, 2) = 1.f;
    return m;
}
inline Mat4 invProjection(const Camera& c)
{
    Mat4 m{};
    at(m, 0, 0) = c.tx;
    at(m, 1, 1) = c.ty;
    at(m, 2, 3) = 1.f;
    at(m, 3, 2) = 1.f / c.b;
    at(m, 3, 3) = -c.a / c.b;
    return m;
}
struct Vec4 {
    float x, y, z, w;
};
inline Vec4 mul(const Mat4& m, Vec4 v)
{
    const float in[4] = {v.x, v.y, v.z, v.w};
    float o[4];
    for (int r = 0; r < 4; ++r) o[r] = at(m, r, 0) * in[0] + at(m, r, 1) * in[1] + at(m, r, 2) * in[2] + at(m, r, 3) * in[3];
    return {o[0], o[1], o[2], o[3]};
}

// ---- SDK ping-pong (mirrors sssrDispatch + denoiserDispatchReflections) -------
// Two radiance images R[0..1], two variance images V[0..1], two sample-count and
// two average-radiance images. Indices into those pairs for frame `f`.
struct PingPong {
    int raw;        // SSSR RADIANCE: classify/intersect output = denoiser "A"; final output after resolve
    int history;    // SSSR RADIANCE_HISTORY = last frame's final = denoiser "B" (prefilter output)
    int varRepro;   // variance written by reproject (SDK varianceA of SSSR = denoiser VARIANCE_0)
    int varHist;    // variance read by classify / reproject (last frame's final variance)
    int countRead;  // sample count srv (last frame's)
    int countWrite; // sample count uav (this frame's, written by reproject)
    int avgRead;    // average radiance srv
    int avgWrite;   // average radiance uav (written by reproject)
};
inline PingPong pingPong(uint32_t f)
{
    const bool odd = (f & 1u) != 0;
    PingPong p;
    p.raw = odd ? 0 : 1;
    p.history = odd ? 1 : 0;
    p.varRepro = odd ? 0 : 1;
    p.varHist = odd ? 1 : 0;
    p.countRead = odd ? 1 : 0;
    p.countWrite = odd ? 0 : 1;
    p.avgRead = odd ? 1 : 0;
    p.avgWrite = odd ? 0 : 1;
    return p;
}

// ---- sizes ----------------------------------------------------------------------
struct Size {
    uint32_t w = 0, h = 0;
};
// resolution param: 0 full, 1 half (default; the trace runs at half res and
// ssr_apply upsamples depth-aware). The governor (factor < 0.99) forces half.
inline Size traceSize(uint32_t fullW, uint32_t fullH, int resolution, float governorFactor)
{
    const bool half = resolution != 0 || governorFactor < 0.99f;
    if (!half) return {std::max(fullW, 1u), std::max(fullH, 1u)};
    return {std::max((fullW + 1) / 2, 1u), std::max((fullH + 1) / 2, 1u)};
}
// Depth hierarchy: SSSR traverses mips 0..6 (FFX_SSSR_DEPTH_HIERARCHY_MAX_MIP).
inline uint32_t fullMipCount(uint32_t w, uint32_t h)
{
    uint32_t m = std::max(w, h), n = 1;
    while (m > 1) {
        m >>= 1;
        ++n;
    }
    return n;
}
inline uint32_t hierarchyMips(uint32_t w, uint32_t h) { return std::min(7u, fullMipCount(w, h)); }
inline uint32_t groups(uint32_t v, uint32_t g) { return (v + g - 1) / g; }

// ---- parameters ---------------------------------------------------------------------
// Scene far/near ratio: the camera is built on the CPU, so depth.2 G (the
// provider's estimate, GPU-only) is not used; 0 = the depth effects' fallback 40.
inline float sceneRatio(float param) { return param > 0.f ? std::max(param, 1.5f) : 40.f; }
// SSSR depthBufferThickness in view units (z = 1 is the nearest thing in view);
// -1 = auto: AI depth is smooth across silhouettes and needs more slack.
inline float thickness(float param, bool engine) { return param >= 0.f ? param : (engine ? 0.15f : 0.4f); }
// Normal baseline in full-res px (depth-derived normals); -1 = auto.
inline float normalPx(float param, bool engine) { return param >= 0.f ? std::max(param, 1.f) : (engine ? 1.f : 3.f); }
// Silhouette guard: -1 auto = on for AI depth only (engine depth has exact edges).
inline bool guardOn(int param, bool engine) { return param > 0 || (param < 0 && !engine); }
// Max traversal steps: quality 0..3 (low..ultra), 4 = auto (high, medium above 1440p).
inline uint32_t maxSteps(int quality, uint32_t fullH)
{
    int q = quality;
    if (q >= 4 || q < 0) q = fullH > 1440 ? 1 : 2;
    static constexpr uint32_t kSteps[4] = {32, 48, 64, 128};
    return kSteps[std::clamp(q, 0, 3)];
}

// Schlick Fresnel (what ssr_apply.comp computes).
inline float fresnel(float f0, float nDotV)
{
    const float c = 1.f - std::clamp(nDotV, 0.f, 1.f);
    return f0 + (1.f - f0) * c * c * c * c * c;
}

}  // namespace refrakt::ss::ssr
