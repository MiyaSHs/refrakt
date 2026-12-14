// SPDX-License-Identifier: MIT-0
// effects/screenspace: pure logic (no Vulkan) shared by the effects and unit tests.
#pragma once

#include <algorithm>
#include <cstdint>

namespace refrakt::ss {

// Flags in the push block (shaders/ss_common.glsl SS_FLAG_*).
inline constexpr uint32_t kFlagReset = 1u;
inline constexpr uint32_t kFlagMotion = 2u;
inline constexpr uint32_t kFlagConf = 4u;
inline constexpr uint32_t kFlagHud = 8u;
inline constexpr uint32_t kFlagHdr = 16u;
inline constexpr uint32_t kFlagHalf = 32u;
inline constexpr uint32_t kFlagSmooth = 4096u;  // refrakt_gtao: prefilter reads the smoothed depth
inline constexpr uint32_t kFlagNormals = 8192u;  // refrakt_gtao main: tIn1 = "normals" provider (engine G-buffer)

struct Extent {
    uint32_t w = 0, h = 0;
    bool operator==(const Extent&) const = default;
};

// Resolution mode: 0 full, 1 half, 2 auto (half above 1440p). A governor
// factor < 1 forces half resolution.
inline bool useHalfRes(int mode, Extent full, float governorFactor)
{
    if (governorFactor < 0.99f) return true;
    if (mode == 1) return true;
    if (mode == 2) return full.h > 1440;
    return false;
}

inline Extent workExtent(Extent full, bool half)
{
    if (!half) return full;
    return {std::max(1u, (full.w + 1) / 2), std::max(1u, (full.h + 1) / 2)};
}

// Depth MIP atlas (shaders/gtao_atlas.glsl): MIP 0 at (0,0), MIPs 1..4 stacked
// in a column right of it.
inline constexpr int kDepthMips = 5;
inline Extent mipSize(Extent e, int k)
{
    const uint32_t d = 1u << k;
    return {std::max(1u, (e.w + d - 1) / d), std::max(1u, (e.h + d - 1) / d)};
}
inline Extent mipOrigin(Extent e, int k)
{
    if (k == 0) return {0, 0};
    uint32_t y = 0;
    for (int j = 1; j < k; ++j) y += mipSize(e, j).h;
    return {e.w, y};
}
inline Extent atlasExtent(Extent e)
{
    uint32_t h = e.h, col = 0;
    for (int k = 1; k < kDepthMips; ++k) col += mipSize(e, k).h;
    return {e.w + mipSize(e, 1).w, std::max(h, col)};
}

// refrakt_gtao depth smoothing (gtao_smooth.comp + prefilter): Gaussian sigma in
// output px. `param` is px at 1080p (scaled with the output height); -1 = auto:
// AI depth gets about two thirds of a model texel (518x294 model: 3.7 px at 1080p),
// which removes model facets and fp16 terraces; engine depth only a light
// dequantising pass.
inline constexpr float kGtaoSmoothAi = 2.5f, kGtaoSmoothEngine = 1.0f;
inline float depthSmoothPx(float param, bool engine, uint32_t fullH)
{
    const float s = param >= 0.f ? param : (engine ? kGtaoSmoothEngine : kGtaoSmoothAi);
    return s * float(fullH) / 1080.f;
}

// XeGTAO quality levels: (slices, steps per slice) for low/medium/high/ultra.
struct Quality {
    float slices, steps;
};
// Quality param 4 = auto: high (2) up to 1440p, medium (1) above (4K: the
// main pass at 2x2 instead of 3x3 samples keeps GTAO in a ~3 ms look budget).
inline constexpr int kGtaoQualityAuto = 4;
inline int gtaoQualityLevel(int param, Extent full)
{
    if (param == kGtaoQualityAuto) return full.h > 1440 ? 1 : 2;
    return std::clamp(param, 0, 3);
}
inline Quality gtaoQuality(int level)
{
    switch (std::clamp(level, 0, 3)) {
        case 0: return {1, 2};
        case 1: return {2, 2};
        case 2: return {3, 3};
        default: return {9, 3};
    }
}

// History validity across frames: reset on the first frame, after a gap in
// frame indices, when the history images changed (resize/recreate), on scene
// cuts, or when the effect was switched between modes.
class HistoryTracker {
public:
    struct Frame {
        uint64_t frameIndex;
        Extent extent;
        uint64_t imageGen;  // bumps when history images are (re)created
        bool sceneCut;
        bool enabled;       // temporal path active this frame
    };
    // Returns true if the history must be ignored this frame. `readIdx` = the
    // ping-pong slot holding last frame's history.
    bool begin(const Frame& f)
    {
        const bool reset = !valid_ || f.sceneCut || !f.enabled || !lastEnabled_ ||
                           f.frameIndex != last_.frameIndex + 1 || !(f.extent == last_.extent) ||
                           f.imageGen != last_.imageGen;
        readIdx_ = writeIdx_;
        writeIdx_ ^= 1;
        last_ = f;
        lastEnabled_ = f.enabled;
        valid_ = true;
        return reset;
    }
    int readIdx() const { return readIdx_; }
    int writeIdx() const { return writeIdx_; }
    void forceReset() { valid_ = false; }

private:
    Frame last_{};
    bool valid_ = false;
    bool lastEnabled_ = false;
    int readIdx_ = 1, writeIdx_ = 0;
};

// ---- AO halo guards (mirrors gtao_main.comp / xegtao.glsl / ssgi_main.glsl) ----
// Centre bias: XeGTAO's 0.08 % push towards the camera, or (estimated depth,
// noise > 0) a constant step `noise` in inverse depth (0..1 range of the
// frame, depth ratio `far`), whichever is larger.
inline float aoCentreZ(float z, float noise, float far)
{
    float zb = z * 0.9992f;
    if (noise > 0.f) {
        const float f = far > 1.001f ? far : 1.001f;
        const float b = 1.f / (1.f / z + noise * (1.f - 1.f / f));
        zb = b < zb ? b : zb;
    }
    return zb;
}
// Far-side silhouette: a sample nearer than the centre by more than the
// radius and relGap x z, seen within ~18 deg of the view ray.
inline bool aoSilhouette(float zCentre, float zSample, float effectRadius, float relGap, float cosToView)
{
    const float gap = effectRadius > relGap * zCentre ? effectRadius : relGap * zCentre;
    return (zCentre - zSample) > gap && cosToView > 0.95f;
}

}  // namespace refrakt::ss
