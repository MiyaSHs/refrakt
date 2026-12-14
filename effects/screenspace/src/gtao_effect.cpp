// SPDX-License-Identifier: MIT-0
// "refrakt_gtao": ground-truth ambient occlusion, a GLSL port of Intel's XeGTAO
// (MIT, third_party/xegtao) on refrakt's affine inverse depth.
// Passes: [edge-preserving depth smoothing] -> depth MIP atlas -> GTAO main
// (in-place edge-aware normals, noise rotating per frame) -> temporal
// accumulation of the raw AO (motion-reprojected when motion is live, zero
// motion otherwise) -> XeGTAO spatial denoise (0..3) -> depth-guided upsample
// + multi-bounce composite. docs/screenspace.md "AO quality".
#include "ss_logic.h"
#include "ss_passes.h"

#include <refrakt/effect.h>
#include <refrakt/log.h>
#include <refrakt/provider.h>

#include <algorithm>
#include <cmath>
#include <string>

#include "gtao_apply_spv.h"
#include "gtao_denoise_spv.h"
#include "gtao_main_spv.h"
#include "gtao_prefilter_spv.h"
#include "gtao_smooth_spv.h"
#include "gtao_temporal_spv.h"

namespace refrakt::ss {
namespace {

template <size_t N>
std::span<const uint32_t> words(const uint32_t (&a)[N])
{
    return {a, N};
}

bool usable(const ImageRef* r) { return r && r->image && r->view; }

class GtaoEffect final : public Effect {
public:
    GtaoEffect()
    {
        info_.name = "refrakt_gtao";
        info_.stage = Stage::Scene;
        info_.needs = {"depth", "hud_mask", "scene_cut"};
        // use_motion = 1 starts the motion provider for GTAO alone (costs the provider);
        // otherwise motion is used when another effect has it live
        info_.optionalNeeds = {{"motion", "use_motion"}, {"normals", "gbuffer"}};
        info_.before = {"fog_depth", "dof", "bloom", "bloom_lite"};
        info_.after = {"ssao"};
        info_.minScale = 0.5f;
        info_.importance = 35;
        info_.params = {
            {"intensity", ParamDesc::Float, 1.0f, 0.f, 2.f, "Intensity"},
            {"radius", ParamDesc::Float, 0.35f, 0.02f, 5.f, "Radius (x nearest distance)"},
            {"min_radius_px", ParamDesc::Float, 6.f, 0.f, 64.f, "Minimum radius (px)"},
            {"quality", ParamDesc::Int, 2.f, 0.f, 4.f, "Quality (low/med/high/ultra/auto: high, medium above 1440p)"},
            {"resolution", ParamDesc::Int, 2.f, 0.f, 2.f, "Resolution (full/half/auto)"},
            {"denoise", ParamDesc::Int, 2.f, 0.f, 3.f, "Denoise passes"},
            {"temporal", ParamDesc::Bool, 1.f, 0.f, 1.f, "Temporal accumulation (needs motion)"},
            {"history", ParamDesc::Int, 8.f, 1.f, 256.f, "History length with motion (frames)"},
            {"history_clamp", ParamDesc::Float, 1.5f, 0.f, 8.f,
             "History clamp (sigmas of the current 3x3; 0 = off, reference renders)"},
            {"use_motion", ParamDesc::Bool, 0.f, 0.f, 1.f, "Start motion vectors for AO (costs the motion provider)"},
            {"depth_smooth", ParamDesc::Float, -1.f, -1.f, 8.f,
             "Depth smoothing for normals/AO, px at 1080p (-1 auto: AI depth, engine depth)"},
            {"multibounce", ParamDesc::Bool, 1.f, 0.f, 1.f, "Multi-bounce (colour AO)"},
            {"falloff", ParamDesc::Float, 0.615f, 0.05f, 1.f, "Falloff range"},
            {"power", ParamDesc::Float, 2.2f, 0.5f, 5.f, "Final power"},
            {"thin_occluders", ParamDesc::Float, 0.f, 0.f, 0.7f, "Thin occluder compensation"},
            {"fov", ParamDesc::Float, 70.f, 30.f, 120.f, "Assumed vertical FOV"},
            {"depth_ratio", ParamDesc::Float, 40.f, 2.f, 1000.f, "Scene depth ratio far/near"},
            {"max_depth", ParamDesc::Float, 0.8f, 0.05f, 1.f, "Max depth (fraction of scene)"},
            {"sky_cutoff", ParamDesc::Float, 0.02f, 0.f, 0.2f, "Sky cutoff (inverse depth)"},
            {"respect_hud", ParamDesc::Bool, 1.f, 0.f, 1.f, "Skip HUD"},
            {"confidence", ParamDesc::Float, 1.f, 0.f, 1.f, "Fade AO where estimated depth is unsure"},
            {"edge_guard", ParamDesc::Float, -1.f, -1.f, 1.f,
             "Silhouette guard: no AO on the far side of depth jumps (-1 auto = 1)"},
            {"depth_noise", ParamDesc::Float, -1.f, -1.f, 0.2f,
             "Ignore relief below this inverse-depth step (-1 auto: AI 0.005, engine 0)"},
            {"depth_kind", ParamDesc::Int, 0.f, 0.f, 2.f, "Depth kind (auto/AI/engine)"},
            {"gbuffer", ParamDesc::Bool, 0.f, 0.f, 1.f, "Use the game's own normals (injector G-buffer; opt-in)"},
            {"debug", ParamDesc::Int, 0.f, 0.f, 1.f, "Debug view (1 = AO buffer)"},
        };
        for (const auto& p : info_.params) set(p.name, p.def);
        owner_ = "refrakt_gtao@" + std::to_string(reinterpret_cast<uintptr_t>(this));
    }

    const EffectInfo& info() const override { return info_; }

    bool init(FrameContext& ctx) override
    {
        if (!kit_.init(ctx, owner_, 10)) {
            log(Level::Error, "refrakt_gtao: descriptor setup failed");
            return false;
        }
        smooth_ = kit_.pipeline(ctx, words(rfx_gtao_smooth));
        prefilter_ = kit_.pipeline(ctx, words(rfx_gtao_prefilter));
        main_ = kit_.pipeline(ctx, words(rfx_gtao_main));
        denoise_ = kit_.pipeline(ctx, words(rfx_gtao_denoise));
        temporal_ = kit_.pipeline(ctx, words(rfx_gtao_temporal));
        apply_ = kit_.pipeline(ctx, words(rfx_gtao_apply));
        if (!smooth_ || !prefilter_ || !main_ || !denoise_ || !temporal_ || !apply_) {
            log(Level::Error, "refrakt_gtao: pipeline creation failed");
            return false;
        }
        hist_.forceReset();
        return true;
    }

    void setParam(std::string_view n, float v) override { set(n, v); }

    bool setScaleFactor(float f) override
    {
        factor_ = std::clamp(f, 0.25f, 1.f);
        return true;
    }

    void record(FrameContext& ctx) override
    {
        if (!main_ || ctx.color.format != VK_FORMAT_R16G16B16A16_SFLOAT) return;
        const ImageRef* depth = ctx.providers ? ctx.providers->image("depth") : nullptr;
        if (!usable(depth)) return;  // no depth: nothing to occlude
        kit_.beginFrame(ctx);
        const Extent full{ctx.color.extent.width, ctx.color.extent.height};
        const bool half = useHalfRes(resolution_, full, factor_);
        const Extent we = workExtent(full, half);
        const Extent ae = atlasExtent(we);
        const VkExtent2D w{we.w, we.h};

        ImageRef* atlas = kit_.image(ctx, "atlas", {ae.w, ae.h}, VK_FORMAT_R32_SFLOAT);
        ImageRef* ao[2] = {kit_.image(ctx, "ao0", w, VK_FORMAT_R16G16_SFLOAT),
                           kit_.image(ctx, "ao1", w, VK_FORMAT_R16G16_SFLOAT)};
        if (!atlas || !ao[0] || !ao[1]) return;

        const ImageRef* motion = ctx.providers->image("motion");
        const ImageRef* conf = ctx.providers->image("motion.2");
        const ImageRef* hud = ctx.providers->image("hud_mask");
        if (!usable(motion)) motion = conf = nullptr;
        if (!usable(conf)) conf = nullptr;
        if (!usable(hud)) hud = nullptr;
        // Temporal accumulation needs motion. Without it (tested on a panning clip with
        // still-pixel detection) a kept history ghosts on flat walls, and rotating
        // noise without accumulation flickers: fixed noise + spatial denoise instead.
        const bool temporal = temporal_on_ && motion;
        // estimated (AI) depth comes with depth.2 (uncertainty); engine depth has none
        const ImageRef* depthConf = ctx.providers->image("depth.2");
        if (!usable(depthConf)) depthConf = nullptr;
        const bool engine = depthKind_ == 2 || (depthKind_ == 0 && !depthConf);
        if (engine) depthConf = nullptr;

        Push pc{};
        pc.full[0] = float(full.w);
        pc.full[1] = float(full.h);
        pc.invFull[0] = 1.f / pc.full[0];
        pc.invFull[1] = 1.f / pc.full[1];
        pc.frame = uint32_t(ctx.frameIndex);
        pc.flags = (ctx.workingSpace == WorkingSpace::LinearScRGB ? kFlagHdr : 0u) | (half ? kFlagHalf : 0u) |
                   (motion ? kFlagMotion : 0u) | (conf ? kFlagConf : 0u) | (hud ? kFlagHud : 0u);
        auto setSize = [&](Extent e) {
            pc.size[0] = float(e.w);
            pc.size[1] = float(e.h);
            pc.invSize[0] = 1.f / pc.size[0];
            pc.invSize[1] = 1.f / pc.size[1];
        };
        auto groups = [](uint32_t v, uint32_t g) { return (v + g - 1) / g; };
        pc.p[20] = float(we.w);
        pc.p[21] = float(we.h);
        const float radiusMul = 1.457f;  // XE_GTAO_DEFAULT_RADIUS_MULTIPLIER

        // 0. edge-preserving depth smoothing (horizontal half; the prefilter does the vertical one)
        setSize(we);
        const float smoothPx = depthSmoothPx(depthSmooth_, engine, full.h) * (half ? 0.5f : 1.f);
        const ImageRef* zsrc = depth;
        if (smoothPx >= 0.3f) {
            ImageRef* zh = kit_.image(ctx, "zsmooth", w, VK_FORMAT_R32_SFLOAT);
            if (zh) {
                pc.p[0] = smoothPx;
                pc.p[1] = kSmoothTol;
                const ImageRef* outs[] = {zh};
                const Input ins[] = {{depth, true}};
                kit_.dispatch(ctx, smooth_, outs, ins, pc, groups(we.w, 8), groups(we.h, 8));
                zsrc = zh;
            }
        }
        // 1. depth MIP atlas
        Push fp = pc;
        if (zsrc != depth) fp.flags |= kFlagSmooth;
        fp.p[0] = depthRatio_;
        fp.p[1] = radius_;
        fp.p[2] = falloff_;
        fp.p[3] = radiusMul;
        fp.p[4] = smoothPx;
        fp.p[5] = kSmoothTol;
        {
            const ImageRef* outs[] = {atlas};
            const Input ins[] = {{zsrc, true}};
            kit_.dispatch(ctx, prefilter_, outs, ins, fp, groups(we.w, 16), groups(we.h, 16));
        }
        // history (ping-pong)
        ImageRef* h[2] = {nullptr, nullptr};
        bool haveHist = false, reset = true;
        if (temporal) {
            bool fresh0 = false, fresh1 = false;
            h[0] = kit_.image(ctx, "hist0", w, VK_FORMAT_R16G16B16A16_SFLOAT, &fresh0);
            h[1] = kit_.image(ctx, "hist1", w, VK_FORMAT_R16G16B16A16_SFLOAT, &fresh1);
            haveHist = h[0] && h[1];
            if (haveHist) {
                if (fresh0 || fresh1) ++histGen_;
                const bool cut = ctx.providers->scalar("scene_cut") >= 0.5f;
                reset = hist_.begin({ctx.frameIndex, we, histGen_, cut, true});
            }
        }
        if (!haveHist) hist_.forceReset();
        // 2. main pass
        const Quality q = gtaoQuality(gtaoQualityLevel(quality_, full));
        pc.p[0] = fov_;
        pc.p[1] = radius_;
        pc.p[2] = falloff_;
        pc.p[3] = radiusMul;
        pc.p[4] = power_;
        pc.p[5] = 2.0f;   // XE_GTAO_DEFAULT_SAMPLE_DISTRIBUTION_POWER
        pc.p[6] = thin_;
        pc.p[7] = 3.30f;  // XE_GTAO_DEFAULT_DEPTH_MIP_SAMPLING_OFFSET
        pc.p[8] = q.slices;
        pc.p[9] = q.steps;
        pc.p[10] = haveHist ? float(ctx.frameIndex % 64) : 0.f;
        pc.p[11] = minRadiusPx_ * (half ? 0.5f : 1.f);
        pc.p[12] = edgeGuard_ >= 0.f ? edgeGuard_ : (engine ? kEngineGuard : kAiGuard);
        pc.p[13] = kSilhouetteRelGap;
        pc.p[14] = depthNoise_ >= 0.f ? depthNoise_ : (engine ? 0.f : kAiDepthNoise);
        pc.p[15] = depthRatio_;
        int cur = 0;
        {
            // engine G-buffer normals (injector "normals" provider, docs/contracts.md); texels with A = 0
            // keep the depth-derived normal
            const ImageRef* nrm = gbuffer_ ? ctx.providers->image("normals") : nullptr;
            if (!usable(nrm)) nrm = nullptr;
            Push mp = pc;
            if (nrm) mp.flags |= kFlagNormals;
            const ImageRef* outs[] = {ao[cur]};
            const Input ins[] = {{atlas, false}, {nrm, false}};
            kit_.dispatch(ctx, main_, outs, ins, mp, groups(we.w, 8), groups(we.h, 8));
        }
        // 3. temporal accumulation of the raw AO (before the denoise: the history keeps the
        //    unfiltered signal, the denoiser cleans what is left)
        if (haveHist) {
            Push tp = pc;
            if (reset) tp.flags |= kFlagReset;
            tp.p[0] = float(history_);
            tp.p[1] = kHistDepthTol;
            tp.p[3] = historyClamp_ > 0.f ? historyClamp_ : 1e4f;
            const ImageRef* outs[] = {h[hist_.writeIdx()], ao[cur ^ 1]};
            const Input ins[] = {{ao[cur], false}, {h[hist_.readIdx()], false}, {atlas, false},
                                 {motion, true}, {conf, true}};
            kit_.dispatch(ctx, temporal_, outs, ins, tp, groups(we.w, 8), groups(we.h, 8));
            cur ^= 1;
        }
        // 4. denoise
        for (int i = 0; i < denoise_passes_; ++i) {
            pc.p[0] = (i == denoise_passes_ - 1) ? 1.2f : 1.2f / 5.f;
            const ImageRef* outs[] = {ao[cur ^ 1]};
            const Input ins[] = {{ao[cur], false}};
            kit_.dispatch(ctx, denoise_, outs, ins, pc, groups(we.w, 8), groups(we.h, 8));
            cur ^= 1;
        }
        const ImageRef* aoFinal = ao[cur];
        // 5. apply (full res)
        setSize(full);
        pc.p[0] = intensity_;
        pc.p[1] = depthRatio_;
        pc.p[2] = multibounce_ ? 1.f : 0.f;
        pc.p[3] = float(debug_);
        pc.p[4] = maxDepth_;
        pc.p[5] = skyCutoff_;
        pc.p[6] = respectHud_ ? 1.f : 0.f;
        pc.p[7] = float(we.w) / float(full.w);
        // "depth.2": the depth provider's uncertainty (estimated depth only; engine depth has none)
        pc.p[8] = confidence_;
        pc.p[9] = depthConf ? 1.f : 0.f;
        pc.p[10] = 1.25f * float(full.h) / 294.f;  // ~1.25 model texels (518x294 depth models)  // ~1.25 model texels (518x294 depth models)
        {
            const ImageRef* outs[] = {&ctx.color};
            const Input ins[] = {{aoFinal, false}, {atlas, false}, {depth, true}, {hud, true}, {depthConf, true}};
            kit_.dispatch(ctx, apply_, outs, ins, pc, groups(full.w, 8), groups(full.h, 8));
        }
        computeBarrier(ctx);
    }

private:
    void set(std::string_view n, float v)
    {
        if (n == "intensity") intensity_ = v;
        else if (n == "radius") radius_ = std::max(v, 0.001f);
        else if (n == "min_radius_px") minRadiusPx_ = std::max(v, 0.f);
        else if (n == "quality") quality_ = int(std::lround(v));
        else if (n == "resolution") resolution_ = int(std::lround(v));
        else if (n == "denoise") denoise_passes_ = std::clamp(int(std::lround(v)), 0, 3);
        else if (n == "temporal") temporal_on_ = v > 0.5f;
        else if (n == "history") history_ = std::clamp(int(std::lround(v)), 1, 256);
        else if (n == "history_clamp") historyClamp_ = std::max(v, 0.f);
        else if (n == "depth_smooth") depthSmooth_ = v < 0.f ? -1.f : std::min(v, 8.f);
        else if (n == "multibounce") multibounce_ = v > 0.5f;
        else if (n == "falloff") falloff_ = std::clamp(v, 0.05f, 1.f);
        else if (n == "power") power_ = v;
        else if (n == "thin_occluders") thin_ = v;
        else if (n == "fov") fov_ = v;
        else if (n == "depth_ratio") depthRatio_ = std::max(v, 1.01f);
        else if (n == "max_depth") maxDepth_ = v;
        else if (n == "confidence") confidence_ = std::clamp(v, 0.f, 1.f);
        else if (n == "sky_cutoff") skyCutoff_ = v;
        else if (n == "respect_hud") respectHud_ = v > 0.5f;
        else if (n == "edge_guard") edgeGuard_ = v < 0.f ? -1.f : std::min(v, 1.f);
        else if (n == "depth_noise") depthNoise_ = v < 0.f ? -1.f : std::min(v, 0.2f);
        else if (n == "depth_kind") depthKind_ = std::clamp(int(std::lround(v)), 0, 2);
        else if (n == "debug") debug_ = int(std::lround(v));
        else if (n == "gbuffer") gbuffer_ = v > 0.5f;
    }

    EffectInfo info_;
    std::string owner_;
    PassKit kit_;
    VkPipeline smooth_ = VK_NULL_HANDLE, prefilter_ = VK_NULL_HANDLE, main_ = VK_NULL_HANDLE, denoise_ = VK_NULL_HANDLE,
               temporal_ = VK_NULL_HANDLE, apply_ = VK_NULL_HANDLE;  // owned by ShaderCache
    HistoryTracker hist_;
    uint64_t histGen_ = 0;
    float factor_ = 1.f;
    float intensity_ = 1.f, radius_ = 0.35f, minRadiusPx_ = 6.f, falloff_ = 0.615f, power_ = 2.2f, thin_ = 0.f;
    float fov_ = 70.f, depthRatio_ = 40.f, maxDepth_ = 0.8f, skyCutoff_ = 0.02f, confidence_ = 1.f;
    float edgeGuard_ = -1.f, depthNoise_ = -1.f, depthSmooth_ = -1.f;
    float historyClamp_ = 1.5f;
    int history_ = 8;
    int depthKind_ = 0;
    // auto values (docs/screenspace.md "AO halos")
    static constexpr float kAiGuard = 1.f, kEngineGuard = 1.f, kSilhouetteRelGap = 0.15f, kAiDepthNoise = 0.005f;
    // temporal + smoothing constants (docs/screenspace.md "AO quality")
    static constexpr float kSmoothTol = 0.03f, kHistDepthTol = 0.04f;
    int quality_ = 2, resolution_ = 2, denoise_passes_ = 2, debug_ = 0;
    bool temporal_on_ = true, multibounce_ = true, respectHud_ = true, gbuffer_ = false;
};

const bool kRegistered = [] {
    registerEffect("refrakt_gtao", [] { return std::make_unique<GtaoEffect>(); });
    return true;
}();

}  // namespace
}  // namespace refrakt::ss
