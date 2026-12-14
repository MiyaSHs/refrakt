// SPDX-License-Identifier: MIT-0
// "refrakt_ssgi": combined ambient occlusion + short-range screen-space GI
// designed for refrakt's AI depth (depth.2 uncertainty, scene scale) and
// motion vectors (docs/ssgi.md). One visibility-bitmask march per slice yields
// AO and one bounce of this frame's lit colour.
// Passes: depth MIP atlas with packed depth uncertainty (ssgi_prefilter) ->
// prep (GI only: colour atlas) -> main (AO-only or AO+GI variant; in-place
// normals, writes normals/uncertainty/edges for the later passes) -> temporal (needs motion; skipped in stable
// mode) -> spatial denoise (0..3) -> full-res upsample + composite.
#include "ss_logic.h"
#include "ss_passes.h"
#include "ssgi_logic.h"

#include <refrakt/effect.h>
#include <refrakt/log.h>
#include <refrakt/provider.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <string>

#include "ssgi_apply_spv.h"
#include "ssgi_denoise_ao_spv.h"
#include "ssgi_denoise_spv.h"
#include "ssgi_main_ao_spv.h"
#include "ssgi_main_gi_spv.h"
#include "gtao_smooth_spv.h"
#include "ssgi_prefilter_spv.h"
#include "ssgi_prep_spv.h"
#include "ssgi_temporal_spv.h"

namespace refrakt::ss {
namespace {

template <size_t N>
std::span<const uint32_t> words(const uint32_t (&a)[N])
{
    return {a, N};
}

bool usable(const ImageRef* r) { return r && r->image && r->view; }

class SsgiEffect final : public Effect {
public:
    SsgiEffect()
    {
        info_.name = "refrakt_ssgi";
        info_.stage = Stage::Scene;
        info_.needs = {"depth", "hud_mask", "scene_cut"};
        // gi = 1 starts the motion provider (chain rebuilds when gi changes)
        info_.optionalNeeds = {{"motion", "gi"}};
        info_.before = {"fog_depth", "dof", "bloom", "bloom_lite"};
        info_.after = {"ssao"};
        info_.minScale = 0.5f;
        info_.importance = 35;
        info_.params = {
            {"intensity", ParamDesc::Float, 0.5f, 0.f, 2.f, "AO intensity"},
            {"radius", ParamDesc::Float, 0.35f, 0.02f, 5.f, "Radius (x nearest distance)"},
            {"min_radius_px", ParamDesc::Float, 4.f, 0.f, 64.f, "Minimum radius (px at 1080p)"},
            {"max_radius_px", ParamDesc::Float, 192.f, 16.f, 512.f, "Maximum radius (px at 1080p)"},
            {"quality", ParamDesc::Int, 4.f, 0.f, 4.f, "Quality (low/med/high/ultra/auto: high, medium above 1440p)"},
            {"resolution", ParamDesc::Int, 2.f, 0.f, 2.f, "Resolution (full/half/auto: half above 1080p)"},
            {"gi", ParamDesc::Bool, 0.f, 0.f, 1.f, "Indirect light (GI; starts motion vectors)"},
            {"gi_strength", ParamDesc::Float, 1.f, 0.f, 4.f, "GI strength"},
            {"gi_radius", ParamDesc::Float, 1.5f, 0.5f, 2.f, "GI radius (x radius)"},
            {"gi_albedo", ParamDesc::Float, 0.7f, 0.f, 1.f, "GI surface colour (0 = white receivers)"},
            {"gi_max", ParamDesc::Float, 0.5f, 0.f, 2.f, "GI cap (added light vs pixel brightness)"},
            {"gi_bounce", ParamDesc::Float, 0.f, 0.f, 1.f, "GI multi-bounce feedback"},
            {"thickness", ParamDesc::Float, -1.f, -1.f, 4.f, "Occluder thickness (x radius; 4 = GTAO-like; -1 auto)"},
            {"falloff", ParamDesc::Float, 0.6f, 0.f, 1.f, "Falloff range (relative to radius)"},
            {"power", ParamDesc::Float, 1.f, 0.5f, 3.f, "AO curve power"},
            {"multibounce", ParamDesc::Bool, 1.f, 0.f, 1.f, "Multi-bounce (colour AO)"},
            {"temporal", ParamDesc::Bool, 1.f, 0.f, 1.f, "Temporal accumulation (with motion)"},
            {"history_ao", ParamDesc::Int, 8.f, 1.f, 32.f, "AO history frames"},
            {"history_gi", ParamDesc::Int, 24.f, 1.f, 64.f, "GI history frames"},
            {"denoise", ParamDesc::Int, 2.f, 0.f, 3.f, "Denoise passes"},
            {"normal_smooth", ParamDesc::Float, -1.f, -1.f, 3.f, "Normal smoothing (px; -1 auto)"},
            {"depth_smooth", ParamDesc::Float, -1.f, -1.f, 8.f,
             "Depth smoothing for the march, px at 1080p (-1 auto: AI depth, engine depth)"},
            {"confidence", ParamDesc::Float, 1.f, 0.f, 1.f, "Fade where estimated depth is unsure"},
            {"occluder_confidence", ParamDesc::Float, 1.f, 0.f, 1.f, "Unsure depth samples occlude / emit less"},
            {"depth_ratio", ParamDesc::Float, 0.f, 0.f, 200.f, "Scene depth ratio far/near (0 = auto)"},
            {"depth_kind", ParamDesc::Int, 0.f, 0.f, 2.f, "Depth kind (auto/AI/engine)"},
            {"edge_guard", ParamDesc::Int, -1.f, -1.f, 1.f,
             "Silhouette guard: no AO on the far side of depth jumps (-1 auto = on)"},
            {"depth_noise", ParamDesc::Float, -1.f, -1.f, 0.2f,
             "Ignore relief below this inverse-depth step (-1 auto: AI 0.005, engine 0)"},
            {"fov", ParamDesc::Float, 70.f, 30.f, 120.f, "Assumed vertical FOV"},
            {"max_depth", ParamDesc::Float, 0.8f, 0.05f, 1.f, "Max depth (fraction of scene)"},
            {"sky_cutoff", ParamDesc::Float, 0.02f, 0.f, 0.2f, "Sky cutoff (inverse depth)"},
            {"edge_fade", ParamDesc::Float, 0.05f, 0.f, 0.2f, "GI screen-edge fade"},
            {"respect_hud", ParamDesc::Bool, 1.f, 0.f, 1.f, "Skip HUD"},
            {"debug", ParamDesc::Int, 0.f, 0.f, 10.f,
             "Debug (1 AO, 2 GI, 3 raw AO, 4 raw GI, 5 normals, 6 fade, 7 history, 8 albedo, 9/10 AO/GI no fades)"},
        };
        for (const auto& p : info_.params) set(p.name, p.def);
        owner_ = "refrakt_ssgi@" + std::to_string(reinterpret_cast<uintptr_t>(this));
    }

    const EffectInfo& info() const override { return info_; }

    bool init(FrameContext& ctx) override
    {
        if (!kit_.init(ctx, owner_, 9)) {
            log(Level::Error, "refrakt_ssgi: descriptor setup failed");
            return false;
        }
        smooth_ = kit_.pipeline(ctx, words(rfx_gtao_smooth));
        prefilter_ = kit_.pipeline(ctx, words(rfx_ssgi_prefilter));
        prep_ = kit_.pipeline(ctx, words(rfx_ssgi_prep));
        mainAo_ = kit_.pipeline(ctx, words(rfx_ssgi_main_ao));
        mainGi_ = kit_.pipeline(ctx, words(rfx_ssgi_main_gi));
        temporal_ = kit_.pipeline(ctx, words(rfx_ssgi_temporal));
        denoisePipe_ = kit_.pipeline(ctx, words(rfx_ssgi_denoise));
        denoiseAo_ = kit_.pipeline(ctx, words(rfx_ssgi_denoise_ao));
        apply_ = kit_.pipeline(ctx, words(rfx_ssgi_apply));
        if (!smooth_ || !prefilter_ || !prep_ || !mainAo_ || !mainGi_ || !temporal_ || !denoisePipe_ || !denoiseAo_ || !apply_) {
            log(Level::Error, "refrakt_ssgi: pipeline creation failed");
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

    std::vector<std::string> statusWarnings() const override
    {
        if (giNoMotion_.load(std::memory_order_relaxed))
            return {"refrakt_ssgi: GI without motion, reduced quality"};
        return {};
    }

    void record(FrameContext& ctx) override
    {
        if (!mainAo_ || ctx.color.format != VK_FORMAT_R16G16B16A16_SFLOAT) return;
        const ImageRef* depth = ctx.providers ? ctx.providers->image("depth") : nullptr;
        if (!usable(depth)) return;
        kit_.beginFrame(ctx);
        const Extent full{ctx.color.extent.width, ctx.color.extent.height};
        const bool half = ssgi::useHalfRes(resolution_, full, factor_, gi_);
        const Extent we = workExtent(full, half);
        const Extent ae = atlasExtent(we);
        const VkExtent2D w{we.w, we.h};
        const float scale = half ? 0.5f : 1.f;

        const ImageRef* motion = ctx.providers->image("motion");
        const ImageRef* conf = ctx.providers->image("motion.2");
        const ImageRef* hud = ctx.providers->image("hud_mask");
        const ImageRef* depthConf = ctx.providers->image("depth.2");
        if (!usable(motion)) motion = conf = nullptr;
        if (!usable(conf)) conf = nullptr;
        if (!usable(hud)) hud = nullptr;
        if (!usable(depthConf)) depthConf = nullptr;
        const bool temporal = temporalOn_ && motion;
        giNoMotion_.store(gi_ && !motion, std::memory_order_relaxed);
        // engine depth: no depth.2 (auto) or forced
        const bool engine = depthKind_ == 2 || (depthKind_ == 0 && !depthConf);
        if (engine) depthConf = nullptr;  // engine depth has no uncertainty

        ImageRef* zatlas = kit_.image(ctx, "zatlas", {ae.w, ae.h}, VK_FORMAT_R32_SFLOAT);
        ImageRef* ngu = kit_.image(ctx, "ngu", w, VK_FORMAT_R8G8B8A8_UNORM);
        // AO-only keeps raw / denoise ping-pong in one R16F channel (AO in .r;
        // ssgi_ao() in the shaders); AO+GI uses RGBA16F (gi.rgb, ao)
        const VkFormat rawFmt = gi_ ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R16_SFLOAT;
        ImageRef* raw = kit_.image(ctx, gi_ ? "raw" : "raw_ao", w, rawFmt);
        bool sf0 = false, sf1 = false;
        ImageRef* state[2] = {kit_.image(ctx, "state0", {1, 1}, VK_FORMAT_R16G16B16A16_SFLOAT, &sf0),
                              kit_.image(ctx, "state1", {1, 1}, VK_FORMAT_R16G16B16A16_SFLOAT, &sf1)};
        const int iterWant = denoise_;
        ImageRef* pp[2] = {nullptr, nullptr};
        if (iterWant > 0 || gi_) {
            pp[0] = kit_.image(ctx, gi_ ? "ping" : "ping_ao", w, rawFmt);
            pp[1] = kit_.image(ctx, gi_ ? "pong" : "pong_ao", w, rawFmt);
            if (!pp[0] || !pp[1]) return;
        }
        // AO-only binds nothing here (prep is skipped; the other passes read colour only with GI)
        ImageRef* catlas = gi_ ? kit_.image(ctx, "catlas", {ae.w, ae.h}, VK_FORMAT_R16G16B16A16_SFLOAT) : nullptr;
        if (!zatlas || !ngu || !raw || !state[0] || !state[1] || (gi_ && !catlas)) return;
        // The two 1x1 ratio states alternate per recorded frame (own index, not
        // frameIndex: a skipped frame would otherwise read the never-written one)
        if (sf0 || sf1 || ctx.frameIndex != lastRecord_ + 1) stateValid_ = false;
        lastRecord_ = ctx.frameIndex;
        stateCur_ ^= 1;
        const bool cut = ctx.providers->scalar("scene_cut") >= 0.5f;
        const int sCur = stateCur_, sPrev = sCur ^ 1;
        const bool stateReset = !stateValid_ || cut;
        // first frame: the previous state is garbage -> shaders use the fallback
        const bool autoRatio = depthRatio_ <= 0.f && stateValid_;

        // history images (also the GI bounce source); allocated before the
        // quality choice so a failed allocation falls back to the stable setup
        bool fresh[4] = {};
        ImageRef* hist[2] = {nullptr, nullptr};
        ImageRef* meta[2] = {nullptr, nullptr};
        bool reset = true;
        if (temporal) {
            hist[0] = kit_.image(ctx, "hist0", w, VK_FORMAT_R16G16B16A16_SFLOAT, &fresh[0]);
            hist[1] = kit_.image(ctx, "hist1", w, VK_FORMAT_R16G16B16A16_SFLOAT, &fresh[1]);
            meta[0] = kit_.image(ctx, "meta0", w, VK_FORMAT_R16G16_SFLOAT, &fresh[2]);
            meta[1] = kit_.image(ctx, "meta1", w, VK_FORMAT_R16G16_SFLOAT, &fresh[3]);
        }
        const bool haveHist = temporal && hist[0] && hist[1] && meta[0] && meta[1];
        if (haveHist) {
            // gi on/off changes the history layout (gi.rgb, ao) <-> (ao, 0, 0, ao)
            if (fresh[0] || fresh[1] || fresh[2] || fresh[3] || gi_ != histGi_) ++histGen_;
            histGi_ = gi_;
            reset = hist_.begin({ctx.frameIndex, we, histGen_, cut, true});
        } else {
            hist_.forceReset();
        }

        Push pc{};
        pc.full[0] = float(full.w);
        pc.full[1] = float(full.h);
        pc.invFull[0] = 1.f / pc.full[0];
        pc.invFull[1] = 1.f / pc.full[1];
        pc.frame = uint32_t(ctx.frameIndex);
        const int level = ssgi::qualityLevel(quality_, full, gi_, half);
        const ssgi::Quality q = ssgi::quality(level, haveHist);
        pc.flags = (ctx.workingSpace == WorkingSpace::LinearScRGB ? kFlagHdr : 0u) | (half ? kFlagHalf : 0u) |
                   (motion ? kFlagMotion : 0u) | (conf ? kFlagConf : 0u) | (hud ? kFlagHud : 0u) |
                   (gi_ ? ssgi::kFlagGi : 0u) | (engine ? ssgi::kFlagEngine : 0u) |
                   (haveHist ? ssgi::kFlagTemporal : 0u) | (q.normalCheck ? ssgi::kFlagNormalChk : 0u) |
                   (depthConf ? ssgi::kFlagDepthConf : 0u) |
                   (edgeGuard_ != 0 ? ssgi::kFlagGuard : 0u);
        auto setSize = [&](Extent e) {
            pc.size[0] = float(e.w);
            pc.size[1] = float(e.h);
            pc.invSize[0] = 1.f / pc.size[0];
            pc.invSize[1] = 1.f / pc.size[1];
        };
        auto groups = [](uint32_t v, uint32_t g) { return (v + g - 1) / g; };
        auto clearP = [&] {
            for (int i = 0; i < 18; ++i) pc.p[i] = 0.f;
        };
        pc.p[18] = autoRatio ? 1.f : 0.f;
        pc.p[19] = depthRatio_ > 0.f ? std::max(depthRatio_, 1.01f) : ssgi::kDefaultRatio;
        pc.p[20] = float(we.w);
        pc.p[21] = float(we.h);
        const float radiusMul = 1.457f;  // XE_GTAO_DEFAULT_RADIUS_MULTIPLIER

        // 1. depth MIP atlas (view z with the smoothed ratio of the last frame)
        setSize(we);
        pc.p[1] = radius_;
        pc.p[2] = falloff_;
        pc.p[3] = radiusMul;
        pc.p[4] = (respectHud_ && hud) ? 1.f : 0.f;  // HUD texels: no occlusion, no light
        {
            // edge-preserving depth smoothing (gtao_smooth.comp horizontal, prefilter vertical):
            // facets and fp16 terraces of AI depth otherwise become speckle / stair steps
            const float smoothPx = depthSmoothPx(depthSmooth_, engine, full.h) * scale;
            const ImageRef* zh = nullptr;
            if (smoothPx >= 0.3f) {
                ImageRef* zs = kit_.image(ctx, "zsmooth", w, VK_FORMAT_R32_SFLOAT);
                if (zs) {
                    Push sp = pc;
                    sp.p[0] = smoothPx;
                    sp.p[1] = kSmoothTol;
                    const ImageRef* outs[] = {zs};
                    const Input ins[] = {{depth, false}};
                    kit_.dispatch(ctx, smooth_, outs, ins, sp, groups(we.w, 8), groups(we.h, 8));
                    zh = zs;
                }
            }
            Push fp = pc;
            if (zh) fp.flags |= kFlagSmooth;
            fp.p[5] = smoothPx;
            fp.p[6] = kSmoothTol;
            const ImageRef* outs[] = {zatlas};
            const Input ins[] = {{depth, false}, {state[sPrev], false}, {depthConf, false}, {hud, true}, {zh, false}};
            kit_.dispatch(ctx, prefilter_, outs, ins, fp, groups(we.w, 16), groups(we.h, 16));
        }
        // 2. prep: GI colour atlas (AO-only reads no colour at all)
        if (gi_) {
            clearP();
            pc.p[3] = half ? 2.f : 1.f;
            pc.p[4] = (respectHud_ && hud) ? 1.f : 0.f;
            const ImageRef* outs[] = {catlas, &ctx.color};
            const Input ins[] = {{hud, true}};
            kit_.dispatch(ctx, prep_, outs, ins, pc, groups(we.w, 8), groups(we.h, 8));
        }


        // 3. main march
        clearP();
        pc.p[0] = fov_;
        pc.p[1] = radius_;
        pc.p[2] = falloff_;
        pc.p[3] = radiusMul;
        pc.p[4] = 2.0f;  // sample distribution power (XeGTAO)
        // thickness -1 = auto: AI depth 0.5 (unsure, bumpy depth: thin occluders),
        // engine depth kEngineThickness (dense real geometry keeps its contact AO).
        pc.p[5] = thickness_ >= 0.f ? thickness_ : (engine ? kEngineThickness : 0.5f);
        // centre bias in inverse-depth units (the MIP sampling offset is the shader's constant 3.30)
        pc.p[6] = depthNoise_ >= 0.f ? depthNoise_ : (engine ? 0.f : kAiDepthNoise);
        pc.p[7] = float(q.slices);
        pc.p[8] = float(q.steps);
        pc.p[9] = haveHist ? float(ctx.frameIndex % 64) : 0.f;
        // min / max screen radius are px at 1080p, scaled with the output height,
        // so the AO covers the same share of the screen at 1080p and 4K (in raw
        // px, 4K AO was half as strong: the 192 px cap halves in screen terms)
        const float resK = float(full.h) / 1080.f;
        pc.p[10] = minRadiusPx_ * scale * resK;
        pc.p[11] = maxRadiusPx_ * scale * resK;
        pc.p[12] = giRadius_;
        pc.p[13] = occConf_;
        pc.p[14] = (haveHist && !reset) ? giBounce_ : 0.f;
        pc.p[15] = edgeFade_;
        pc.p[16] = skyCutoff_;
        pc.p[17] = normalSmooth_ >= 0.f ? normalSmooth_ : (engine ? 0.5f : 1.5f);
        {
            const ImageRef* outs[] = {raw, ngu};
            // motion (tIn1) reprojects the GI bounce lookup into last frame's history
            const Input ins[] = {{zatlas, false}, {haveHist ? motion : nullptr, true}, {catlas, true},
                                 {state[sPrev], false}, {haveHist ? hist[hist_.readIdx()] : nullptr, true}};
            kit_.dispatch(ctx, gi_ ? mainGi_ : mainAo_, outs, ins, pc, groups(we.w, 8), groups(we.h, 8));
        }
        const ImageRef* cur = raw;
        float cap = 1.f;
        // 4. temporal
        if (haveHist) {
            const ssgi::Caps caps = ssgi::historyCaps(historyAo_, historyGi_, true);
            cap = std::max(caps.ao, caps.gi);
            Push tp = pc;
            for (int i = 0; i < 18; ++i) tp.p[i] = 0.f;
            if (reset) tp.flags |= kFlagReset;
            tp.p[0] = caps.ao;
            tp.p[1] = caps.gi;
            const ImageRef* outs[] = {hist[hist_.writeIdx()], meta[hist_.writeIdx()]};
            const Input ins[] = {{raw, false},    {hist[hist_.readIdx()], false}, {meta[hist_.readIdx()], false},
                                 {motion, true},  {conf, true},                   {zatlas, false},
                                 {ngu, false},    {state[sPrev], false}};
            kit_.dispatch(ctx, temporal_, outs, ins, tp, groups(we.w, 8), groups(we.h, 8));
            cur = hist[hist_.writeIdx()];
        }
        // 5. denoise: with temporal AO gets the first iteration only; stable
        // mode filters AO every iteration and GI at least 3 times
        int iters = iterWant;
        if (haveHist && !gi_) iters = std::min(iters, 1);
        if (!haveHist && gi_) iters = std::max(iters, 3);
        if (!pp[0]) iters = 0;
        for (int i = 0; i < iters; ++i) {
            clearP();
            pc.p[0] = float(i);
            pc.p[1] = haveHist ? 1.f : 0.f;
            pc.p[2] = haveHist ? 0.f : 1.f;
            ImageRef* out = pp[i & 1];
            const ImageRef* outs[] = {out};
            const Input ins[] = {{cur, false}, {ngu, false}, {zatlas, false}, {catlas, false},
                                 {haveHist ? meta[hist_.writeIdx()] : nullptr, false}};
            kit_.dispatch(ctx, gi_ ? denoisePipe_ : denoiseAo_, outs, ins, pc, groups(we.w, 8), groups(we.h, 8));
            cur = out;
        }
        // 6. apply (full res)
        const ImageRef* applyIn = cur;
        if (debug_ == 3 || debug_ == 4) applyIn = raw;
        if (debug_ == 7) applyIn = haveHist ? meta[hist_.writeIdx()] : nullptr;
        setSize(full);
        clearP();
        pc.p[0] = intensity_;
        pc.p[1] = power_;
        pc.p[2] = multibounce_ ? 1.f : 0.f;
        pc.p[3] = float(debug_);
        pc.p[4] = maxDepth_;
        pc.p[5] = skyCutoff_;
        pc.p[6] = respectHud_ ? 1.f : 0.f;
        pc.p[7] = engine ? 0.f : confidence_;
        pc.p[8] = giStrength_;
        pc.p[9] = giAlbedo_;
        pc.p[10] = giMax_;
        pc.p[11] = edgeFade_;
        pc.p[12] = cap;
        pc.p[13] = stateReset ? 1.f : 0.f;
        {
            const ImageRef* outs[] = {&ctx.color, state[sCur]};
            const Input ins[] = {{applyIn, false}, {zatlas, false}, {depth, true}, {hud, true},
                                 {depthConf, true}, {catlas, true}, {ngu, false}, {state[sPrev], false}};
            kit_.dispatch(ctx, apply_, outs, ins, pc, groups(full.w, 8), groups(full.h, 8));
        }
        stateValid_ = true;
        computeBarrier(ctx);
    }

private:
    void set(std::string_view n, float v)
    {
        if (n == "intensity") intensity_ = std::clamp(v, 0.f, 2.f);
        else if (n == "radius") radius_ = std::max(v, 0.001f);
        else if (n == "min_radius_px") minRadiusPx_ = std::max(v, 0.f);
        else if (n == "max_radius_px") maxRadiusPx_ = std::max(v, 1.f);
        else if (n == "quality") quality_ = std::clamp(int(std::lround(v)), 0, 4);
        else if (n == "resolution") resolution_ = std::clamp(int(std::lround(v)), 0, 2);
        else if (n == "gi") gi_ = v != 0.f;  // same test as the motion gate (optionalNeeds)
        else if (n == "gi_strength") giStrength_ = std::max(v, 0.f);
        else if (n == "gi_radius") giRadius_ = std::clamp(v, 0.5f, 2.f);
        else if (n == "gi_albedo") giAlbedo_ = std::clamp(v, 0.f, 1.f);
        else if (n == "gi_max") giMax_ = std::max(v, 0.f);
        else if (n == "gi_bounce") giBounce_ = std::clamp(v, 0.f, 1.f);
        else if (n == "thickness") thickness_ = v < 0.f ? -1.f : std::min(v, 4.f);
        else if (n == "falloff") falloff_ = std::clamp(v, 0.01f, 1.f);
        else if (n == "power") power_ = std::clamp(v, 0.5f, 3.f);
        else if (n == "multibounce") multibounce_ = v > 0.5f;
        else if (n == "temporal") temporalOn_ = v > 0.5f;
        else if (n == "history_ao") historyAo_ = std::clamp(int(std::lround(v)), 1, 32);
        else if (n == "history_gi") historyGi_ = std::clamp(int(std::lround(v)), 1, 64);
        else if (n == "denoise") denoise_ = std::clamp(int(std::lround(v)), 0, 3);
        else if (n == "normal_smooth") normalSmooth_ = v;
        else if (n == "depth_smooth") depthSmooth_ = v < 0.f ? -1.f : std::min(v, 8.f);
        else if (n == "confidence") confidence_ = std::clamp(v, 0.f, 1.f);
        else if (n == "occluder_confidence") occConf_ = std::clamp(v, 0.f, 1.f);
        else if (n == "depth_ratio") depthRatio_ = std::max(v, 0.f);
        else if (n == "depth_kind") depthKind_ = std::clamp(int(std::lround(v)), 0, 2);
        else if (n == "fov") fov_ = std::clamp(v, 30.f, 120.f);
        else if (n == "max_depth") maxDepth_ = std::clamp(v, 0.05f, 1.f);
        else if (n == "sky_cutoff") skyCutoff_ = std::clamp(v, 0.f, 0.2f);
        else if (n == "edge_fade") edgeFade_ = std::clamp(v, 0.f, 0.2f);
        else if (n == "respect_hud") respectHud_ = v > 0.5f;
        else if (n == "edge_guard") edgeGuard_ = std::clamp(int(std::lround(v)), -1, 1);
        else if (n == "depth_noise") depthNoise_ = v < 0.f ? -1.f : std::min(v, 0.2f);
        else if (n == "debug") debug_ = std::clamp(int(std::lround(v)), 0, 10);
    }

    EffectInfo info_;
    std::string owner_;
    PassKit kit_;
    VkPipeline smooth_ = VK_NULL_HANDLE, prefilter_ = VK_NULL_HANDLE, prep_ = VK_NULL_HANDLE, mainAo_ = VK_NULL_HANDLE,
               mainGi_ = VK_NULL_HANDLE, temporal_ = VK_NULL_HANDLE, denoisePipe_ = VK_NULL_HANDLE,
               denoiseAo_ = VK_NULL_HANDLE,
               apply_ = VK_NULL_HANDLE;  // owned by ShaderCache
    HistoryTracker hist_;
    uint64_t histGen_ = 0;
    bool histGi_ = false;
    bool stateValid_ = false;
    std::atomic<bool> giNoMotion_{false};
    float factor_ = 1.f;
    float intensity_ = 0.5f, radius_ = 0.35f, minRadiusPx_ = 4.f, maxRadiusPx_ = 192.f;
    float giStrength_ = 1.f, giRadius_ = 1.5f, giAlbedo_ = 0.7f, giMax_ = 0.5f, giBounce_ = 0.f;
    static constexpr float kEngineThickness = 0.35f;
    static constexpr float kAiDepthNoise = 0.005f;
    int edgeGuard_ = -1;
    float depthNoise_ = -1.f;
    uint64_t lastRecord_ = ~0ull - 1;
    int stateCur_ = 0;
    float thickness_ = -1.f, falloff_ = 0.6f, power_ = 1.f, normalSmooth_ = -1.f, depthSmooth_ = -1.f;
    static constexpr float kSmoothTol = 0.03f;  // as refrakt_gtao
    float confidence_ = 1.f, occConf_ = 1.f, depthRatio_ = 0.f;
    float fov_ = 70.f, maxDepth_ = 0.8f, skyCutoff_ = 0.02f, edgeFade_ = 0.05f;
    int quality_ = 4, resolution_ = 2, historyAo_ = 8, historyGi_ = 24, denoise_ = 2, depthKind_ = 0, debug_ = 0;
    bool gi_ = false, multibounce_ = true, temporalOn_ = true, respectHud_ = true;
};

const bool kRegistered = [] {
    registerEffect("refrakt_ssgi", [] { return std::make_unique<SsgiEffect>(); });
    return true;
}();

}  // namespace
}  // namespace refrakt::ss
