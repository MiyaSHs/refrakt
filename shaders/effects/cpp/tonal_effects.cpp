// SPDX-License-Identifier: MIT-0
// Native dynamic-range effects (own implementation, FinalLook, compute only, so
// they run on compute-only queues: post mode / gamescope hook):
//  * "auto_exposure": temporal eye adaptation. A one-workgroup metering pass
//    averages centre-weighted log2 luminance into a persistent 1x1 state that
//    follows the scene with separate time constants; an apply pass scales the
//    frame towards a target key without clipping anything new.
//  * "local_tonemap": local tone mapping. An edge-aware base layer of log2
//    luminance (small pyramid, joint-bilateral upsampling, so no halos around
//    sharp brightness edges) is compressed around mid grey (lifts shadows,
//    pulls highlights in) while the detail on top is kept or boosted.
#include "fx_util.h"

#include <refrakt/effect.h>
#include <refrakt/log.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>

#include <algorithm>
#include <cmath>
#include <string>

#include "auto_exposure_apply_spv.h"  // generated: rfx_auto_exposure_apply_spv[]
#include "auto_exposure_meter_spv.h"  // generated: rfx_auto_exposure_meter_spv[]
#include "local_tonemap_pass_spv.h"   // generated: rfx_local_tonemap_pass_spv[]

namespace refrakt::fx {
namespace {

void toGeneral(FrameContext& ctx, ImageRef& img)
{
    if (img.layout == VK_IMAGE_LAYOUT_GENERAL) return;
    imageBarrier(ctx, img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    img.layout = VK_IMAGE_LAYOUT_GENERAL;
}

// ---- auto_exposure ----------------------------------------------------------

struct MeterPush {
    float dt, tauBright, tauDark, centre;
    uint32_t reset;
    float pad[3];
};
static_assert(sizeof(MeterPush) == 32);
struct ApplyPush {
    float key, strength, minEv, maxEv, compensation;
    float pad[3];
};
static_assert(sizeof(ApplyPush) == 32);

class AutoExposureEffect final : public Effect {
public:
    AutoExposureEffect()
    {
        info_.name = "auto_exposure";
        info_.stage = Stage::FinalLook;
        info_.after = {"taa", "bloom", "bloom_lite"};
        info_.before = {"local_tonemap", "tonemap", "color_grade", "lut", "clarity", "sharpen"};
        info_.importance = 45;
        info_.params = {
            {"strength", ParamDesc::Float, 0.5f, 0.f, 1.f, "Strength"},
            {"key", ParamDesc::Float, 0.18f, 0.05f, 0.5f, "Target brightness"},
            {"min_ev", ParamDesc::Float, -1.f, -4.f, 0.f, "Darken at most (EV)"},
            {"max_ev", ParamDesc::Float, 1.f, 0.f, 4.f, "Brighten at most (EV)"},
            {"compensation", ParamDesc::Float, 0.f, -2.f, 2.f, "Exposure compensation (EV)"},
            {"speed_bright", ParamDesc::Float, 0.4f, 0.f, 10.f, "Adapt to bright (s)"},
            {"speed_dark", ParamDesc::Float, 1.2f, 0.f, 10.f, "Adapt to dark (s)"},
            {"centre", ParamDesc::Float, 0.5f, 0.f, 1.f, "Centre weighting"},
        };
        owner_ = "auto_exposure@" + std::to_string(reinterpret_cast<uintptr_t>(this));
    }
    ~AutoExposureEffect() override
    {
        ring_.destroy();
        if (pool_) pool_->release(owner_);
    }
    const EffectInfo& info() const override { return info_; }

    bool init(FrameContext& ctx) override
    {
        if (!ctx.shaders || !ctx.pool || !ctx.vk) return false;
        pool_ = ctx.pool;
        setLayout_ = ctx.shaders->setLayout(storagePlusSamplerBindings());
        VkDescriptorSetLayout sl[] = {setLayout_};
        pipeLayout_ = ctx.shaders->pipelineLayout(sl, 32);
        const WorkingSpaceSpec ws(ctx);
        meter_ = ctx.shaders->computePipeline(
            std::span<const uint32_t>(rfx_auto_exposure_meter_spv, sizeof(rfx_auto_exposure_meter_spv) / 4),
            pipeLayout_, "main", &ws.info);
        apply_ = ctx.shaders->computePipeline(
            std::span<const uint32_t>(rfx_auto_exposure_apply_spv, sizeof(rfx_auto_exposure_apply_spv) / 4),
            pipeLayout_, "main", &ws.info);
        linear_ = ctx.shaders->linearSampler();
        if (!meter_ || !apply_ || !linear_ || !ring_.create(ctx, setLayout_, 2)) {
            log(Level::Error, "auto_exposure: pipeline/descriptor creation failed");
            return false;
        }
        return true;
    }

    void setParam(std::string_view n, float v) override
    {
        if (n == "strength") ap_.strength = v;
        else if (n == "key") ap_.key = v;
        else if (n == "min_ev") ap_.minEv = v;
        else if (n == "max_ev") ap_.maxEv = v;
        else if (n == "compensation") ap_.compensation = v;
        else if (n == "speed_bright") mp_.tauBright = v;
        else if (n == "speed_dark") mp_.tauDark = v;
        else if (n == "centre") mp_.centre = v;
    }

    void record(FrameContext& ctx) override
    {
        if (!meter_ || ctx.color.format != VK_FORMAT_R16G16B16A16_SFLOAT) return;
        ImageRef* st = ctx.pool->image(owner_, "state", {1, 1}, VK_FORMAT_R32G32B32A32_SFLOAT);
        if (!st) return;
        // A new (undefined) state image: the meter snaps instead of reading it.
        const bool fresh = st->layout != VK_IMAGE_LAYOUT_GENERAL;
        toGeneral(ctx, *st);
        // scene_cut is used when another effect has the analysis provider live.
        const bool cut = ctx.providers && ctx.providers->scalar("scene_cut") >= 0.5f;
        mp_.dt = float(ctx.deltaSeconds);
        mp_.reset = (fresh || cut || ctx.deltaSeconds > 2.0) ? 1u : 0u;

        auto& vk = *ctx.vk;
        computeBarrier(ctx);
        VkDescriptorSet s0 = ring_.get(ctx.frameIndex, 0);
        writeStoragePlusSampler(ctx, s0, st->view, ctx.color.view, linear_, VK_IMAGE_LAYOUT_GENERAL);
        vk.CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, meter_);
        vk.CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0, 1, &s0, 0, nullptr);
        vk.CmdPushConstants(ctx.cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mp_), &mp_);
        vk.CmdDispatch(ctx.cmd, 1, 1, 1);
        computeBarrier(ctx);

        VkDescriptorSet s1 = ring_.get(ctx.frameIndex, 1);
        writeStoragePlusSampler(ctx, s1, ctx.color.view, st->view, linear_, VK_IMAGE_LAYOUT_GENERAL);
        vk.CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, apply_);
        vk.CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0, 1, &s1, 0, nullptr);
        vk.CmdPushConstants(ctx.cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ap_), &ap_);
        vk.CmdDispatch(ctx.cmd, (ctx.color.extent.width + 7) / 8, (ctx.color.extent.height + 7) / 8, 1);
        computeBarrier(ctx);
    }

private:
    EffectInfo info_;
    std::string owner_;
    ResourcePool* pool_ = nullptr;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout_ = VK_NULL_HANDLE;
    VkPipeline meter_ = VK_NULL_HANDLE, apply_ = VK_NULL_HANDLE;
    VkSampler linear_ = VK_NULL_HANDLE;
    DescriptorRing ring_;
    MeterPush mp_{0.f, 0.4f, 1.2f, 0.5f, 0u, {}};
    ApplyPush ap_{0.18f, 0.5f, -1.f, 1.f, 0.f, {}};
};

// ---- local_tonemap ----------------------------------------------------------

struct LtmPush {
    float srcTexel[2];
    uint32_t mode;
    float shadows, highlights, detail, edge, strength;
};
static_assert(sizeof(LtmPush) == 32);

constexpr int kLtmMaxLevels = 8;

class LocalTonemapEffect final : public Effect {
public:
    LocalTonemapEffect()
    {
        info_.name = "local_tonemap";
        info_.stage = Stage::FinalLook;
        info_.after = {"taa", "bloom", "bloom_lite", "auto_exposure"};
        info_.before = {"tonemap", "color_grade", "lut", "clarity", "sharpen"};
        info_.importance = 45;
        info_.params = {
            {"shadows", ParamDesc::Float, 0.35f, 0.f, 0.9f, "Lift shadows"},
            {"highlights", ParamDesc::Float, 0.25f, 0.f, 0.9f, "Recover highlights"},
            {"detail", ParamDesc::Float, 0.3f, -0.5f, 1.5f, "Local detail"},
            {"radius", ParamDesc::Float, 0.06f, 0.01f, 0.25f, "Radius"},
            {"edge", ParamDesc::Float, 1.0f, 0.2f, 4.f, "Edge protection (EV)"},
            {"strength", ParamDesc::Float, 1.f, 0.f, 1.f, "Strength"},
        };
        owner_ = "local_tonemap@" + std::to_string(reinterpret_cast<uintptr_t>(this));
    }
    ~LocalTonemapEffect() override
    {
        ring_.destroy();
        if (pool_) pool_->release(owner_);
    }
    const EffectInfo& info() const override { return info_; }

    bool init(FrameContext& ctx) override
    {
        if (!ctx.shaders || !ctx.pool || !ctx.vk) return false;
        pool_ = ctx.pool;
        setLayout_ = ctx.shaders->setLayout(storagePlusSamplerBindings());
        VkDescriptorSetLayout sl[] = {setLayout_};
        pipeLayout_ = ctx.shaders->pipelineLayout(sl, sizeof(LtmPush));
        const WorkingSpaceSpec ws(ctx);
        pipeline_ = ctx.shaders->computePipeline(
            std::span<const uint32_t>(rfx_local_tonemap_pass_spv, sizeof(rfx_local_tonemap_pass_spv) / 4),
            pipeLayout_, "main", &ws.info);
        linear_ = ctx.shaders->linearSampler();
        if (!pipeline_ || !linear_ || !ring_.create(ctx, setLayout_, 2 * kLtmMaxLevels + 1)) {
            log(Level::Error, "local_tonemap: pipeline/descriptor creation failed");
            return false;
        }
        return true;
    }

    void setParam(std::string_view n, float v) override
    {
        if (n == "shadows") pc_.shadows = v;
        else if (n == "highlights") pc_.highlights = v;
        else if (n == "detail") pc_.detail = v;
        else if (n == "edge") pc_.edge = v;
        else if (n == "strength") pc_.strength = v;
        else if (n == "radius") radius_ = std::clamp(v, 0.01f, 0.25f);
    }

    void record(FrameContext& ctx) override
    {
        if (!pipeline_ || ctx.color.format != VK_FORMAT_R16G16B16A16_SFLOAT) return;
        // Pyramid depth: the coarsest texel is about `radius` x frame height.
        const float px = radius_ * float(ctx.color.extent.height);
        const int want = std::clamp(int(std::lround(std::log2(std::max(px, 2.f)))), 2, kLtmMaxLevels);
        ImageRef* lv[kLtmMaxLevels + 1] = {};
        int L = 0;
        for (int i = 1; i <= want; ++i) {
            VkExtent2D e{std::max(1u, ctx.color.extent.width >> i), std::max(1u, ctx.color.extent.height >> i)};
            if (e.width < 2 || e.height < 2) break;
            lv[i] = ctx.pool->image(owner_, "l" + std::to_string(i), e, VK_FORMAT_R16G16B16A16_SFLOAT);
            if (!lv[i]) return;
            toGeneral(ctx, *lv[i]);
            L = i;
        }
        if (L < 1) return;

        auto& vk = *ctx.vk;
        vk.CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        uint32_t slot = 0;
        LtmPush pc = pc_;
        auto pass = [&](const ImageRef& dst, const ImageRef& src, uint32_t mode) {
            VkDescriptorSet set = ring_.get(ctx.frameIndex, slot++);
            writeStoragePlusSampler(ctx, set, dst.view, src.view, linear_, VK_IMAGE_LAYOUT_GENERAL);
            computeBarrier(ctx);
            pc.mode = mode;
            pc.srcTexel[0] = 0.5f / float(dst.extent.width);
            pc.srcTexel[1] = 0.5f / float(dst.extent.height);
            vk.CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0, 1, &set, 0, nullptr);
            vk.CmdPushConstants(ctx.cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vk.CmdDispatch(ctx.cmd, (dst.extent.width + 7) / 8, (dst.extent.height + 7) / 8, 1);
        };
        pass(*lv[1], ctx.color, 0);
        for (int i = 1; i < L; ++i) pass(*lv[i + 1], *lv[i], 1);
        for (int i = L - 1; i >= 1; --i) pass(*lv[i], *lv[i + 1], 2);
        pass(ctx.color, *lv[1], 3);
        computeBarrier(ctx);
    }

private:
    EffectInfo info_;
    std::string owner_;
    ResourcePool* pool_ = nullptr;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkSampler linear_ = VK_NULL_HANDLE;
    DescriptorRing ring_;
    LtmPush pc_{{0.f, 0.f}, 0u, 0.35f, 0.25f, 0.3f, 1.0f, 1.f};
    float radius_ = 0.06f;
};

const bool kRegistered = [] {
    registerEffect("auto_exposure", [] { return std::make_unique<AutoExposureEffect>(); });
    registerEffect("local_tonemap", [] { return std::make_unique<LocalTonemapEffect>(); });
    return true;
}();

}  // namespace
}  // namespace refrakt::fx
