// SPDX-License-Identifier: MIT-0
// "bloom": multi-pass dual-filter bloom (own implementation, FinalLook).
// Chain: prefilter+down (frame -> L1), down L1..Ln, up Ln..L1 (blend), composite.
// Params: threshold, knee, intensity, levels (2..8), scatter (0..1).
// "bloom_lite" is the same chain with the levels derived from a radius
// (fraction of screen height): it replaced a full-res random-tap gather.
#include "fx_util.h"

#include <refrakt/effect.h>
#include <refrakt/log.h>
#include <refrakt/resources.h>

#include <algorithm>
#include <cmath>
#include <string>

#include "bloom_pass_spv.h"  // generated: const uint32_t rfx_bloom_pass_spv[]

namespace refrakt::fx {
namespace {

struct BloomPush {
    float srcTexel[2];
    uint32_t mode;
    float threshold, knee, intensity, scatter, pad;
};
static_assert(sizeof(BloomPush) == 32);

constexpr uint32_t kMaxLevels = 8;

// Pyramid depth for a blur radius in px: the dual-filter chain's footprint
// roughly doubles per level, starting at ~2 px for level 1.
int levelsForRadius(float radiusPx)
{
    return std::clamp(int(std::lround(std::log2(std::max(radiusPx, 1.f)))) - 1, 1, int(kMaxLevels));
}

class BloomEffect final : public Effect {
public:
    explicit BloomEffect(bool lite) : lite_(lite)
    {
        info_.name = lite ? "bloom_lite" : "bloom";
        info_.stage = Stage::FinalLook;
        // Governor low-res fallback: setScaleFactor() drops the finest pyramid
        // levels (the prefilter downsamples straight to 1/4 or 1/8 res).
        info_.minScale = 0.25f;
        if (lite) {
            info_.before = {"tonemap", "color_grade", "lut"};
            info_.after = {"taa"};
            intensity_ = 0.15f;
            info_.params = {
                {"threshold", ParamDesc::Float, 0.8f, 0.f, 1.f, "Threshold"},
                {"knee", ParamDesc::Float, 0.2f, 0.f, 1.f, "Soft knee"},
                {"intensity", ParamDesc::Float, 0.15f, 0.f, 2.f, "Intensity"},
                {"radius", ParamDesc::Float, 0.04f, 0.005f, 0.15f, "Radius"},
            };
        } else {
            info_.before = {"color_grade", "tonemap", "lut", "film_grain", "vignette"};
            info_.params = {
                {"threshold", ParamDesc::Float, 0.8f, 0.f, 1.f, "Threshold"},
                {"knee", ParamDesc::Float, 0.2f, 0.f, 1.f, "Soft knee"},
                {"intensity", ParamDesc::Float, 0.2f, 0.f, 2.f, "Intensity"},
                {"levels", ParamDesc::Int, 6.f, 2.f, float(kMaxLevels), "Levels (radius)"},
                {"scatter", ParamDesc::Float, 0.7f, 0.f, 1.f, "Scatter"},
            };
        }
        owner_ = info_.name + "@" + std::to_string(reinterpret_cast<uintptr_t>(this));
    }
    ~BloomEffect() override
    {
        ring_.destroy();
        if (pool_) pool_->release(owner_);
    }

    const EffectInfo& info() const override { return info_; }

    bool init(FrameContext& ctx) override
    {
        if (!ctx.shaders || !ctx.pool || !ctx.vk) return false;
        pool_ = ctx.pool;
        auto bindings = storagePlusSamplerBindings();
        setLayout_ = ctx.shaders->setLayout(bindings);
        VkDescriptorSetLayout sl[] = {setLayout_};
        pipeLayout_ = ctx.shaders->pipelineLayout(sl, sizeof(BloomPush));
        const WorkingSpaceSpec ws(ctx);
        pipeline_ = ctx.shaders->computePipeline(
            std::span<const uint32_t>(rfx_bloom_pass_spv,
                                      sizeof(rfx_bloom_pass_spv) / sizeof(uint32_t)),
            pipeLayout_, "main", &ws.info);
        sampler_ = ctx.shaders->linearSampler();
        if (!pipeline_ || !sampler_ || !ring_.create(ctx, setLayout_, 2 * kMaxLevels)) {
            log(Level::Error, "bloom: pipeline/descriptor creation failed");
            return false;
        }
        return true;
    }

    void setParam(std::string_view n, float v) override
    {
        if (n == "threshold") threshold_ = v;
        else if (n == "knee") knee_ = v;
        else if (n == "intensity") intensity_ = v;
        else if (n == "levels") levels_ = std::clamp(int(std::lround(v)), 2, int(kMaxLevels));
        else if (n == "scatter") scatter_ = v;
        else if (n == "radius") radius_ = std::clamp(v, 0.005f, 0.15f);
    }

    bool setScaleFactor(float f) override
    {
        f = std::clamp(f, 0.0625f, 1.f);
        skip_ = std::clamp(int(std::lround(-std::log2(f))), 0, 2);
        return true;
    }

    void record(FrameContext& ctx) override
    {
        if (!pipeline_) return;
        if (ctx.color.format != VK_FORMAT_R16G16B16A16_SFLOAT) {
            if (!warnedFormat_) log(Level::Warn, "%s: ctx.color is not RGBA16F, skipping", info_.name.c_str());
            warnedFormat_ = true;
            return;
        }
        // Allocate the pyramid; stop early if a level would be tiny.
        ImageRef* lv[kMaxLevels + 1] = {};
        int L = 0;
        const int want = lite_ ? levelsForRadius(radius_ * float(ctx.color.extent.height)) : levels_;
        // Governor: skip the finest levels but keep the same blur radius (top level).
        const int first = std::min(1 + skip_, want);
        for (int i = first; i <= want; ++i) {
            VkExtent2D e{std::max(1u, ctx.color.extent.width >> i),
                         std::max(1u, ctx.color.extent.height >> i)};
            if (e.width < 4 || e.height < 4) break;
            lv[i] = ctx.pool->image(owner_, "l" + std::to_string(i), e,
                                    VK_FORMAT_R16G16B16A16_SFLOAT);
            if (!lv[i]) return;
            if (lv[i]->layout != VK_IMAGE_LAYOUT_GENERAL) {
                imageBarrier(ctx, lv[i]->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                             0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                lv[i]->layout = VK_IMAGE_LAYOUT_GENERAL;
            }
            L = i;
        }
        if (L < first) return;

        auto& vk = *ctx.vk;
        vk.CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        uint32_t slot = 0;
        BloomPush pc{};
        pc.threshold = threshold_;
        pc.knee = knee_;
        pc.intensity = intensity_;
        pc.scatter = scatter_;

        auto pass = [&](const ImageRef& dst, const ImageRef& src, uint32_t mode) {
            VkDescriptorSet set = ring_.get(ctx.frameIndex, slot++);
            writeStoragePlusSampler(ctx, set, dst.view, src.view, sampler_, VK_IMAGE_LAYOUT_GENERAL);
            computeBarrier(ctx);
            pc.mode = mode;
            // Tap offset = half a destination texel (= one source texel for a 2x
            // step); a 4x/8x prefilter step then still covers its footprint.
            pc.srcTexel[0] = 0.5f / float(dst.extent.width);
            pc.srcTexel[1] = 0.5f / float(dst.extent.height);
            if (mode >= 2) {  // up/composite: offsets in source texels (tent)
                pc.srcTexel[0] = 1.f / float(src.extent.width);
                pc.srcTexel[1] = 1.f / float(src.extent.height);
            }
            vk.CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0, 1,
                                     &set, 0, nullptr);
            vk.CmdPushConstants(ctx.cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vk.CmdDispatch(ctx.cmd, (dst.extent.width + 7) / 8, (dst.extent.height + 7) / 8, 1);
        };

        pass(*lv[first], ctx.color, 0);                              // prefilter + down
        for (int i = first; i < L; ++i) pass(*lv[i + 1], *lv[i], 1); // down
        for (int i = L - 1; i >= first; --i) pass(*lv[i], *lv[i + 1], 2);  // up + blend
        pass(ctx.color, *lv[first], 3);                              // composite
        computeBarrier(ctx);
    }

private:
    EffectInfo info_;
    std::string owner_;
    ResourcePool* pool_ = nullptr;  // must outlive the effect (core destroys effects first)
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;  // owned by ShaderCache
    DescriptorRing ring_;
    float threshold_ = 0.8f, knee_ = 0.2f, intensity_ = 0.2f, scatter_ = 0.7f;
    float radius_ = 0.04f;
    int levels_ = 6;
    int skip_ = 0;  // governor: finest pyramid levels skipped (0..2)
    bool lite_ = false;
    bool warnedFormat_ = false;
};

const bool kRegistered = [] {
    registerEffect("bloom", [] { return std::make_unique<BloomEffect>(false); });
    registerEffect("bloom_lite", [] { return std::make_unique<BloomEffect>(true); });
    return true;
}();

}  // namespace
}  // namespace refrakt::fx
