// SPDX-License-Identifier: MIT-0
// "late_warp" (Stage FinalLook, right before split_view): Reflex-2-style mouse
// late warp. At record time (inside vkQueuePresentKHR) it reads the relative
// mouse motion that happened since the frame was rendered and reprojects the
// frame by a rotation-only homography, so camera turns show up one frame early.
//
// How far and over which window is measured, not guessed (calibration.h): a
// ~192 px luma copy of every frame is read back a few frames later, consecutive
// frames are matched, and the image motion is fitted against the mouse counts
// to get the game's gain and its input-to-frame latency L. The warp then
// applies the counts of [now - L, now] only, and only while frames confirm
// that the image follows the mouse (cursor captured). Until calibrated, it does
// nothing. calib = 1 uses the manual fov/sens/yaw/pitch values instead
// (profiles/<id>.ini, [effect.late_warp]).
#include "calibration.h"
#include "motion_history.h"
#include "mouse_evdev.h"
#include "warp_math.h"

#include <refrakt/dispatch.h>
#include <refrakt/effect.h>
#include <refrakt/log.h>
#include <refrakt/resources.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "late_warp_luma_spv.h"  // generated: rlw_late_warp_luma_spv[]
#include "late_warp_spv.h"       // generated: rlw_late_warp_spv[]

namespace refrakt::latewarp {
namespace {

constexpr uint32_t kRing = 8;        // descriptor sets in flight
constexpr uint32_t kLumaSlots = 12;  // luma readback ring (> frames in flight + 1)
constexpr uint32_t kLumaW = 192;     // luma width (height follows the aspect)

struct Push {
    float h0[4], h1[4], h2[4];
    float size[2], invSize[2];
    float opt[4];  // x: edge fade
};
static_assert(sizeof(Push) == 80);

struct LumaPush {
    int32_t srcSize[2], dstSize[2];
    uint32_t offset;
};

class LateWarpEffect final : public Effect {
public:
    LateWarpEffect()
    {
        info_.name = "late_warp";
        info_.stage = Stage::FinalLook;
        info_.before = {"split_view"};
        info_.after = {"sharpen", "vignette", "film_grain", "chromatic_aberration", "color_grade",
                       "tonemap", "lut", "bloom", "bloom_lite", "fog_depth", "dof", "ssao"};
        info_.params = {
            {"strength", ParamDesc::Float, 1.f, 0.f, 1.5f, "Strength (fraction of the measured turn)"},
            {"calib", ParamDesc::Int, 0.f, 0.f, 1.f, "Scale: 0 auto (measured from the image), 1 manual (fov/sens/yaw/pitch)"},
            {"gate", ParamDesc::Int, 0.f, 0.f, 2.f, "Warp when: 0 image follows the mouse, 1 always, 2 right button held"},
            {"fov", ParamDesc::Float, 90.f, 30.f, 150.f, "Game FOV (degrees)"},
            {"fov_vertical", ParamDesc::Bool, 0.f, 0.f, 1.f, "FOV is vertical"},
            {"sens", ParamDesc::Float, 1.f, 0.001f, 100.f, "In-game sensitivity"},
            {"yaw", ParamDesc::Float, 0.022f, 0.0001f, 1.f, "Yaw degrees per count (m_yaw)"},
            {"pitch", ParamDesc::Float, 0.022f, 0.0001f, 1.f, "Pitch degrees per count (m_pitch)"},
            {"invert_y", ParamDesc::Bool, 0.f, 0.f, 1.f, "Invert Y"},
            {"latency_ms", ParamDesc::Float, -1.f, -1.f, 100.f, "Manual: input-to-frame latency (-1 = measured)"},
            {"max_deg", ParamDesc::Float, 2.5f, 0.f, 10.f, "Max warp (degrees)"},
            {"edge", ParamDesc::Int, 0.f, 0.f, 2.f, "Edges: 0 clamp, 1 mirror, 2 black"},
            {"edge_fade", ParamDesc::Bool, 1.f, 0.f, 1.f, "Fade the warp out at the frame border"},
            {"overscan", ParamDesc::Float, 1.f, 1.f, 1.25f, "Overscan crop (zoom)"},
        };
        owner_ = "late_warp@" + std::to_string(reinterpret_cast<uintptr_t>(this));
    }
    ~LateWarpEffect() override
    {
        destroy();
        ctl_.reset();
        if (hist_) MouseInput::release();
    }

    const EffectInfo& info() const override { return info_; }

    bool init(FrameContext& ctx) override
    {
        if (!ctx.shaders || !ctx.pool || !ctx.vk) return false;
        device_ = ctx.device;
        vk_ = ctx.vk;
        pool_ = ctx.pool;
        VkDescriptorSetLayoutBinding b[2] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        dsl_ = ctx.shaders->setLayout(b);
        VkDescriptorSetLayout sl[] = {dsl_};
        pl_ = ctx.shaders->pipelineLayout(sl, sizeof(Push));
        pipe_ = ctx.shaders->computePipeline(
            std::span<const uint32_t>(rlw_late_warp_spv, sizeof(rlw_late_warp_spv) / sizeof(uint32_t)), pl_);
        if (!dsl_ || !pl_ || !pipe_) return false;
        VkDescriptorSetLayoutBinding lb[2] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        lumaDsl_ = ctx.shaders->setLayout(lb);
        VkDescriptorSetLayout lsl[] = {lumaDsl_};
        lumaPl_ = ctx.shaders->pipelineLayout(lsl, sizeof(LumaPush));
        lumaPipe_ = ctx.shaders->computePipeline(
            std::span<const uint32_t>(rlw_late_warp_luma_spv, sizeof(rlw_late_warp_luma_spv) / sizeof(uint32_t)),
            lumaPl_);
        if (!lumaDsl_ || !lumaPl_ || !lumaPipe_) return false;

        VkDescriptorPoolSize ps[3] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * kRing},
                                      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kRing},
                                      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kRing}};
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = 2 * kRing;
        dpi.poolSizeCount = 3;
        dpi.pPoolSizes = ps;
        if (vk_->CreateDescriptorPool(device_, &dpi, nullptr, &dpool_) != VK_SUCCESS) return false;
        VkDescriptorSetLayout l[2 * kRing];
        std::fill(l, l + kRing, dsl_);
        std::fill(l + kRing, l + 2 * kRing, lumaDsl_);
        VkDescriptorSet all[2 * kRing];
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = dpool_;
        ai.descriptorSetCount = 2 * kRing;
        ai.pSetLayouts = l;
        if (vk_->AllocateDescriptorSets(device_, &ai, all) != VK_SUCCESS) return false;
        std::copy(all, all + kRing, sets_);
        std::copy(all + kRing, all + 2 * kRing, lumaSets_);

        const VkSamplerAddressMode modes[3] = {VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                               VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
                                               VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER};
        for (int i = 0; i < 3; ++i) {
            VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = sci.addressModeV = sci.addressModeW = modes[i];
            sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
            if (vk_->CreateSampler(device_, &sci, nullptr, &samplers_[i]) != VK_SUCCESS) return false;
        }
        hist_ = MouseInput::acquire();
        if (hist_) {
            ctl_ = std::make_unique<LateWarpController>(hist_);
            ctl_->setParams(cp_);
        }
        return true;
    }

    void setParam(std::string_view n, float v) override
    {
        if (n == "strength") cp_.strength = v;
        else if (n == "calib") cp_.calib = std::clamp(int(std::lround(v)), 0, 1);
        else if (n == "gate") cp_.gate = std::clamp(int(std::lround(v)), 0, 2);
        else if (n == "fov") cp_.fovDeg = v;
        else if (n == "fov_vertical") cp_.fovVertical = v >= 0.5f;
        else if (n == "sens") cp_.sens = v;
        else if (n == "yaw") cp_.yawDegPerCount = v;
        else if (n == "pitch") cp_.pitchDegPerCount = v;
        else if (n == "invert_y") cp_.invertY = v >= 0.5f;
        else if (n == "latency_ms") cp_.latencyMs = v;
        else if (n == "max_deg") cp_.maxDeg = std::clamp(double(v), 0.0, 10.0);
        else if (n == "edge") edge_ = std::clamp(int(std::lround(v)), 0, 2);
        else if (n == "edge_fade") edgeFade_ = v >= 0.5f;
        else if (n == "overscan") overscan_ = std::max(1.f, v);
        if (ctl_) ctl_->setParams(cp_);
    }

    void record(FrameContext& ctx) override
    {
        if (!pipe_ || !hist_ || !ctl_ || !ctx.color.view) return;
        const VkExtent2D ext = ctx.color.extent;
        const int64_t now = monotonicNs();
        input::Snapshot snap;
        input::snapshot(snap);
        ctl_->beginFrame(ctx.frameIndex, now, snap.buttons, snap.wheel);
        measure(ctx, ext);

        WarpInput wi;
        wi.width = ext.width;
        wi.height = ext.height;
        wi.fovDeg = cp_.fovDeg;
        wi.fovVertical = cp_.fovVertical;
        wi.overscan = overscan_;
        const WarpDecision d = ctl_->decide(now, ext.width, ext.height, ctx.deltaSeconds);
        logState(d);
        if (!d.warp && overscan_ <= 1.f) return;  // nothing to do
        wi.yawDeg = d.yawDeg;
        wi.pitchDownDeg = d.pitchDownDeg;
        const Mat3 H = lateWarpHomography(wi);

        ImageRef* src = pool_->image(owner_, "src", ext, VK_FORMAT_R16G16B16A16_SFLOAT);
        if (!src || !src->image) return;
        const auto& v = *vk_;
        // color: prior writes -> transfer read; src: last frame's reads -> transfer write.
        VkImageMemoryBarrier bs[2] = {{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER},
                                      {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}};
        bs[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        bs[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bs[0].oldLayout = bs[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        bs[0].image = ctx.color.image;
        bs[1].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        bs[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bs[1].oldLayout = src->layout == VK_IMAGE_LAYOUT_GENERAL ? VK_IMAGE_LAYOUT_GENERAL
                                                                  : VK_IMAGE_LAYOUT_UNDEFINED;
        bs[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        bs[1].image = src->image;
        for (auto& b : bs) {
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
        v.CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, bs);
        src->layout = VK_IMAGE_LAYOUT_GENERAL;
        VkImageCopy cp{};
        cp.srcSubresource = cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.extent = {ext.width, ext.height, 1};
        v.CmdCopyImage(ctx.cmd, ctx.color.image, VK_IMAGE_LAYOUT_GENERAL, src->image,
                       VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        v.CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             1, &mb, 0, nullptr, 0, nullptr);

        VkDescriptorSet set = sets_[ctx.frameIndex % kRing];
        VkDescriptorImageInfo ii[2] = {{VK_NULL_HANDLE, ctx.color.view, VK_IMAGE_LAYOUT_GENERAL},
                                       {samplers_[edge_], src->view, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                     {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        for (uint32_t i = 0; i < 2; ++i) {
            w[i].dstSet = set;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = i ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[i].pImageInfo = &ii[i];
        }
        v.UpdateDescriptorSets(device_, 2, w, 0, nullptr);

        Push pc{};
        for (int c = 0; c < 3; ++c) {
            pc.h0[c] = float(H[c]);
            pc.h1[c] = float(H[3 + c]);
            pc.h2[c] = float(H[6 + c]);
        }
        pc.size[0] = float(ext.width);
        pc.size[1] = float(ext.height);
        pc.invSize[0] = 1.f / float(ext.width);
        pc.invSize[1] = 1.f / float(ext.height);
        pc.opt[0] = edgeFade_ ? 1.f : 0.f;
        v.CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_);
        v.CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &set, 0, nullptr);
        v.CmdPushConstants(ctx.cmd, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        v.CmdDispatch(ctx.cmd, (ext.width + 7) / 8, (ext.height + 7) / 8, 1);
    }

private:
    // Low-res luma of this frame -> host-visible ring; frames old enough to be
    // finished on the GPU are handed to the controller.
    void measure(FrameContext& ctx, VkExtent2D ext)
    {
        const uint32_t lw = std::min(kLumaW, ext.width);
        const uint32_t lh = std::max(1u, uint32_t(std::lround(double(lw) * ext.height / ext.width)));
        if (lw != lumaW_ || lh != lumaH_) {
            lumaW_ = lw;
            lumaH_ = lh;
            pending_.clear();
            ctl_->resetAll();
        }
        const uint32_t slotFloats = (lw * lh + 1023) & ~1023u;  // 4 KiB aligned slots
        BufferRef* buf = pool_->buffer(owner_, "luma", VkDeviceSize(slotFloats) * kLumaSlots * sizeof(float),
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
        if (!buf || !buf->buffer || !buf->mapped) return;
        // Read back finished frames, in order.
        const uint64_t fif = std::max<uint64_t>(ctx.framesInFlight ? ctx.framesInFlight : 8, 2);
        const float* base = static_cast<const float*>(buf->mapped);
        while (!pending_.empty() && pending_.front() + fif + 1 <= ctx.frameIndex) {
            const uint64_t idx = pending_.front();
            pending_.erase(pending_.begin());
            if (ctx.frameIndex - idx >= kLumaSlots) continue;  // overwritten
            const float* luma = base + size_t(idx % kLumaSlots) * slotFloats;
            dumpLuma(idx, luma, lw, lh);
            ctl_->addLuma(idx, luma, int(lw), int(lh));
        }
        if (pending_.size() >= kLumaSlots - 1) pending_.erase(pending_.begin());

        const auto& v = *vk_;
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        v.CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        VkDescriptorSet set = lumaSets_[ctx.frameIndex % kRing];
        VkDescriptorImageInfo ii{VK_NULL_HANDLE, ctx.color.view, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorBufferInfo bi{buf->buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                     {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        for (uint32_t i = 0; i < 2; ++i) {
            w[i].dstSet = set;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
        }
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[0].pImageInfo = &ii;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[1].pBufferInfo = &bi;
        v.UpdateDescriptorSets(device_, 2, w, 0, nullptr);
        LumaPush pc{{int32_t(ext.width), int32_t(ext.height)}, {int32_t(lw), int32_t(lh)},
                    uint32_t((ctx.frameIndex % kLumaSlots) * slotFloats)};
        v.CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lumaPipe_);
        v.CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lumaPl_, 0, 1, &set, 0, nullptr);
        v.CmdPushConstants(ctx.cmd, lumaPl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        v.CmdDispatch(ctx.cmd, (lw + 7) / 8, (lh + 7) / 8, 1);
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        v.CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb,
                             0, nullptr, 0, nullptr);
        pending_.push_back(ctx.frameIndex);
    }

    // Debug: REFRAKT_LATEWARP_DUMP=DIR writes the first 32 measured luma frames as PGM.
    void dumpLuma(uint64_t idx, const float* luma, uint32_t w, uint32_t h)
    {
        static const char* dir = std::getenv("REFRAKT_LATEWARP_DUMP");
        if (!dir || !*dir || dumped_ >= 32) return;
        ++dumped_;
        const std::string path = std::string(dir) + "/luma_" + std::to_string(idx) + ".pgm";
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fprintf(f, "P5\n%u %u\n255\n", w, h);
            for (size_t i = 0; i < size_t(w) * h; ++i) std::fputc(int(std::clamp(luma[i], 0.f, 1.f) * 255.f), f);
            std::fclose(f);
        }
    }

    void logState(const WarpDecision& d)
    {
        const AutoCalib& c = ctl_->calib();
        const bool cal = c.calibrated(), lock = ctl_->locked();
        const int64_t now = monotonicNs();
        const bool quiet = now - lastLogNs_ < 3'000'000'000;  // lock / latency changes: at most every 3 s
        if (cal != loggedCal_ ||
            (!quiet && (lock != loggedLock_ || (cal && std::fabs(c.latencyMs() - loggedLat_) >= 6.0)))) {
            lastLogNs_ = now;
            log(Level::Info,
                "late_warp: %s, gain %.5f/%.5f width/count, latency %.0f ms (r2 %.2f, %d samples), %s; "
                "frames measured %llu, repeated %llu, rejected %llu",
                cal ? "calibrated" : "not calibrated", c.gainX(), c.gainY(), c.latencyMs(), c.r2(), c.samples(),
                lock ? "image follows the mouse: warping" : "image does not follow the mouse: no warp",
                (unsigned long long)ctl_->measured, (unsigned long long)ctl_->identical,
                (unsigned long long)ctl_->rejected);
            loggedCal_ = cal;
            loggedLock_ = lock;
            loggedLat_ = c.latencyMs();
        }
        if (++logTick_ % 300 == 0)
            log(Level::Debug, "late_warp: measured %llu repeated %llu rejected %llu, samples %d r2 %.2f gain %.5f L %.0f ms, %s",
                (unsigned long long)ctl_->measured, (unsigned long long)ctl_->identical,
                (unsigned long long)ctl_->rejected, c.samples(), c.r2(), c.gainX(), c.latencyMs(),
                lock ? "locked" : "unlocked");
        if (!loggedOnce_ && d.warp) {
            loggedOnce_ = true;
            log(Level::Info, "late_warp: first warp yaw=%.3f pitch=%.3f deg (window %.1f ms, %d mice)", d.yawDeg,
                d.pitchDownDeg, d.windowMs, MouseInput::deviceCount());
        }
    }

    void destroy()
    {
        if (!vk_) return;
        for (auto& s : samplers_)
            if (s) vk_->DestroySampler(device_, s, nullptr);
        if (dpool_) vk_->DestroyDescriptorPool(device_, dpool_, nullptr);
        if (pool_) pool_->release(owner_);
        dpool_ = VK_NULL_HANDLE;
    }

    EffectInfo info_;
    std::string owner_;
    VkDevice device_ = VK_NULL_HANDLE;
    const DeviceDispatch* vk_ = nullptr;
    ResourcePool* pool_ = nullptr;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;  // owned by ShaderCache
    VkPipelineLayout pl_ = VK_NULL_HANDLE;        // owned by ShaderCache
    VkPipeline pipe_ = VK_NULL_HANDLE;            // owned by ShaderCache
    VkDescriptorPool dpool_ = VK_NULL_HANDLE;
    VkDescriptorSet sets_[kRing] = {};
    VkSampler samplers_[3] = {};
    VkDescriptorSet lumaSets_[kRing] = {};
    VkDescriptorSetLayout lumaDsl_ = VK_NULL_HANDLE;  // owned by ShaderCache
    VkPipelineLayout lumaPl_ = VK_NULL_HANDLE;        // owned by ShaderCache
    VkPipeline lumaPipe_ = VK_NULL_HANDLE;            // owned by ShaderCache
    MotionHistory* hist_ = nullptr;
    std::unique_ptr<LateWarpController> ctl_;
    std::vector<uint64_t> pending_;  // frames whose luma is still in flight
    uint32_t lumaW_ = 0, lumaH_ = 0;

    ControllerParams cp_;
    float overscan_ = 1.f;
    bool edgeFade_ = true, loggedOnce_ = false, loggedCal_ = false, loggedLock_ = false;
    double loggedLat_ = -100;
    uint64_t logTick_ = 0;
    int64_t lastLogNs_ = 0;
    int dumped_ = 0;
    int edge_ = 0;
};

const bool kRegistered = [] {
    registerEffect("late_warp", [] { return std::make_unique<LateWarpEffect>(); });
    return true;
}();

}  // namespace
}  // namespace refrakt::latewarp
