// SPDX-License-Identifier: MIT-0
// "lut": applies a 3D .cube LUT (FinalLook).
// LUT source: $REFRAKT_LUT (file), else the Nth *.cube (sorted) in
// $REFRAKT_LUT_DIR / $XDG_CONFIG_HOME/refrakt/luts / ~/.config/refrakt/luts.
// Params: strength (0..1), index (which file), reload (bump to re-read the file).
#include "cube_lut.h"
#include "fx_util.h"

#include <refrakt/effect.h>
#include <refrakt/log.h>
#include <refrakt/resources.h>

#include <cmath>
#include <cstring>
#include <string>

#include "lut_apply_spv.h"  // generated: const uint32_t rfx_lut_apply_spv[]

namespace refrakt::fx {
namespace {

struct LutPush {
    float domainMin[4];  // w = strength
    float domainMax[4];  // w = N
};
static_assert(sizeof(LutPush) == 32);

class LutEffect final : public Effect {
public:
    LutEffect()
    {
        info_.name = "lut";
        info_.stage = Stage::FinalLook;
        info_.after = {"color_grade", "tonemap"};
        info_.before = {"film_grain", "vignette"};
        info_.params = {
            {"strength", ParamDesc::Float, 1.f, 0.f, 1.f, "Strength"},
            {"index", ParamDesc::Int, 0.f, 0.f, 63.f, "LUT file"},
            {"reload", ParamDesc::Int, 0.f, 0.f, 1000000.f, "Reload counter"},
        };
        owner_ = "lut@" + std::to_string(reinterpret_cast<uintptr_t>(this));
    }
    ~LutEffect() override { destroy(); }

    const EffectInfo& info() const override { return info_; }

    bool init(FrameContext& ctx) override
    {
        if (!ctx.shaders || !ctx.pool || !ctx.vk) return false;
        pool_ = ctx.pool;
        device_ = ctx.device;
        vk_ = ctx.vk;
        auto bindings = storagePlusSamplerBindings();
        setLayout_ = ctx.shaders->setLayout(bindings);
        VkDescriptorSetLayout sl[] = {setLayout_};
        pipeLayout_ = ctx.shaders->pipelineLayout(sl, sizeof(LutPush));
        const WorkingSpaceSpec ws(ctx);
        pipeline_ = ctx.shaders->computePipeline(
            std::span<const uint32_t>(rfx_lut_apply_spv,
                                      sizeof(rfx_lut_apply_spv) / sizeof(uint32_t)),
            pipeLayout_, "main", &ws.info);
        if (!pipeline_ || !ring_.create(ctx, setLayout_, 1)) {
            log(Level::Error, "lut: pipeline/descriptor creation failed");
            return false;
        }
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vk_->CreateSampler(device_, &sci, nullptr, &sampler_) != VK_SUCCESS) return false;
        dirty_ = true;
        return true;
    }

    void setParam(std::string_view name, float v) override
    {
        if (name == "strength") strength_ = v;
        else if (name == "index") { int i = int(std::lround(v)); if (i != index_) { index_ = i; dirty_ = true; } }
        else if (name == "reload") { int r = int(std::lround(v)); if (r != reload_) { reload_ = r; dirty_ = true; } }
    }

    void record(FrameContext& ctx) override
    {
        if (!pipeline_) return;
        retire(ctx.frameIndex, false);
        if (dirty_) {
            dirty_ = false;
            load(ctx);
        }
        if (!lut_.image || !uploaded_) return;
        if (ctx.color.format != VK_FORMAT_R16G16B16A16_SFLOAT) {
            if (!warnedFormat_) log(Level::Warn, "lut: ctx.color is not RGBA16F, skipping");
            warnedFormat_ = true;
            return;
        }
        VkDescriptorSet set = ring_.get(ctx.frameIndex, 0);
        writeStoragePlusSampler(ctx, set, ctx.color.view, lut_.view, sampler_,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        computeBarrier(ctx);
        LutPush pc{};
        std::memcpy(pc.domainMin, domainMin_, sizeof(float) * 3);
        std::memcpy(pc.domainMax, domainMax_, sizeof(float) * 3);
        pc.domainMin[3] = strength_;
        pc.domainMax[3] = float(lutSize_);
        vk_->CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        vk_->CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0, 1, &set,
                                   0, nullptr);
        vk_->CmdPushConstants(ctx.cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vk_->CmdDispatch(ctx.cmd, (ctx.color.extent.width + 7) / 8, (ctx.color.extent.height + 7) / 8, 1);
    }

private:
    struct Lut3D {
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint64_t retiredAt = 0;
    };

    void destroyLut(Lut3D& l)
    {
        if (l.view) vk_->DestroyImageView(device_, l.view, nullptr);
        if (l.image) vk_->DestroyImage(device_, l.image, nullptr);
        if (l.memory) vk_->FreeMemory(device_, l.memory, nullptr);
        l = {};
    }

    void retire(uint64_t frame, bool all)
    {
        for (size_t i = 0; i < retired_.size();) {
            if (all || frame - retired_[i].retiredAt >= kFramesInFlight) {
                destroyLut(retired_[i]);
                retired_.erase(retired_.begin() + long(i));
            } else {
                ++i;
            }
        }
    }

    void load(FrameContext& ctx)
    {
        std::string path = resolveLutPath(index_);
        if (path.empty()) {
            log(Level::Warn, "lut: no .cube file found (set REFRAKT_LUT or put files in %s)",
                defaultLutDir().c_str());
            return;
        }
        std::string err;
        auto cube = loadCubeFile(path, &err);
        if (!cube) {
            log(Level::Error, "lut: %s: %s", path.c_str(), err.c_str());
            return;
        }
        auto texels = cubeToRgba16f(*cube);
        VkDeviceSize bytes = VkDeviceSize(texels.size()) * sizeof(uint16_t);
        BufferRef* staging = ctx.pool->buffer(owner_, "staging", bytes,
                                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
        if (!staging || !staging->mapped) {
            log(Level::Error, "lut: staging buffer allocation failed");
            return;
        }
        std::memcpy(staging->mapped, texels.data(), size_t(bytes));

        Lut3D nl;
        uint32_t n = cube->size;
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_3D;
        ici.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        ici.extent = {n, n, n};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vk_->CreateImage(device_, &ici, nullptr, &nl.image) != VK_SUCCESS) return;
        VkMemoryRequirements req;
        vk_->GetImageMemoryRequirements(device_, nl.image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = ctx.pool->memoryType(req.memoryTypeBits,
                                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mai.memoryTypeIndex == UINT32_MAX ||
            vk_->AllocateMemory(device_, &mai, nullptr, &nl.memory) != VK_SUCCESS ||
            vk_->BindImageMemory(device_, nl.image, nl.memory, 0) != VK_SUCCESS) {
            destroyLut(nl);
            log(Level::Error, "lut: image memory allocation failed");
            return;
        }
        VkImageViewCreateInfo vci{};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = nl.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_3D;
        vci.format = ici.format;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vk_->CreateImageView(device_, &vci, nullptr, &nl.view) != VK_SUCCESS) {
            destroyLut(nl);
            return;
        }
        // Upload in this frame's command buffer.
        imageBarrier(ctx, nl.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {n, n, n};
        vk_->CmdCopyBufferToImage(ctx.cmd, staging->buffer, nl.image,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        imageBarrier(ctx, nl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        if (lut_.image) {
            lut_.retiredAt = ctx.frameIndex;
            retired_.push_back(lut_);
        }
        lut_ = nl;
        lutSize_ = n;
        std::memcpy(domainMin_, cube->domainMin, sizeof(domainMin_));
        std::memcpy(domainMax_, cube->domainMax, sizeof(domainMax_));
        uploaded_ = true;
        log(Level::Info, "lut: loaded %s (%u^3)", path.c_str(), n);
    }

    void destroy()
    {
        if (!vk_) return;
        retire(0, true);
        destroyLut(lut_);
        ring_.destroy();
        if (sampler_) vk_->DestroySampler(device_, sampler_, nullptr);
        sampler_ = VK_NULL_HANDLE;
        if (pool_) pool_->release(owner_);
        // pipeline/layouts are owned by ShaderCache; staging buffer by ResourcePool.
    }

    EffectInfo info_;
    std::string owner_;
    ResourcePool* pool_ = nullptr;  // must outlive the effect (core destroys effects first)
    VkDevice device_ = VK_NULL_HANDLE;
    const DeviceDispatch* vk_ = nullptr;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    DescriptorRing ring_;
    Lut3D lut_;
    std::vector<Lut3D> retired_;
    uint32_t lutSize_ = 0;
    float domainMin_[3] = {0, 0, 0}, domainMax_[3] = {1, 1, 1};
    float strength_ = 1.f;
    int index_ = 0, reload_ = 0;
    bool dirty_ = true, uploaded_ = false, warnedFormat_ = false;
};

const bool kRegistered = [] {
    registerEffect("lut", [] { return std::make_unique<LutEffect>(); });
    return true;
}();

}  // namespace
}  // namespace refrakt::fx
