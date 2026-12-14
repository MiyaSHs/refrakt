// SPDX-License-Identifier: MIT-0
// Per-effect lower resolution + guided (joint-bilateral) upsample of the delta.
#include "lowres.h"

#include <refrakt/chain.h>
#include <refrakt/dispatch.h>
#include <refrakt/log.h>
#include <refrakt/resources.h>

#include <algorithm>
#include <cmath>

#ifdef REFRAKT_HAVE_LOWRES_SHADERS
#include "lowres_down_spv.h"
#include "lowres_up_spv.h"
#endif

namespace refrakt {

// ---- pure helpers (chain.h) ------------------------------------------------------

float clampResolutionScale(float scale)
{
    if (!std::isfinite(scale) || scale <= 0.f || scale >= 1.f) return 1.f;
    return std::max(scale, kMinResolutionScale);
}

bool wantsLowRes(float scale) { return clampResolutionScale(scale) < 0.999f; }

VkExtent2D lowResExtent(VkExtent2D full, float scale)
{
    const float s = clampResolutionScale(scale);
    auto dim = [&](uint32_t v) {
        if (v == 0) return 0u;
        return std::max(1u, static_cast<uint32_t>(std::ceil(static_cast<double>(v) * s - 1e-6)));
    };
    return {dim(full.width), dim(full.height)};
}

// ---- GPU pass ------------------------------------------------------------------

namespace {

constexpr VkFormat kWorkFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr float kSigma = 0.1f;  // colour range kernel (display-referred 0..1)

struct PushConstants {
    float lowSize[2];
    float fullSize[2];
    float invSigma2;
    float pad[3];
};
static_assert(sizeof(PushConstants) == 32);

void toGeneral(const FrameContext& ctx, ImageRef& img)
{
    if (img.layout == VK_IMAGE_LAYOUT_GENERAL) return;
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx.vk->CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                               nullptr, 0, nullptr, 1, &b);
    img.layout = VK_IMAGE_LAYOUT_GENERAL;
}

void computeBarrier(const FrameContext& ctx)
{
    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    m.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    ctx.vk->CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &m, 0,
                               nullptr, 0, nullptr);
}

}  // namespace

std::shared_ptr<LowResPass> LowResPass::create(FrameContext& ctx, std::string owner, float scale)
{
#ifndef REFRAKT_HAVE_LOWRES_SHADERS
    (void)ctx;
    (void)owner;
    (void)scale;
    return nullptr;
#else
    if (!ctx.vk || !ctx.shaders || !wantsLowRes(scale)) return nullptr;
    std::shared_ptr<LowResPass> p(new LowResPass());
    p->device_ = ctx.device;
    p->vk_ = ctx.vk;
    p->owner_ = "lowres:" + owner;
    p->scale_ = clampResolutionScale(scale);
    ShaderCache& sc = *ctx.shaders;
    const VkShaderStageFlags CS = VK_SHADER_STAGE_COMPUTE_BIT;
    const VkDescriptorSetLayoutBinding downB[3] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, CS, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, CS, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, CS, nullptr},
    };
    const VkDescriptorSetLayoutBinding upB[3] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, CS, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, CS, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, CS, nullptr},
    };
    p->downDsl_ = sc.setLayout(downB);
    p->upDsl_ = sc.setLayout(upB);
    if (!p->downDsl_ || !p->upDsl_) return nullptr;
    p->downPl_ = sc.pipelineLayout(std::span(&p->downDsl_, 1), sizeof(PushConstants));
    p->upPl_ = sc.pipelineLayout(std::span(&p->upDsl_, 1), sizeof(PushConstants));
    if (!p->downPl_ || !p->upPl_) return nullptr;
    p->down_ = sc.computePipeline(lowres_down_spv, p->downPl_);
    p->up_ = sc.computePipeline(lowres_up_spv, p->upPl_);
    if (!p->down_ || !p->up_) return nullptr;

    const uint32_t ring = frameRingSize(ctx);
    VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, ring * 3},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ring * 3},
    };
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.maxSets = ring * 2;
    pci.poolSizeCount = 2;
    pci.pPoolSizes = sizes;
    if (ctx.vk->CreateDescriptorPool(ctx.device, &pci, nullptr, &p->pool_) != VK_SUCCESS) {
        p->pool_ = VK_NULL_HANDLE;
        return nullptr;
    }
    std::vector<VkDescriptorSetLayout> layouts;
    for (uint32_t i = 0; i < ring; ++i) layouts.push_back(p->downDsl_);
    for (uint32_t i = 0; i < ring; ++i) layouts.push_back(p->upDsl_);
    std::vector<VkDescriptorSet> sets(ring * 2);
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = p->pool_;
    ai.descriptorSetCount = ring * 2;
    ai.pSetLayouts = layouts.data();
    if (ctx.vk->AllocateDescriptorSets(ctx.device, &ai, sets.data()) != VK_SUCCESS) return nullptr;
    p->downSets_.assign(sets.begin(), sets.begin() + ring);
    p->upSets_.assign(sets.begin() + ring, sets.end());
    return p;
#endif
}

LowResPass::~LowResPass()
{
    if (pool_ && vk_) vk_->DestroyDescriptorPool(device_, pool_, nullptr);
}

bool LowResPass::record(FrameContext& ctx, Effect& effect)
{
    if (!pool_ || !ctx.pool || !ctx.shaders || !ctx.color.view || downSets_.empty()) return false;
    const VkExtent2D full = ctx.color.extent;
    const VkExtent2D low = lowResExtent(full, scale_);
    ImageRef* lowSrc = ctx.pool->image(owner_, "src", low, kWorkFormat);
    ImageRef* lowColor = ctx.pool->image(owner_, "color", low, kWorkFormat);
    if (!lowSrc || !lowColor || !lowSrc->view || !lowColor->view) return false;
    toGeneral(ctx, *lowSrc);
    toGeneral(ctx, *lowColor);

    const size_t slot = ctx.frameIndex % downSets_.size();
    VkDescriptorSet ds = downSets_[slot], us = upSets_[slot];
    VkSampler lin = ctx.shaders->linearSampler();
    VkSampler nearest = ctx.shaders->nearestSampler();
    const VkDescriptorImageInfo ii[6] = {
        {VK_NULL_HANDLE, lowSrc->view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, lowColor->view, VK_IMAGE_LAYOUT_GENERAL},
        {lin, ctx.color.view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, ctx.color.view, VK_IMAGE_LAYOUT_GENERAL},
        {nearest, lowSrc->view, VK_IMAGE_LAYOUT_GENERAL},
        {nearest, lowColor->view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet w[6];
    for (int k = 0; k < 6; ++k) {
        w[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[k].dstSet = k < 3 ? ds : us;
        w[k].dstBinding = static_cast<uint32_t>(k % 3);
        w[k].descriptorCount = 1;
        const bool storage = (k < 3) ? (k < 2) : (k == 3);
        w[k].descriptorType = storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[k].pImageInfo = &ii[k];
    }
    vk_->UpdateDescriptorSets(device_, 6, w, 0, nullptr);

    PushConstants pc{};
    pc.lowSize[0] = static_cast<float>(low.width);
    pc.lowSize[1] = static_cast<float>(low.height);
    pc.fullSize[0] = static_cast<float>(full.width);
    pc.fullSize[1] = static_cast<float>(full.height);
    pc.invSigma2 = 1.0f / (2.0f * kSigma * kSigma);

    // down
    vk_->CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, down_);
    vk_->CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, downPl_, 0, 1, &ds, 0, nullptr);
    vk_->CmdPushConstants(ctx.cmd, downPl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vk_->CmdDispatch(ctx.cmd, (low.width + 7) / 8, (low.height + 7) / 8, 1);
    computeBarrier(ctx);

    // effect at low resolution
    FrameContext lctx = ctx;
    lctx.color = *lowColor;
    lctx.color.layout = VK_IMAGE_LAYOUT_GENERAL;
    effect.record(lctx);
    computeBarrier(ctx);

    // guided upsample of the delta into the full-res colour
    vk_->CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, up_);
    vk_->CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, upPl_, 0, 1, &us, 0, nullptr);
    vk_->CmdPushConstants(ctx.cmd, upPl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vk_->CmdDispatch(ctx.cmd, (full.width + 7) / 8, (full.height + 7) / 8, 1);
    return true;
}

}  // namespace refrakt
