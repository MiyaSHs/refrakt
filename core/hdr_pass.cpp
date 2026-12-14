// SPDX-License-Identifier: MIT-0
// HDR10 PQ <-> linear scRGB pass for the CoreDirect path (see hdr_pass.h).
#include "hdr_pass.h"

#include <refrakt/dispatch.h>
#include <refrakt/resources.h>

#ifdef REFRAKT_HAVE_LOWRES_SHADERS
#include "hdr_pq_spv.h"
#endif

namespace refrakt {

std::shared_ptr<HdrPqPass> HdrPqPass::create(FrameContext& ctx)
{
#ifndef REFRAKT_HAVE_LOWRES_SHADERS
    (void)ctx;
    return nullptr;
#else
    if (!ctx.vk || !ctx.shaders) return nullptr;
    std::shared_ptr<HdrPqPass> p(new HdrPqPass());
    p->device_ = ctx.device;
    p->vk_ = ctx.vk;
    ShaderCache& sc = *ctx.shaders;
    const VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayout dsl = sc.setLayout(std::span(&b, 1));
    if (!dsl) return nullptr;
    p->pl_ = sc.pipelineLayout(std::span(&dsl, 1), 16);
    if (!p->pl_) return nullptr;
    p->pipe_ = sc.computePipeline(hdr_pq_spv, p->pl_);
    if (!p->pipe_) return nullptr;

    const uint32_t n = frameRingSize(ctx) * kSlots;
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, n};
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.maxSets = n;
    pci.poolSizeCount = 1;
    pci.pPoolSizes = &size;
    if (ctx.vk->CreateDescriptorPool(ctx.device, &pci, nullptr, &p->pool_) != VK_SUCCESS) {
        p->pool_ = VK_NULL_HANDLE;
        return nullptr;
    }
    std::vector<VkDescriptorSetLayout> layouts(n, dsl);
    p->sets_.resize(n);
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = p->pool_;
    ai.descriptorSetCount = n;
    ai.pSetLayouts = layouts.data();
    if (ctx.vk->AllocateDescriptorSets(ctx.device, &ai, p->sets_.data()) != VK_SUCCESS) return nullptr;
    return p;
#endif
}

HdrPqPass::~HdrPqPass()
{
    if (pool_ && vk_) vk_->DestroyDescriptorPool(device_, pool_, nullptr);
}

bool HdrPqPass::record(const FrameContext& ctx, const ImageRef& img, bool decode, uint32_t slot)
{
    if (!pipe_ || sets_.empty() || !img.view || slot >= kSlots) return false;
    const size_t frames = sets_.size() / kSlots;
    VkDescriptorSet ds = sets_[(ctx.frameIndex % frames) * kSlots + slot];
    const VkDescriptorImageInfo ii{VK_NULL_HANDLE, img.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = ds;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w.pImageInfo = &ii;
    vk_->UpdateDescriptorSets(device_, 1, &w, 0, nullptr);
    const uint32_t pc[4] = {decode ? 0u : 1u, 0, 0, 0};
    vk_->CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_);
    vk_->CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_, 0, 1, &ds, 0, nullptr);
    vk_->CmdPushConstants(ctx.cmd, pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vk_->CmdDispatch(ctx.cmd, (img.extent.width + 7) / 8, (img.extent.height + 7) / 8, 1);
    return true;
}

}  // namespace refrakt
