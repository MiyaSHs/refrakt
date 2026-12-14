// SPDX-License-Identifier: MIT-0
#include "fx_util.h"

namespace refrakt::fx {

void computeBarrier(const FrameContext& ctx)
{
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    ctx.vk->CmdPipelineBarrier(ctx.cmd,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0,
                               nullptr);
}

void imageBarrier(const FrameContext& ctx, VkImage image, VkImageLayout from, VkImageLayout to,
                  VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                  VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage)
{
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0,
                          VK_REMAINING_ARRAY_LAYERS};
    ctx.vk->CmdPipelineBarrier(ctx.cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

std::vector<VkDescriptorSetLayoutBinding> storagePlusSamplerBindings()
{
    return {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
}

bool DescriptorRing::create(const FrameContext& ctx, VkDescriptorSetLayout layout, uint32_t perFrame)
{
    destroy();
    device_ = ctx.device;
    vk_ = ctx.vk;
    perFrame_ = perFrame;
    frames_ = frameRingSize(ctx);
    uint32_t total = perFrame * frames_;
    VkDescriptorPoolSize sizes[2] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, total},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, total},
    };
    VkDescriptorPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pci.maxSets = total;
    pci.poolSizeCount = 2;
    pci.pPoolSizes = sizes;
    if (vk_->CreateDescriptorPool(device_, &pci, nullptr, &pool_) != VK_SUCCESS) {
        pool_ = VK_NULL_HANDLE;
        return false;
    }
    std::vector<VkDescriptorSetLayout> layouts(total, layout);
    sets_.assign(total, VK_NULL_HANDLE);
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = pool_;
    ai.descriptorSetCount = total;
    ai.pSetLayouts = layouts.data();
    if (vk_->AllocateDescriptorSets(device_, &ai, sets_.data()) != VK_SUCCESS) {
        destroy();
        return false;
    }
    return true;
}

void DescriptorRing::destroy()
{
    if (pool_ && vk_) vk_->DestroyDescriptorPool(device_, pool_, nullptr);
    pool_ = VK_NULL_HANDLE;
    sets_.clear();
}

VkDescriptorSet DescriptorRing::get(uint64_t frameIndex, uint32_t slot) const
{
    return sets_[(frameIndex % frames_) * perFrame_ + slot];
}

void writeStoragePlusSampler(const FrameContext& ctx, VkDescriptorSet set, VkImageView storage,
                             VkImageView sampled, VkSampler sampler, VkImageLayout sampledLayout)
{
    VkDescriptorImageInfo st{VK_NULL_HANDLE, storage, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo sm{sampler, sampled, sampledLayout};
    VkWriteDescriptorSet w[2]{};
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = set;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[0].pImageInfo = &st;
    w[1] = w[0];
    w[1].dstBinding = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[1].pImageInfo = &sm;
    ctx.vk->UpdateDescriptorSets(ctx.device, 2, w, 0, nullptr);
}

}  // namespace refrakt::fx
