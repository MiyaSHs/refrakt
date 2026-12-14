// SPDX-License-Identifier: MIT-0
#include "ss_passes.h"

#include <refrakt/log.h>

#include <algorithm>
#include <cstdlib>

namespace refrakt::ss {

void computeBarrier(const FrameContext& ctx)
{
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    ctx.vk->CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
}

PassKit::~PassKit() { release(); }

void PassKit::release()
{
    if (vk_ && prof_) vk_->DestroyQueryPool(device_, prof_, nullptr);
    prof_ = VK_NULL_HANDLE;
    if (vk_ && descPool_) vk_->DestroyDescriptorPool(device_, descPool_, nullptr);
    descPool_ = VK_NULL_HANDLE;
    sets_.clear();
    if (pool_ && !owner_.empty()) pool_->release(owner_);
    pool_ = nullptr;
}

bool PassKit::init(FrameContext& ctx, std::string owner, uint32_t maxPassesPerFrame)
{
    release();
    if (!ctx.vk || !ctx.shaders || !ctx.pool) return false;
    device_ = ctx.device;
    vk_ = ctx.vk;
    pool_ = ctx.pool;
    owner_ = std::move(owner);
    VkDescriptorSetLayoutBinding b[kOutputs + kInputs]{};
    for (uint32_t i = 0; i < kOutputs + kInputs; ++i) {
        b[i].binding = i;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        b[i].descriptorType =
            i < kOutputs ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    }
    setLayout_ = ctx.shaders->setLayout(b);
    VkDescriptorSetLayout sl[] = {setLayout_};
    pipeLayout_ = ctx.shaders->pipelineLayout(sl, sizeof(Push));
    linear_ = ctx.shaders->linearSampler();
    nearest_ = ctx.shaders->nearestSampler();
    if (!setLayout_ || !pipeLayout_ || !linear_ || !nearest_) return false;

    perFrame_ = maxPassesPerFrame;
    ring_ = frameRingSize(ctx);
    const uint32_t total = perFrame_ * ring_;
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kOutputs * total},
                                     {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kInputs * total}};
    VkDescriptorPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pci.maxSets = total;
    pci.poolSizeCount = 2;
    pci.pPoolSizes = sizes;
    if (vk_->CreateDescriptorPool(device_, &pci, nullptr, &descPool_) != VK_SUCCESS) {
        descPool_ = VK_NULL_HANDLE;
        return false;
    }
    std::vector<VkDescriptorSetLayout> layouts(total, setLayout_);
    sets_.assign(total, VK_NULL_HANDLE);
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = descPool_;
    ai.descriptorSetCount = total;
    ai.pSetLayouts = layouts.data();
    if (vk_->AllocateDescriptorSets(device_, &ai, sets_.data()) != VK_SUCCESS) {
        release();
        return false;
    }
    profileInit(ctx);
    return true;
}

void PassKit::profileInit(FrameContext& ctx)
{
    const char* e = std::getenv("REFRAKT_SS_PROFILE");
    if (!e || *e != '1' || !vk_->CreateQueryPool || !vk_->CmdWriteTimestamp || !vk_->GetQueryPoolResults ||
        !vk_->CmdResetQueryPool)
        return;
    VkPhysicalDeviceProperties props{};
    vk_->GetPhysicalDeviceProperties(ctx.phys, &props);
    periodNs_ = props.limits.timestampPeriod;
    if (periodNs_ <= 0.f) return;
    if (vk_->GetPhysicalDeviceQueueFamilyProperties) {  // the recording queue must support timestamps
        uint32_t n = 0;
        vk_->GetPhysicalDeviceQueueFamilyProperties(ctx.phys, &n, nullptr);
        std::vector<VkQueueFamilyProperties> fam(n);
        vk_->GetPhysicalDeviceQueueFamilyProperties(ctx.phys, &n, fam.data());
        if (ctx.queueFamily >= n || fam[ctx.queueFamily].timestampValidBits == 0) return;
    }
    VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = kProfFrames * (perFrame_ + 1);
    if (vk_->CreateQueryPool(device_, &ci, nullptr, &prof_) != VK_SUCCESS) prof_ = VK_NULL_HANDLE;
    profMs_.assign(perFrame_, {});
    for (auto& u : profUsed_) u = 0;
}

void PassKit::profileBegin(FrameContext& ctx)
{
    if (!prof_) return;
    const uint32_t q = perFrame_ + 1;
    // read frames old enough to have finished (no waiting)
    for (uint32_t f = 0; f < kProfFrames; ++f) {
        if (profUsed_[f] < 2 || profFrame_[f] + kProfFrames / 2 > ctx.frameIndex) continue;
        std::vector<uint64_t> ts(profUsed_[f]);
        VkResult r = vk_->GetQueryPoolResults(device_, prof_, f * q, profUsed_[f], ts.size() * sizeof(uint64_t),
                                              ts.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        if (r == VK_SUCCESS) {
            for (uint32_t i = 0; i + 1 < profUsed_[f] && i < profMs_.size(); ++i)
                profMs_[i].push_back(ts[i + 1] >= ts[i] ? double(ts[i + 1] - ts[i]) * periodNs_ * 1e-6 : 0.0);
            // whole effect, first to last timestamp (its own percentile, not a sum of per-pass ones)
            const uint64_t a = ts.front(), b = ts[profUsed_[f] - 1];
            profTotal_.push_back(b >= a ? double(b - a) * periodNs_ * 1e-6 : 0.0);
        }
        profUsed_[f] = 0;
    }
    if (!profMs_.empty() && profMs_[0].size() >= 240) {
        std::string line;
        if (!profTotal_.empty()) {
            std::sort(profTotal_.begin(), profTotal_.end());
            char b[64];
            std::snprintf(b, sizeof b, " total=%.3f/%.3f", profTotal_[profTotal_.size() / 2],
                          profTotal_[profTotal_.size() / 10]);
            line += b;
            profTotal_.clear();
        }
        for (size_t i = 0; i < profMs_.size(); ++i) {
            auto& v = profMs_[i];
            if (v.empty()) continue;
            std::sort(v.begin(), v.end());
            char b[64];
            std::snprintf(b, sizeof b, " p%zu=%.3f/%.3f", i, v[v.size() / 2], v[v.size() / 10]);
            line += b;
            v.clear();
        }
        log(Level::Info, "%s: pass ms (median/p10 of 240 frames):%s", owner_.c_str(), line.c_str());
    }
    profCur_ = uint32_t(ctx.frameIndex % kProfFrames);
    profFrame_[profCur_] = ctx.frameIndex;
    profUsed_[profCur_] = 0;
    vk_->CmdResetQueryPool(ctx.cmd, prof_, profCur_ * q, q);
    profileMark(ctx);
}

void PassKit::profileMark(FrameContext& ctx)
{
    if (!prof_ || profUsed_[profCur_] > perFrame_) return;
    vk_->CmdWriteTimestamp(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, prof_,
                           profCur_ * (perFrame_ + 1) + profUsed_[profCur_]++);
}

VkPipeline PassKit::pipeline(FrameContext& ctx, std::span<const uint32_t> spirv) const
{
    // Working space reaches the shaders as a push flag, no specialization needed.
    return ctx.shaders->computePipeline(spirv, pipeLayout_, "main", nullptr);
}

void PassKit::beginFrame(FrameContext& ctx)
{
    frame_ = ctx.frameIndex;
    slot_ = 0;
    profileBegin(ctx);
}

ImageRef* PassKit::image(FrameContext& ctx, std::string_view name, VkExtent2D e, VkFormat f, bool* fresh)
{
    ImageRef* r = ctx.pool->image(owner_, name, e, f);
    if (fresh) *fresh = false;
    if (!r) return nullptr;
    if (r->layout != VK_IMAGE_LAYOUT_GENERAL) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = r->image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx.vk->CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, 0, nullptr, 0, nullptr, 1, &b);
        r->layout = VK_IMAGE_LAYOUT_GENERAL;
        if (fresh) *fresh = true;
    }
    return r;
}

void PassKit::dispatch(FrameContext& ctx, VkPipeline pipe, std::span<const ImageRef* const> outs,
                       std::span<const Input> ins, const Push& push, uint32_t gx, uint32_t gy)
{
    if (!pipe || slot_ >= perFrame_ || sets_.empty()) {
        if (slot_ >= perFrame_) log(Level::Error, "%s: too many passes in one frame", owner_.c_str());
        return;
    }
    VkDescriptorSet set = sets_[(frame_ % ring_) * perFrame_ + slot_++];
    const ImageRef* dummy = ctx.pool->dummy(ctx);
    VkDescriptorImageInfo info[kOutputs + kInputs]{};
    VkWriteDescriptorSet w[kOutputs + kInputs]{};
    auto layoutOf = [](const ImageRef* r) {
        return r->layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_GENERAL : r->layout;
    };
    for (uint32_t i = 0; i < kOutputs + kInputs; ++i) {
        const bool storage = i < kOutputs;
        const ImageRef* r = nullptr;
        VkSampler s = VK_NULL_HANDLE;
        if (storage) {
            r = i < outs.size() ? outs[i] : nullptr;
        } else {
            const uint32_t k = i - kOutputs;
            r = k < ins.size() ? ins[k].img : nullptr;
            s = (k < ins.size() && !ins[k].linear) ? nearest_ : linear_;
        }
        if (!r || !r->view) r = dummy;
        info[i] = {s, r->view, storage ? VK_IMAGE_LAYOUT_GENERAL : layoutOf(r)};
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = set;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[i].pImageInfo = &info[i];
    }
    vk_->UpdateDescriptorSets(device_, kOutputs + kInputs, w, 0, nullptr);
    computeBarrier(ctx);
    vk_->CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vk_->CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0, 1, &set, 0, nullptr);
    vk_->CmdPushConstants(ctx.cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push), &push);
    vk_->CmdDispatch(ctx.cmd, gx, gy, 1);
    profileMark(ctx);
}

}  // namespace refrakt::ss
