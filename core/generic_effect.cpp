// SPDX-License-Identifier: MIT-0
// GenericComputeEffect: runs a shader-only effect from effects.json.
#include <refrakt/camera.h>
#include <refrakt/dispatch.h>
#include <refrakt/effect.h>
#include <refrakt/log.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>

#include <algorithm>
#include <cmath>

namespace refrakt {

GenericComputeEffect::GenericComputeEffect(GenericEffectDesc desc, std::string spirvPath)
    : desc_(std::move(desc)), spirvPath_(std::move(spirvPath))
{
    for (size_t i = 0; i < desc_.info.params.size() && i < kMaxGenericParams; ++i) params_[i] = desc_.info.params[i].def;
    baseScale_ = desc_.info.resolutionScale;
}

float GenericComputeEffect::effectiveScale() const
{
    return std::clamp(baseScale_ * factor_, 0.0625f, 1.0f);
}

bool GenericComputeEffect::setScaleFactor(float f)
{
    if (!std::isfinite(f)) return false;
    factor_ = std::clamp(f, 0.0625f, 1.0f);
    return true;
}

GenericComputeEffect::~GenericComputeEffect() { destroy(); }

void GenericComputeEffect::destroy()
{
    if (descPool_ && vk_) vk_->DestroyDescriptorPool(device_, descPool_, nullptr);
    descPool_ = VK_NULL_HANDLE;
    sets_.clear();
    upSets_.clear();
    pipeline_ = VK_NULL_HANDLE;
    upPipeline_ = VK_NULL_HANDLE;
    layout_ = VK_NULL_HANDLE;
}

bool GenericComputeEffect::init(FrameContext& ctx)
{
    destroy();
    device_ = ctx.device;
    vk_ = ctx.vk;
    if (!ctx.shaders || !vk_) return false;
    auto words = readSpirvFile(spirvPath_);
    if (!words) {
        log(Level::Error, "effect %s: cannot read SPIR-V %s", desc_.info.name.c_str(), spirvPath_.c_str());
        return false;
    }
    layout_ = ctx.shaders->standardPipelineLayout();
    // Specialization constant 100 = working space (0 SDR display, 1 linear scRGB HDR).
    // Shaders that don't declare it ignore the entry.
    const int32_t ws = static_cast<int32_t>(ctx.workingSpace);
    const VkSpecializationMapEntry wsEntry{100, 0, sizeof(int32_t)};
    const VkSpecializationInfo wsSpec{1, &wsEntry, sizeof ws, &ws};
    pipeline_ = ctx.shaders->computePipeline(*words, layout_, "main", &wsSpec);
    if (!pipeline_) {
        log(Level::Error, "effect %s: pipeline creation failed", desc_.info.name.c_str());
        return false;
    }
    // Guided-upsample shader lives next to the effect's SPIR-V (shaders/effects).
    {
        std::string dir = spirvPath_;
        auto slash = dir.rfind('/');
        dir = slash == std::string::npos ? std::string(".") : dir.substr(0, slash);
        if (auto up = findSpirv(dir, "rfx_upsample.comp")) {
            if (auto uw = readSpirvFile(*up)) upPipeline_ = ctx.shaders->computePipeline(*uw, layout_, "main", &wsSpec);
        }
    }
    const uint32_t ring = frameRingSize(ctx);
    const uint32_t kSets = 2 * ring;  // effect + guided-upsample set per frame slot
    VkDescriptorPoolSize sizes[3] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSets},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSets * (ShaderCache::kStandardBindings - 2)},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kSets},
    };
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.maxSets = kSets;
    pci.poolSizeCount = 3;
    pci.pPoolSizes = sizes;
    if (vk_->CreateDescriptorPool(device_, &pci, nullptr, &descPool_) != VK_SUCCESS) return false;
    std::vector<VkDescriptorSetLayout> layouts(ring, ctx.shaders->standardSetLayout());
    sets_.assign(ring, VK_NULL_HANDLE);
    upSets_.assign(ring, VK_NULL_HANDLE);
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = descPool_;
    ai.descriptorSetCount = ring;
    ai.pSetLayouts = layouts.data();
    if (vk_->AllocateDescriptorSets(device_, &ai, sets_.data()) != VK_SUCCESS ||
        vk_->AllocateDescriptorSets(device_, &ai, upSets_.data()) != VK_SUCCESS) {
        destroy();
        return false;
    }
    return true;
}

void GenericComputeEffect::setParam(std::string_view name, float v)
{
    const auto& ps = desc_.info.params;
    for (size_t i = 0; i < ps.size() && i < kMaxGenericParams; ++i) {
        if (ps[i].name != name) continue;
        if (std::isfinite(v) && ps[i].min < ps[i].max) v = std::clamp(v, ps[i].min, ps[i].max);
        if (ps[i].type == ParamDesc::Int || ps[i].type == ParamDesc::Bool) v = std::round(v);
        params_[i] = v;
        return;
    }
    if (name == "resolution_scale") {  // [effect.<name>] resolution_scale = 0.5
        if (std::isfinite(v)) baseScale_ = std::clamp(v, 0.0625f, 1.0f);
        return;
    }
    log(Level::Debug, "effect %s: unknown param %.*s", desc_.info.name.c_str(), static_cast<int>(name.size()),
        name.data());
}

void GenericComputeEffect::record(FrameContext& ctx)
{
    if (!pipeline_ || !ctx.color.view || sets_.empty()) return;
    const float s = effectiveScale();
    // The low-res path downsizes with vkCmdBlitImage (graphics queues only).
    if (s < 0.999f && upPipeline_ && ctx.pool && ctx.graphicsQueue) recordLowRes(ctx, s);
    else dispatch(ctx, sets_[ctx.frameIndex % sets_.size()]);
}

// Low-resolution path: blit the frame down twice (one copy is processed, one
// kept as the reference), run the effect on the small image, then a full-res
// guided upsample (rfx_upsample.comp) applies the low-res change to the frame
// with bilinear weights modulated by luma/depth similarity.
void GenericComputeEffect::recordLowRes(FrameContext& ctx, float scale)
{
    const VkExtent2D full = ctx.color.extent;
    VkExtent2D low{std::max(1u, static_cast<uint32_t>(std::lround(full.width * scale))),
                   std::max(1u, static_cast<uint32_t>(std::lround(full.height * scale)))};
    const std::string owner = "generic:" + desc_.info.name;
    ImageRef* lowA = ctx.pool->image(owner, "low", low, VK_FORMAT_R16G16B16A16_SFLOAT);
    ImageRef* lowB = ctx.pool->image(owner, "low_ref", low, VK_FORMAT_R16G16B16A16_SFLOAT);
    if (!lowA || !lowB || !lowA->view || !lowB->view) {
        dispatch(ctx, sets_[ctx.frameIndex % sets_.size()]);
        return;
    }
    VkImageMemoryBarrier b[3]{};
    for (auto& x : b) {
        x.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        x.srcQueueFamilyIndex = x.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        x.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        x.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        x.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        x.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        x.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    b[0].image = ctx.color.image;
    b[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    b[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b[1].image = lowA->image;
    b[2].image = lowB->image;
    vk_->CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 3, b);
    lowA->layout = lowB->layout = VK_IMAGE_LAYOUT_GENERAL;
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstSubresource = blit.srcSubresource;
    blit.srcOffsets[1] = {static_cast<int32_t>(full.width), static_cast<int32_t>(full.height), 1};
    blit.dstOffsets[1] = {static_cast<int32_t>(low.width), static_cast<int32_t>(low.height), 1};
    vk_->CmdBlitImage(ctx.cmd, ctx.color.image, VK_IMAGE_LAYOUT_GENERAL, lowA->image, VK_IMAGE_LAYOUT_GENERAL, 1,
                      &blit, VK_FILTER_LINEAR);
    vk_->CmdBlitImage(ctx.cmd, ctx.color.image, VK_IMAGE_LAYOUT_GENERAL, lowB->image, VK_IMAGE_LAYOUT_GENERAL, 1,
                      &blit, VK_FILTER_LINEAR);
    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    m.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vk_->CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &m,
                            0, nullptr, 0, nullptr);

    FrameContext lowCtx = ctx;
    lowCtx.color = *lowA;
    dispatch(lowCtx, sets_[ctx.frameIndex % sets_.size()]);

    m.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vk_->CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                            &m, 0, nullptr, 0, nullptr);

    // Upsample pass: binding 0 frame, 1 processed low-res, 2 depth (guide),
    // 5 reference low-res; others dummy.
    const ImageRef* dummy = ctx.pool->dummy(ctx);
    if (!dummy) return;
    const ImageRef* depth = ctx.providers ? ctx.providers->image("depth") : nullptr;
    if (!depth || !depth->view) depth = dummy;
    VkSampler samp = ctx.shaders->linearSampler();
    auto lay = [](VkImageLayout l) { return l == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_GENERAL : l; };
    VkDescriptorImageInfo infos[7] = {
        {VK_NULL_HANDLE, ctx.color.view, VK_IMAGE_LAYOUT_GENERAL},
        {samp, lowA->view, VK_IMAGE_LAYOUT_GENERAL},
        {samp, depth->view, lay(depth->layout)},
        {samp, dummy->view, lay(dummy->layout)},
        {samp, dummy->view, lay(dummy->layout)},
        {samp, lowB->view, VK_IMAGE_LAYOUT_GENERAL},
        {samp, dummy->view, lay(dummy->layout)},
    };
    VkDescriptorSet set = upSets_[ctx.frameIndex % upSets_.size()];
    VkWriteDescriptorSet w[7]{};
    for (uint32_t i = 0; i < 7; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = set;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[i].pImageInfo = &infos[i];
    }
    vk_->UpdateDescriptorSets(device_, 7, w, 0, nullptr);
    GenericPushConstants pc{};
    pc.size[0] = static_cast<float>(full.width);
    pc.size[1] = static_cast<float>(full.height);
    pc.invSize[0] = 1.f / full.width;
    pc.invSize[1] = 1.f / full.height;
    pc.time = static_cast<float>(ctx.timeSeconds);
    pc.frame = static_cast<uint32_t>(ctx.frameIndex);
    pc.p[0] = static_cast<float>(desc_.upsampleMode);
    pc.p[1] = 0.1f;                         // luma sigma
    pc.p[2] = 0.05f;                        // inverse-depth sigma
    pc.p[3] = depth != dummy ? 1.f : 0.f;   // depth guide available
    vk_->CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, upPipeline_);
    vk_->CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
    vk_->CmdPushConstants(ctx.cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vk_->CmdDispatch(ctx.cmd, (full.width + 7) / 8, (full.height + 7) / 8, 1);
}

void GenericComputeEffect::dispatch(FrameContext& ctx, VkDescriptorSet set)
{
    const ImageRef* dummy = ctx.pool ? ctx.pool->dummy(ctx) : nullptr;
    VkSampler samp = ctx.shaders->linearSampler();

    auto pick = [&](const ImageRef* r) -> const ImageRef* { return r && r->view ? r : dummy; };
    const ImageRef* prev = pick(ctx.colorPrev.view ? &ctx.colorPrev : nullptr);
    auto src_ = [&](int i) { return pick(ctx.providers ? ctx.providers->image(desc_.sources[i]) : nullptr); };
    const ImageRef* depth = src_(0);
    const ImageRef* motion = src_(1);
    const ImageRef* hud = src_(2);
    const ImageRef* src = src_(3);
    if (!prev || !depth || !motion || !hud || !src) return;  // no dummy available

    // Binding 6: snapshot of ctx.color for effects that read neighbourhoods.
    const ImageRef* input = dummy;
    if (desc_.inputCopy && ctx.pool) {
        ImageRef* copy = ctx.pool->image("generic:" + desc_.info.name, "input", ctx.color.extent, ctx.color.format);
        if (copy && copy->view) {
            VkImageMemoryBarrier b[2]{};
            for (auto& x : b) {
                x.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                x.srcQueueFamilyIndex = x.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                x.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                x.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            }
            b[0].image = ctx.color.image;
            b[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            b[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            b[1].image = copy->image;
            b[1].oldLayout = copy->layout == VK_IMAGE_LAYOUT_GENERAL ? VK_IMAGE_LAYOUT_GENERAL
                                                                      : VK_IMAGE_LAYOUT_UNDEFINED;
            b[1].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vk_->CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, b);
            copy->layout = VK_IMAGE_LAYOUT_GENERAL;
            VkImageCopy c{};
            c.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            c.dstSubresource = c.srcSubresource;
            c.extent = {ctx.color.extent.width, ctx.color.extent.height, 1};
            vk_->CmdCopyImage(ctx.cmd, ctx.color.image, VK_IMAGE_LAYOUT_GENERAL, copy->image,
                              VK_IMAGE_LAYOUT_GENERAL, 1, &c);
            VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            m.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vk_->CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                    1, &m, 0, nullptr, 0, nullptr);
            input = copy;
        }
    }

    VkDescriptorImageInfo infos[7] = {
        {VK_NULL_HANDLE, ctx.color.view, VK_IMAGE_LAYOUT_GENERAL},
        {samp, prev->view, prev->layout},
        {samp, depth->view, depth->layout},
        {samp, motion->view, motion->layout},
        {samp, hud->view, hud->layout},
        {samp, src->view, src->layout},
        {samp, input->view, input->layout},
    };
    for (int i = 1; i < 7; ++i)
        if (infos[i].imageLayout == VK_IMAGE_LAYOUT_UNDEFINED) infos[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet w[8]{};
    for (uint32_t i = 0; i < 7; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = set;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[i].pImageInfo = &infos[i];
    }
    // Binding 7: the camera uniform block (flags 0 = unknown camera). The chain
    // publishes it once per frame; tools running an effect alone get it here.
    if (!ctx.cameraBuffer) publishCameraUbo(ctx);
    const VkDescriptorBufferInfo cam{ctx.cameraBuffer, ctx.cameraOffset, sizeof(CameraUbo)};
    uint32_t nw = 7;
    if (ctx.cameraBuffer) {
        w[7].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[7].dstSet = set;
        w[7].dstBinding = ShaderCache::kCameraBinding;
        w[7].descriptorCount = 1;
        w[7].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w[7].pBufferInfo = &cam;
        nw = 8;
    }
    vk_->UpdateDescriptorSets(device_, nw, w, 0, nullptr);

    const VkExtent2D e = ctx.color.extent;
    GenericPushConstants pc{};
    pc.size[0] = static_cast<float>(e.width);
    pc.size[1] = static_cast<float>(e.height);
    pc.invSize[0] = e.width ? 1.f / e.width : 0.f;
    pc.invSize[1] = e.height ? 1.f / e.height : 0.f;
    pc.time = static_cast<float>(ctx.timeSeconds);
    pc.frame = static_cast<uint32_t>(ctx.frameIndex);
    std::copy(std::begin(params_), std::end(params_), pc.p);

    vk_->CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vk_->CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
    vk_->CmdPushConstants(ctx.cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    const uint32_t gx = (e.width + desc_.workgroup[0] - 1) / desc_.workgroup[0];
    const uint32_t gy = (e.height + desc_.workgroup[1] - 1) / desc_.workgroup[1];
    vk_->CmdDispatch(ctx.cmd, gx, gy, 1);
}

}  // namespace refrakt
