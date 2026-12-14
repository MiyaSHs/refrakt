// SPDX-License-Identifier: MIT-0
// HUD / static-overlay mask at full frame resolution: hud_update.comp (temporal
// per-pixel state from the unmodified frame) + hud_refine.comp (pixel-exact core,
// feathered rim, no dilation). CPU reference: hud_logic.h.
#include "providers.h"

#include <algorithm>

#include "hud_refine_spv.h"
#include "hud_update_spv.h"

namespace refrakt::analysis {

namespace {
struct PcUpdate {
  int32_t w, h; uint32_t parity, first;
  float rate, decay, diffThresh, moveLo;
  float moveHi, edgeLo, edgeHi, onT;
  float offT, flatCap, edgeRate, invTotal;
  float chgRate;
};
static_assert(sizeof(PcUpdate) == 68);
struct PcRefine {
  int32_t w, h, rimRadius, refRadius;
  float refMin, alphaRate, rimLo, rimHi;
  int32_t fillRadius; float fillConf;
};
}  // namespace

bool HudMaskProvider::init(FrameContext& ctx) {
  vk_ = vkFor(ctx);
  if (!vk_) return false;
  sampler_ = createLinearClampSampler(*vk_);
  const bool ok =
      sampler_ &&
      createPipeline(*vk_, hud_update_spv, sizeof(hud_update_spv),
                     {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                     sizeof(PcUpdate), update_) &&
      createPipeline(*vk_, hud_refine_spv, sizeof(hud_refine_spv),
                     {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                     sizeof(PcRefine), refine_);
  if (!ok) alog("hud_mask: pipeline creation failed");
  return ok;
}

HudMaskProvider::~HudMaskProvider() {
  if (!vk_) return;
  grave_.flushAll();
  if (pool_) vk_->DestroyDescriptorPool(vk_->dev, pool_, nullptr);
  for (Image* i : {&state_, &chg_, &alpha_, &mask_}) destroyImage(*vk_, *i);
  destroyBuffer(*vk_, counter_);
  destroyPipeline(*vk_, update_);
  destroyPipeline(*vk_, refine_);
  if (sampler_) vk_->DestroySampler(vk_->dev, sampler_, nullptr);
}

bool HudMaskProvider::rebuild(VkExtent2D e, uint64_t frameIndex) {
  const Vk& vk = *vk_;
  if (state_.image || pool_) {
    Image s = state_, c = chg_, a = alpha_, m = mask_;
    Buffer b = counter_;
    VkDescriptorPool p = pool_;
    const Vk* v = vk_;
    grave_.add(frameIndex, [v, s, c, a, m, b, p]() mutable {
      if (p) v->DestroyDescriptorPool(v->dev, p, nullptr);
      destroyImage(*v, s);
      destroyImage(*v, c);
      destroyImage(*v, a);
      destroyImage(*v, m);
      destroyBuffer(*v, b);
    });
    state_ = {}; chg_ = {}; alpha_ = {}; mask_ = {}; counter_ = {}; pool_ = VK_NULL_HANDLE;
  }
  ext_ = e;
  const VkImageUsageFlags st = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  if (!createImage(vk, e, VK_FORMAT_R16G16B16A16_SFLOAT, 1, st, state_) ||
      !createImage(vk, e, VK_FORMAT_R16_SFLOAT, 1, st, chg_) ||
      !createImage(vk, e, VK_FORMAT_R16_SFLOAT, 1, st, alpha_) ||
      !createImage(vk, e, VK_FORMAT_R8_UNORM, 1, st | VK_IMAGE_USAGE_SAMPLED_BIT, mask_) ||
      !createBuffer(vk, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, counter_)) {
    alog("hud_mask: resource creation failed (%ux%u)", e.width, e.height);
    return false;
  }
  pool_ = createPool(vk, kRing + 1, kRing, kRing * 2 + 4, kRing);
  if (!pool_) return false;
  DescWriter w;
  for (auto& s : updateSets_) {
    s = allocSet(vk, pool_, update_.setLayout);
    if (!s) return false;
    w.storageImage(s, 1, state_.full);
    w.storageBuffer(s, 2, counter_.buffer, 16);
    w.storageImage(s, 3, chg_.full);
  }
  refineSet_ = allocSet(vk, pool_, refine_.setLayout);
  if (!refineSet_) return false;
  w.storageImage(refineSet_, 0, state_.full);
  w.storageImage(refineSet_, 1, chg_.full);
  w.storageImage(refineSet_, 2, alpha_.full);
  w.storageImage(refineSet_, 3, mask_.full);
  w.flush(vk);
  maskRef_ = {mask_.image, mask_.full, VK_FORMAT_R8_UNORM, e, VK_IMAGE_LAYOUT_GENERAL};
  first_ = true;
  needInit_ = true;
  return true;
}

void HudMaskProvider::record(FrameContext& ctx) {
  valid_ = false;
  if (!vk_ || !ctx.color.view || ctx.color.extent.width == 0 || ctx.color.extent.height == 0) return;
  grave_.collect(ctx.frameIndex);
  if (!pool_ || ctx.color.extent.width != ext_.width || ctx.color.extent.height != ext_.height) {
    if (!rebuild(ctx.color.extent, ctx.frameIndex)) return;
  }
  const Vk& vk = *vk_;
  VkCommandBuffer cmd = ctx.cmd;
  const uint32_t parity = static_cast<uint32_t>(ctx.frameIndex & 1);
  VkDescriptorSet us = updateSets_[ctx.frameIndex % kRing];
  {
    DescWriter w;
    w.sampled(us, 0, sampler_, ctx.color.view);
    w.flush(vk);
  }

  // Frame writes before we read it; last frame's readers of our images before we write.
  barrier(vk, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  if (needInit_) {
    VkClearColorValue zero{};
    VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    for (Image* i : {&state_, &chg_, &alpha_, &mask_}) {
      toGeneral(vk, cmd, i->image, 1);
      vk.CmdClearColorImage(cmd, i->image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &r);
    }
    vk.CmdFillBuffer(cmd, counter_.buffer, 0, VK_WHOLE_SIZE, 0);
    needInit_ = false;
  } else {
    vk.CmdFillBuffer(cmd, counter_.buffer, parity * 4, 4, 0);
  }
  barrier(vk, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

  const VkExtent2D e = ext_;
  const HudParams& p = params;
  PcUpdate pu{static_cast<int32_t>(e.width), static_cast<int32_t>(e.height), parity, first_ ? 1u : 0u,
              p.rate, p.decay, p.diffThresh, p.moveLo, p.moveHi, p.edgeLo, p.edgeHi, p.onT,
              p.offT, p.flatCap, p.edgeRate, 1.0f / (static_cast<float>(e.width) * e.height), p.chgRate};
  vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, update_.pipeline);
  vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, update_.layout, 0, 1, &us, 0, nullptr);
  vk.CmdPushConstants(cmd, update_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pu), &pu);
  vk.CmdDispatch(cmd, groupsOf(e.width, 8), groupsOf(e.height, 8), 1);
  computeToCompute(vk, cmd);

  // radii are bounded by the shader's shared-memory tile border (8 px)
  PcRefine pr{static_cast<int32_t>(e.width), static_cast<int32_t>(e.height), std::clamp(p.rimRadius, 0, 8),
              std::clamp(p.refRadius, 1, 8), p.refMin, p.alphaRate, p.rimLo, p.rimHi,
              std::clamp(p.fillRadius, 0, 8), p.fillConf};
  vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, refine_.pipeline);
  vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, refine_.layout, 0, 1, &refineSet_, 0, nullptr);
  vk.CmdPushConstants(cmd, refine_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pr), &pr);
  vk.CmdDispatch(cmd, groupsOf(e.width, 8), groupsOf(e.height, 8), 1);
  barrier(vk, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (ctx.graphicsQueue ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : 0u),
          VK_ACCESS_SHADER_READ_BIT);
  first_ = false;
  valid_ = true;
}

}  // namespace refrakt::analysis
