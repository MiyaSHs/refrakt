// SPDX-License-Identifier: MIT-0
#include "luma_pyramid.h"

#include <map>
#include <mutex>

#include "luma_down_spv.h"

namespace refrakt::analysis {

namespace {
struct PcDown { int32_t w, h; float iw, ih; uint32_t mode; };
std::mutex g_mutex;
std::map<std::pair<VkDevice, const void*>, std::weak_ptr<LumaPyramid>> g_pyramids;
}  // namespace

std::shared_ptr<LumaPyramid> LumaPyramid::acquire(const FrameContext& ctx) {
  const Vk* vk = vkFor(ctx);
  if (!vk) return nullptr;
  std::lock_guard lk(g_mutex);
  auto key = std::make_pair(ctx.device, static_cast<const void*>(ctx.providers));
  if (auto sp = g_pyramids[key].lock()) return sp;
  std::shared_ptr<LumaPyramid> sp(new LumaPyramid(vk));
  if (!sp->init()) return nullptr;
  g_pyramids[key] = sp;
  return sp;
}

LumaPyramid::LumaPyramid(const Vk* vk) : vk_(vk) {}

bool LumaPyramid::init() {
  sampler_ = createLinearClampSampler(*vk_);
  ok_ = sampler_ && createPipeline(*vk_, luma_down_spv, sizeof(luma_down_spv),
                                   {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                   sizeof(PcDown), pipe_);
  if (!ok_) alog("luma_pyramid: pipeline creation failed");
  return ok_;
}

LumaPyramid::~LumaPyramid() {
  grave_.flushAll();
  if (pool_) vk_->DestroyDescriptorPool(vk_->dev, pool_, nullptr);
  destroyImage(*vk_, img_);
  destroyPipeline(*vk_, pipe_);
  if (sampler_) vk_->DestroySampler(vk_->dev, sampler_, nullptr);
}

VkExtent2D LumaPyramid::levelExtent(uint32_t i) const {
  auto e = pyramidLevelExtent({frame_.width, frame_.height}, i);
  return {e.w, e.h};
}

bool LumaPyramid::rebuild(VkExtent2D frame, uint64_t frameIndex) {
  if (img_.image || pool_) {
    Image old = img_;
    VkDescriptorPool oldPool = pool_;
    const Vk* vk = vk_;
    grave_.add(frameIndex, [vk, old, oldPool]() mutable {
      if (oldPool) vk->DestroyDescriptorPool(vk->dev, oldPool, nullptr);
      destroyImage(*vk, old);
    });
    img_ = {};
    pool_ = VK_NULL_HANDLE;
  }
  levelSets_.clear();
  ++generation_;
  frame_ = frame;
  const Extent2 fe{frame.width, frame.height};
  const Extent2 b = pyramidBaseExtent(fe);
  const uint32_t n = pyramidLevelCount(fe);
  if (!createImage(*vk_, {b.w, b.h}, VK_FORMAT_R16_SFLOAT, n,
                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, img_)) {
    alog("luma_pyramid: image creation failed (%ux%u)", b.w, b.h);
    return false;
  }
  const uint32_t sets = kRing + n;
  pool_ = createPool(*vk_, sets, sets, sets, 0);
  if (!pool_) return false;
  DescWriter w;
  for (auto& s : firstSets_) {
    s = allocSet(*vk_, pool_, pipe_.setLayout);
    if (!s) return false;
  }
  for (uint32_t i = 1; i < n; ++i) {
    VkDescriptorSet s = allocSet(*vk_, pool_, pipe_.setLayout);
    if (!s) return false;
    w.sampled(s, 0, sampler_, levelView(i - 1));
    w.storageImage(s, 1, levelView(i));
    levelSets_.push_back(s);
  }
  w.flush(*vk_);
  ref_ = {img_.image, img_.full, VK_FORMAT_R16_SFLOAT, {b.w, b.h}, VK_IMAGE_LAYOUT_GENERAL};
  needLayout_ = true;
  return true;
}

bool LumaPyramid::record(FrameContext& ctx) {
  if (!ok_) return false;
  if (lastFrame_ == ctx.frameIndex) return valid();
  lastFrame_ = ctx.frameIndex;
  grave_.collect(ctx.frameIndex);
  if (!ctx.color.view || ctx.color.extent.width == 0 || ctx.color.extent.height == 0) return false;
  if (!valid() || ctx.color.extent.width != frame_.width || ctx.color.extent.height != frame_.height) {
    if (!rebuild(ctx.color.extent, ctx.frameIndex)) {
      destroyImage(*vk_, img_);
      return false;
    }
  }
  const Vk& vk = *vk_;
  VkCommandBuffer cmd = ctx.cmd;
  // Frame writes (copy / previous passes) before we read; previous readers of the pyramid
  // before we overwrite it.
  barrier(vk, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  if (needLayout_) {
    toGeneral(vk, cmd, img_.image, img_.mipLevels);
    needLayout_ = false;
  }
  VkDescriptorSet first = firstSets_[ctx.frameIndex % kRing];
  DescWriter w;
  w.sampled(first, 0, sampler_, ctx.color.view);
  w.storageImage(first, 1, levelView(0));
  w.flush(vk);

  vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_.pipeline);
  for (uint32_t i = 0; i < img_.mipLevels; ++i) {
    if (i > 0) computeToCompute(vk, cmd);
    const VkExtent2D e = levelExtent(i);
    PcDown pc{static_cast<int32_t>(e.width), static_cast<int32_t>(e.height), 1.0f / e.width, 1.0f / e.height,
              i == 0 ? 0u : 1u};
    VkDescriptorSet s = i == 0 ? first : levelSets_[i - 1];
    vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_.layout, 0, 1, &s, 0, nullptr);
    vk.CmdPushConstants(cmd, pipe_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vk.CmdDispatch(cmd, groupsOf(e.width, 8), groupsOf(e.height, 8), 1);
  }
  barrier(vk, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (ctx.graphicsQueue ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : 0u), VK_ACCESS_SHADER_READ_BIT);
  return true;
}

}  // namespace refrakt::analysis
