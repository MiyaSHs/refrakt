// SPDX-License-Identifier: MIT-0
#include <cstring>

#include "providers.h"
#include "scene_decide_spv.h"
#include "scene_hist_spv.h"

namespace refrakt::analysis {

namespace {
constexpr uint32_t kHistMaxWidth = 480;  // 4K -> 480x270 histogram input
struct PcHist { int32_t w, h; };
struct PcDecide { float alpha, absThresh, relK, meanRate, minGap, initMean; uint32_t frameLo, slot; };
struct Readback { float cut, dist; uint32_t frameLo, valid; };
constexpr VkDeviceSize kHistBytes = (kHistBins + 1) * 4;
constexpr VkDeviceSize kStateBytes = (kHistBins + 4) * 4;
}  // namespace

bool SceneCutProvider::init(FrameContext& ctx) {
  vk_ = vkFor(ctx);
  if (!vk_) return false;
  pyr_ = LumaPyramid::acquire(ctx);
  if (!pyr_) return false;
  const bool ok =
      createPipeline(*vk_, scene_hist_spv, sizeof(scene_hist_spv),
                     {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, sizeof(PcHist),
                     hist_) &&
      createPipeline(*vk_, scene_decide_spv, sizeof(scene_decide_spv),
                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                     sizeof(PcDecide), decide_);
  if (!ok) alog("scene_cut: pipeline creation failed");
  return ok;
}

SceneCutProvider::~SceneCutProvider() {
  if (!vk_) return;
  grave_.flushAll();
  if (pool_) vk_->DestroyDescriptorPool(vk_->dev, pool_, nullptr);
  destroyBuffer(*vk_, histBuf_);
  destroyBuffer(*vk_, stateBuf_);
  destroyBuffer(*vk_, rbBuf_);
  destroyImage(*vk_, out_);
  destroyPipeline(*vk_, hist_);
  destroyPipeline(*vk_, decide_);
}

bool SceneCutProvider::rebuild(uint64_t frameIndex) {
  const Vk& vk = *vk_;
  // Buffers/1x1 image do not depend on resolution: create once, keep state across resizes.
  if (!out_.image) {
    if (!createBuffer(vk, kHistBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false,
                      histBuf_) ||
        !createBuffer(vk, kStateBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false,
                      stateBuf_) ||
        !createBuffer(vk, kReadback * sizeof(Readback), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, rbBuf_) ||
        !createImage(vk, {1, 1}, VK_FORMAT_R32_SFLOAT, 1, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                     out_)) {
      alog("scene_cut: resource creation failed");
      return false;
    }
    std::memset(rbBuf_.mapped, 0, kReadback * sizeof(Readback));
    outRef_ = {out_.image, out_.full, VK_FORMAT_R32_SFLOAT, {1, 1}, VK_IMAGE_LAYOUT_GENERAL};
    needInit_ = true;
  }
  if (pool_) {
    VkDescriptorPool old = pool_;
    const Vk* v = vk_;
    grave_.add(frameIndex, [v, old] { v->DestroyDescriptorPool(v->dev, old, nullptr); });
  }
  pool_ = createPool(vk, 2, 1, 1, 4);
  if (!pool_) return false;
  histSet_ = allocSet(vk, pool_, hist_.setLayout);
  decideSet_ = allocSet(vk, pool_, decide_.setLayout);
  if (!histSet_ || !decideSet_) return false;
  const VkExtent2D fe = pyr_->frameExtent();
  level_ = pyramidLevelForWidth({fe.width, fe.height}, kHistMaxWidth);
  DescWriter w;
  w.sampled(histSet_, 0, pyr_->sampler(), pyr_->levelView(level_));
  w.storageBuffer(histSet_, 1, histBuf_.buffer, kHistBytes);
  w.storageBuffer(decideSet_, 0, histBuf_.buffer, kHistBytes);
  w.storageBuffer(decideSet_, 1, stateBuf_.buffer, kStateBytes);
  w.storageImage(decideSet_, 2, out_.full);
  w.storageBuffer(decideSet_, 3, rbBuf_.buffer, kReadback * sizeof(Readback));
  w.flush(vk);
  gen_ = pyr_->generation();
  return true;
}

void SceneCutProvider::record(FrameContext& ctx) {
  valid_ = false;
  scalar_ = 0;
  if (!vk_ || !pyr_ || !pyr_->record(ctx)) return;
  grave_.collect(ctx.frameIndex);
  if (gen_ != pyr_->generation() || !pool_) {
    if (!rebuild(ctx.frameIndex)) return;
  }
  const Vk& vk = *vk_;
  VkCommandBuffer cmd = ctx.cmd;

  // CPU result of frame f-2 (assumes <= 2 frames in flight, like the rest of the chain).
  if (ctx.frameIndex >= 2) {
    const uint64_t want = ctx.frameIndex - 2;
    if (!rbBuf_.coherent) {
      VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
      r.memory = rbBuf_.memory;
      r.size = VK_WHOLE_SIZE;
      vk.InvalidateMappedMemoryRanges(vk.dev, 1, &r);
    }
    const auto* rb = static_cast<const Readback*>(rbBuf_.mapped) + (want % kReadback);
    if (rb->valid && rb->frameLo == static_cast<uint32_t>(want)) {
      scalar_ = rb->cut;
      lastDist_ = rb->dist;
    }
  }

  if (needInit_) {
    toGeneral(vk, cmd, out_.image, 1);
    vk.CmdFillBuffer(cmd, stateBuf_.buffer, 0, VK_WHOLE_SIZE, 0);
    needInit_ = false;
  }
  barrier(vk, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
  vk.CmdFillBuffer(cmd, histBuf_.buffer, 0, VK_WHOLE_SIZE, 0);
  barrier(vk, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

  const VkExtent2D le = pyr_->levelExtent(level_);
  PcHist ph{static_cast<int32_t>(le.width), static_cast<int32_t>(le.height)};
  vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hist_.pipeline);
  vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hist_.layout, 0, 1, &histSet_, 0, nullptr);
  vk.CmdPushConstants(cmd, hist_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ph), &ph);
  vk.CmdDispatch(cmd, groupsOf(le.width, 16), groupsOf(le.height, 16), 1);
  computeToCompute(vk, cmd);

  PcDecide pd{params.alpha, params.absThresh, params.relK, params.meanRate, params.minGap, params.initMean,
              static_cast<uint32_t>(ctx.frameIndex), static_cast<uint32_t>(ctx.frameIndex % kReadback)};
  vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, decide_.pipeline);
  vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, decide_.layout, 0, 1, &decideSet_, 0, nullptr);
  vk.CmdPushConstants(cmd, decide_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pd), &pd);
  vk.CmdDispatch(cmd, 1, 1, 1);
  barrier(vk, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (ctx.graphicsQueue ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : 0u) | VK_PIPELINE_STAGE_HOST_BIT,
          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_HOST_READ_BIT);
  valid_ = true;
}

}  // namespace refrakt::analysis
