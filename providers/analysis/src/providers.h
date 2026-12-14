// SPDX-License-Identifier: MIT-0
#pragma once
#include <refrakt/provider.h>

#include "hud_logic.h"
#include "luma_pyramid.h"
#include "scene_cut_logic.h"

namespace refrakt::analysis {

// "luma_pyramid": output() = R16F mip chain (level 0 = half frame res), GENERAL layout.
class LumaPyramidProvider final : public Provider {
 public:
  std::string_view name() const override { return "luma_pyramid"; }
  bool init(FrameContext& ctx) override;
  void record(FrameContext& ctx) override;
  const ImageRef* output() const override { return valid_ ? &pyr_->ref() : nullptr; }
 private:
  std::shared_ptr<LumaPyramid> pyr_;
  bool valid_ = false;
};

// "scene_cut": scalar() = 1 on cut frames (CPU readback, 2 frames late);
// output() = 1x1 R32F, r = cut flag of THIS frame (for GPU consumers, no latency).
class SceneCutProvider final : public Provider {
 public:
  ~SceneCutProvider() override;
  std::string_view name() const override { return "scene_cut"; }
  bool init(FrameContext& ctx) override;
  void record(FrameContext& ctx) override;
  const ImageRef* output() const override { return valid_ ? &outRef_ : nullptr; }
  float scalar() const override { return scalar_; }
  float lastDistance() const { return lastDist_; }
  SceneCutParams params;
 private:
  bool rebuild(uint64_t frameIndex);
  static constexpr uint32_t kRing = 8;  // >= layer max frames in flight
  static constexpr uint32_t kReadback = 3;
  const Vk* vk_ = nullptr;
  std::shared_ptr<LumaPyramid> pyr_;
  Pipeline hist_{}, decide_{};
  Buffer histBuf_{}, stateBuf_{}, rbBuf_{};
  Image out_{};
  ImageRef outRef_{};
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet histSet_ = VK_NULL_HANDLE, decideSet_ = VK_NULL_HANDLE;
  uint64_t gen_ = 0;
  uint32_t level_ = 0;
  bool needInit_ = false, valid_ = false;
  float scalar_ = 0, lastDist_ = 0;
  Graveyard grave_;
};

// "hud_mask": output() = R8 mask at full frame resolution, 1 = static overlay,
// soft (feathered) on the HUD's anti-aliased rim, exactly 0 elsewhere (no
// dilation, so effects reach the HUD edge: no "no-fx halo").
class HudMaskProvider final : public Provider {
 public:
  ~HudMaskProvider() override;
  std::string_view name() const override { return "hud_mask"; }
  bool init(FrameContext& ctx) override;
  void record(FrameContext& ctx) override;
  const ImageRef* output() const override { return valid_ ? &maskRef_ : nullptr; }
  HudParams params;
 private:
  bool rebuild(VkExtent2D e, uint64_t frameIndex);
  static constexpr uint32_t kRing = 8;  // >= layer max frames in flight
  const Vk* vk_ = nullptr;
  VkSampler sampler_ = VK_NULL_HANDLE;
  Pipeline update_{}, refine_{};
  Image state_{}, chg_{}, alpha_{}, mask_{};
  Buffer counter_{};
  ImageRef maskRef_{};
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet updateSets_[kRing]{};
  VkDescriptorSet refineSet_ = VK_NULL_HANDLE;
  VkExtent2D ext_{};
  bool first_ = true, needInit_ = false, valid_ = false;
  Graveyard grave_;
};

}  // namespace refrakt::analysis
