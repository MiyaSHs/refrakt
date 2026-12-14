// SPDX-License-Identifier: MIT-0
// Shared R16F luma mip chain. One instance per (device, ProviderSet) so that
// luma_pyramid, scene_cut and hud_mask record it only once per frame.
#pragma once
#include "pyramid_logic.h"
#include "vk_util.h"

#include <memory>

namespace refrakt::analysis {

class LumaPyramid {
 public:
  static std::shared_ptr<LumaPyramid> acquire(const FrameContext& ctx);
  ~LumaPyramid();

  // Records the pyramid for ctx.frameIndex unless already recorded. Returns valid().
  bool record(FrameContext& ctx);
  bool valid() const { return img_.image != VK_NULL_HANDLE; }

  // Changes whenever the images are recreated: consumers must rebuild descriptor sets.
  uint64_t generation() const { return generation_; }
  uint32_t levels() const { return img_.mipLevels; }
  VkExtent2D levelExtent(uint32_t i) const;
  VkImageView levelView(uint32_t i) const { return img_.mips.empty() ? img_.full : img_.mips[i]; }
  VkSampler sampler() const { return sampler_; }
  VkExtent2D frameExtent() const { return frame_; }
  const ImageRef& ref() const { return ref_; }   // full chain, R16F, GENERAL, extent = level 0
  Graveyard& graveyard() { return grave_; }

 private:
  explicit LumaPyramid(const Vk* vk);
  bool init();
  bool rebuild(VkExtent2D frame, uint64_t frameIndex);

  static constexpr uint32_t kRing = 8;  // >= layer max frames in flight (FrameContext::framesInFlight <= 8)
  const Vk* vk_;
  Pipeline pipe_{};
  VkSampler sampler_ = VK_NULL_HANDLE;
  Image img_{};
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet firstSets_[kRing]{};
  std::vector<VkDescriptorSet> levelSets_;
  VkExtent2D frame_{};
  ImageRef ref_{};
  uint64_t generation_ = 0;
  uint64_t lastFrame_ = UINT64_MAX;
  bool needLayout_ = false;
  bool ok_ = false;
  Graveyard grave_;
};

}  // namespace refrakt::analysis
