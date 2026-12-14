// SPDX-License-Identifier: MIT-0
// "taa" and "stabilize" effects (Stage::Temporal). One class, two kinds:
// both use the same descriptor layout and ping-pong history; they differ in
// shader and parameters.
#pragma once

#include "temporal_glue.h"
#include "temporal_logic.h"

#include <array>

namespace refrakt::temporal {

class TemporalEffect final : public Effect {
 public:
  explicit TemporalEffect(Kind kind);
  ~TemporalEffect() override;

  const EffectInfo& info() const override { return info_; }
  bool init(FrameContext& ctx) override;
  void setParam(std::string_view name, float v) override;
  void record(FrameContext& ctx) override;
  void resize(VkExtent2D) override { tracker_.forceReset(); }

 private:
  static constexpr uint32_t kRing = 8;   // descriptor sets per pass (> frames in flight)

  bool createPipeline(const uint32_t* words, size_t bytes, VkPipelineLayout layout,
                      VkPipeline* out);
  void destroy();

  Kind kind_;
  MotionProfile lastProfile_ = MotionProfile::Estimated;
  EffectInfo info_;
  ParamBlock params_;
  HistoryTracker tracker_;

  VkDevice device_ = VK_NULL_HANDLE;
  VkPipelineCache pcache_ = VK_NULL_HANDLE;  // core ShaderCache pipeline cache
  const DeviceDispatch* vk_ = nullptr;
  VkSampler sampler_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout mainSetLayout_ = VK_NULL_HANDLE, resolveSetLayout_ = VK_NULL_HANDLE;
  VkPipelineLayout mainLayout_ = VK_NULL_HANDLE, resolveLayout_ = VK_NULL_HANDLE;
  VkPipeline mainPipe_ = VK_NULL_HANDLE, resolvePipe_ = VK_NULL_HANDLE;
  VkDescriptorPool descPool_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kRing> mainSets_{}, resolveSets_{};
  uint32_t ring_ = 0;

  std::array<VkImage, 2> lastHistory_{};   // detects re-created pool images
  uint64_t historyGen_ = 0;
  bool warnedNoPool_ = false;
};

// No-op; call once from the layer if the static library is not link_whole'd.
void registerTemporalEffects();

}  // namespace refrakt::temporal
