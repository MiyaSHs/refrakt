// SPDX-License-Identifier: MIT-0
// "depth" provider: hands a downscaled copy of the frame to refraktd and
// guided-upsamples the returned inverse depth (1 frame late) to the working
// resolution. Output: R16F, 0..1, 1 = near, GENERAL layout. No output (nullptr)
// until the first result arrives or while the daemon is not running.
#pragma once
#include <vulkan/vulkan.h>

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "depth_client.h"
#include "depth_rate_logic.h"
#include "depth_temporal_logic.h"
#include "refrakt/frame.h"
#include "refrakt/provider.h"
#include "vk_glue.h"

namespace refrakt {
class ConfigWatcher;
}

namespace refrakt::depth {

class DepthProvider final : public Provider {
 public:
  ~DepthProvider() override;
  std::string_view name() const override { return "depth"; }
  bool init(FrameContext& ctx) override;
  void record(FrameContext& ctx) override;
  const ImageRef* output() const override { return hasDepth_ ? &out_ : nullptr; }
  // "depth.2": per-pixel UNCERTAINTY of the estimated depth (R16F 0..1, 0 = reliable,
  // working res): high at ambiguous silhouettes, sub-texel detail (fence mesh, wires,
  // foliage), mildly in textureless areas. Uncertainty rather than confidence so a
  // missing map (black dummy, engine depth) means "reliable" ([depth] refine).
  const ImageRef* output2() const override { return hasDepth_ ? &confOut_ : nullptr; }

 private:
  static constexpr uint32_t kSlots = 2;
  static constexpr uint32_t kRing = 8;  // descriptor sets per pipeline, reused round-robin

  struct Fn;
  struct Img {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    bool initialized = false;
  };
  enum class Slot : uint8_t { Free, InFlight, Ready };

  bool loadFunctions();
  bool createPipelines();
  bool rebuild(FrameContext& ctx, bool hostTransport);
  void destroySized();
  void destroyAll();
  bool createImage(Img& img, VkFormat fmt, VkExtent2D ext, VkImageUsageFlags usage);
  void destroyImage(Img& img);
  int32_t memoryType(uint32_t bits, VkMemoryPropertyFlags want) const;
  bool createExchange(bool hostTransport);
  bool createTfBuffer();
  void startClient();
  void transition(VkCommandBuffer cmd, Img& img);
  void updateSettings(bool force = false);
  void recordTemporal(FrameContext& ctx, uint32_t ri);
  void recordTemporalFilter(FrameContext& ctx, uint32_t ri);
  void recordWarp(FrameContext& ctx, uint32_t ri, uint32_t statSlot, const ImageRef* mot, const ImageRef* conf);
  void recordCatchupAccumulate(FrameContext& ctx, const ImageRef* mot);
  void recordCatchupResample(FrameContext& ctx, uint32_t slot);
  VkDescriptorSet writeCuSet(VkImageView motion, VkImageLayout motionLayout, uint32_t slot, VkImageView guide);
  bool createStatsBuffer();
  WarpStats readWarpStats(const FrameContext& ctx);
  void noteRate(const FrameContext& ctx);
  void noteLatency(const FrameContext& ctx, uint32_t lag, float ms);

  std::unique_ptr<Fn> fn_;
  VkHost host_{};
  VkDevice dev_ = VK_NULL_HANDLE;
  VkPipelineCache pcache_ = VK_NULL_HANDLE;  // core ShaderCache pipeline cache

  // pipelines
  VkDescriptorSetLayout dslDown_ = VK_NULL_HANDLE, dslUp_ = VK_NULL_HANDLE;
  VkPipelineLayout plDown_ = VK_NULL_HANDLE, plUp_ = VK_NULL_HANDLE;
  VkPipeline pDown_ = VK_NULL_HANDLE, pUp_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout dslTmp_ = VK_NULL_HANDLE;
  VkPipelineLayout plTmp_ = VK_NULL_HANDLE;
  VkPipeline pTmp_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kRing> setsTmp_{};
  // [depth] temporal: model-resolution filter (tstats -> tsolve -> tblend)
  VkDescriptorSetLayout dslTf_ = VK_NULL_HANDLE;
  VkPipelineLayout plTf_ = VK_NULL_HANDLE;
  VkPipeline pTstats_ = VK_NULL_HANDLE, pTsolve_ = VK_NULL_HANDLE, pTblend_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kRing> setsTf_{};
  // [depth] rate_hz: warp of the filtered depth between results (depth_warp.comp)
  VkDescriptorSetLayout dslWarp_ = VK_NULL_HANDLE;
  VkPipelineLayout plWarp_ = VK_NULL_HANDLE;
  VkPipeline pWarp_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kRing> setsWarp_{};
  // [depth] catchup: bring each result from its source frame to the frame that uses it
  // (depth_catchup.comp): per slot, the offset to the slot's source frame, accumulated
  // with the motion provider while the request is in flight (RG32F, model px, ping-pong)
  static constexpr uint32_t kCuSets = kRing * (kSlots + 1);
  VkDescriptorSetLayout dslCu_ = VK_NULL_HANDLE;
  VkPipelineLayout plCu_ = VK_NULL_HANDLE;
  VkPipeline pCu_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kCuSets> setsCu_{};
  uint32_t cuSet_ = 0;
  // [depth] edge_radius: wide near/far window at model res (depth_nearfar.comp)
  VkDescriptorSetLayout dslNf_ = VK_NULL_HANDLE;
  VkPipelineLayout plNf_ = VK_NULL_HANDLE;
  VkPipeline pNf_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kRing> setsNf_{};
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kRing> setsDown_{}, setsUp_{};
  VkSampler sampler_ = VK_NULL_HANDLE;

  // size-dependent
  VkExtent2D colorExt_{0, 0};
  uint32_t mw_ = 0, mh_ = 0;  // model resolution
  bool host_transport_ = false;
  VkBuffer xbuf_ = VK_NULL_HANDLE;
  VkDeviceMemory xmem_ = VK_NULL_HANDLE;
  VkDeviceSize xsize_ = 0, xalloc_ = 0;
  uint8_t* xmap_ = nullptr;  // host transport: mapped Vulkan buffer
  uint8_t* shm_ = nullptr;   // host transport: memfd mapping shared with the daemon
  int memfd_ = -1;
  uint64_t inOff_[RDP_MAX_SLOTS] = {}, outOff_[RDP_MAX_SLOTS] = {};
  std::array<VkEvent, kSlots> events_{};
  std::array<Slot, kSlots> slots_{};
  std::array<uint64_t, kSlots> slotId_{};
  Img low_, full_, conf_, nf_;
  ImageRef confOut_{};
  RefineSettings refine_;
  Img guide_[2];       // colour each result was computed from; guideIdx_ = newest, other = previous
  uint32_t guideIdx_ = 0;
  Img tfHist_[2];      // [depth] temporal history at model res: RG16F (depth, sample count)
  uint32_t tfIdx_ = 0;
  bool tfValid_ = false;
  VkBuffer tfBuf_ = VK_NULL_HANDLE;  // alignment params + per-workgroup partial sums
  VkDeviceMemory tfMem_ = VK_NULL_HANDLE;
  uint32_t tfGroups_ = 0;
  TemporalFilterSettings tf_;
  // adaptive rate: warp statistics, host-visible ring read back kStatRing-safe frames late
  static constexpr uint32_t kStatRing = 16;
  VkBuffer statBuf_ = VK_NULL_HANDLE;
  VkDeviceMemory statMem_ = VK_NULL_HANDLE;
  uint32_t* statMap_ = nullptr;
  std::array<bool, kStatRing> statWarp_{};  // that record() ran the warp pass
  uint64_t statRecFresh_ = 0;               // record() count of the last consumed result
  // While warping, tfHist_[tfIdx_] / guide_[guideIdx_] stay the keyframe (last filtered
  // result + its colour) and the warped copies live in the other halves; offImg_ holds
  // the accumulated offset to the keyframe (RG32F, model px, ping-pong).
  Img offImg_[2];
  Img cuOff_[kSlots][2];  // [depth] catchup offsets per slot (rebuild() creates 2 slots' worth)
  static_assert(kSlots == 2);
  std::array<uint32_t, kSlots> cuIdx_{}, cuFrames_{};  // newest half, frames accumulated
  std::array<bool, kSlots> cuOk_{};                    // motion was available on every frame since submit
  Img cuLow_, cuGuide_;  // resampled result + guide, copied back into low_ / guide_
  bool catchup_ = true;
  uint32_t cuResamples_ = 0, cuSkipped_ = 0;  // for the periodic rate log
  // device-local accumulator for the warp statistics (global atomics on host-visible
  // memory cross PCIe: ~0.2 ms per frame); copied into the host ring slot after the dispatch
  VkBuffer statDev_ = VK_NULL_HANDLE;
  VkDeviceMemory statDevMem_ = VK_NULL_HANDLE;
  uint32_t offIdx_ = 0;
  bool warping_ = false;
  RateSettings rate_;
  RateController rateCtl_;
  float rateCapLast_ = -1.f;  // effective rate last frame ([general] fps_target cap applied)
  double lastTime_ = -1.0;
  // counters for the periodic log
  uint32_t rateFrames_ = 0, rateSubmits_ = 0, rateWarps_ = 0;
  std::array<uint32_t, 7> rateWhy_{};
  double rateMsSum_ = 0.0, lastRateLog_ = -1.0;  // < 0: no window started yet
  double statHoles_ = 0.0, statConf_ = 0.0, statMv_ = 0.0;
  uint32_t statN_ = 0;
  // temporal smoothing ([depth] smooth): ping-pong history at working resolution
  Img smooth_[2];
  uint32_t smoothIdx_ = 0;
  bool smoothValid_ = false;
  TemporalSettings ts_;
  std::unique_ptr<ConfigWatcher> cfg_;
  ImageRef out_{};
  bool hasDepth_ = false;
  bool off_ = false;  // [depth] enabled = false: no refraktd requests (panel "AI depth" switch)
  uint64_t ring_ = 0;
  bool warnedFormat_ = false, broken_ = false;
  std::string fileLoaded_;  // path of the depth file in the slots (file mode)
  bool fileMode_ = false;  // $REFRAKT_DEPTH_FILE: fixed depth from a .npy (debug / QA)
  bool loadDepthFile(const char* path);

  // latency stats: frames between handing a frame to refraktd and using its depth
  std::vector<uint32_t> lagFrames_;
  std::vector<float> daemonMs_;
  std::array<float, kSlots> slotMs_{};
  std::array<float, kSlots> slotFar_{};  // rdp_done.far_ratio per slot
  SceneScale scene_;                     // -> depth.2 G (fog scene scale)
  uint32_t busyReplies_ = 0;
  double lastStatLog_ = 0;

  DepthClient client_;
};

}  // namespace refrakt::depth
