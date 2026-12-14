// SPDX-License-Identifier: MIT-0
// Provider "motion": RG16F px offsets current -> previous at working resolution
// (output) + forward/backward consistency confidence R16F 0..1 (output2).
#pragma once

#include <array>
#include <chrono>
#include <memory>
#include <map>
#include <utility>
#include <vector>

#include "device_state.h"
#include "motion_math.h"
#include "refrakt/frame.h"
#include "refrakt/provider.h"

namespace refrakt::motion {

enum class Backend { Auto, Nvof, Compute };

struct Img {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  Dim dim;
};

struct Pipe {
  VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipe = VK_NULL_HANDLE;
};

// Settings read from the environment at init (see README).
struct Settings {
  Backend backend = Backend::Auto;
  uint32_t lumaDivEnv = 0;       // REFRAKT_MOTION_LUMA_DIV (0 = by backend)
  uint32_t gridWant = 4;         // REFRAKT_MOTION_NVOF_GRID
  uint32_t perf = 2;             // REFRAKT_MOTION_NVOF_PERF (VkOpticalFlowPerformanceLevelNV)
  bool hints = false;            // REFRAKT_MOTION_NVOF_HINT
  bool cost = false;             // REFRAKT_MOTION_NVOF_COST
  float costScale = 128.0f;      // REFRAKT_MOTION_NVOF_COST_SCALE
  bool sameFrame = true;         // REFRAKT_MOTION_SAMEFRAME
  int smooth = -1;               // REFRAKT_MOTION_SMOOTH (-1 = NVOF on, compute off)
  bool texConf = true;           // REFRAKT_MOTION_TEXCONF
  bool cellConfOut = false;      // REFRAKT_MOTION_CONF_OUT=cell
  float texLo = 0.008f, texHi = 0.03f;  // REFRAKT_MOTION_TEX_LO / _HI
  // backend = auto: leave same-frame NVOF for compute when its measured same-frame
  // stall p95 (last kStallRing frames) stays above min(autoMaxStallMs,
  // autoStallFrac x frame interval) for two log windows; re-probe NVOF every
  // autoProbeS seconds. REFRAKT_MOTION_AUTO_MAX_STALL_MS / ini auto_max_stall_ms
  // (cap, 0 = never leave NVOF), _AUTO_STALL_FRAC / auto_stall_frac,
  // _AUTO_PROBE_S / auto_probe_s (0 = no re-probe).
  float autoMaxStallMs = 4.0f;
  float autoStallFrac = 0.25f;
  float autoProbeS = 0.0f;  // re-probe hangs the frame in the gamescope hook (2026-12-10); off until fixed
};

// Everything that depends on the working extent.
struct Resources {
  Dim work, luma;
  uint32_t lumaDiv = 2;
  bool nvof = false;      // NVOF images/sessions present
  bool compute = false;   // fallback pyramid/flows present
  bool needsInitLayout = true;
  Dim grid;               // flow grid (NVOF output grid or compute block grid at level 0)
  float cellPx = 4.0f;    // luma px per grid cell

  std::array<Img, 2> lumaL0;                    // r16f, ping-pong by serial parity
  Img motion, conf;                             // outputs
  Img dummyR8;                                  // bound when NVOF luma absent
  Img dummyU8;                                  // R8_UINT, bound when no NVOF cost
  // compute fallback
  std::vector<Dim> levels;
  std::array<std::vector<Img>, 2> pyr;          // [pp][level], level 0 aliases lumaL0 (not owned)
  std::vector<Img> flowF, flowB;                // per level block grids
  VkBuffer gmBuf = VK_NULL_HANDLE;
  VkDeviceMemory gmMem = VK_NULL_HANDLE;
  // NVOF
  bool cost = false, hints = false;
  std::array<Img, 2> ofLuma;
  std::vector<Img> ofFlow;                      // per session (SFIXED5)
  std::array<Img, 2> ofFlowI;                   // R16G16_SINT copies: [0] fwd, [1] bwd
  std::array<Img, 2> ofFlowF;                   // converted RG16F: [0] fwd, [1] bwd
  std::array<Img, 2> ofCost;                    // cost of sessions 0/1 (forward at parity 0/1)
  std::vector<VkOpticalFlowSessionNV> sessions;
  // confidence / smoothing (both backends)
  Img cellConf, smF, smB;
  VkBuffer smBuf = VK_NULL_HANDLE;
  VkDeviceMemory smMem = VK_NULL_HANDLE;

  VkDescriptorPool pool = VK_NULL_HANDLE;
  std::map<std::pair<VkImageView, uint32_t>, VkDescriptorSet> lumaSets;  // (colour view, slot)
  std::array<std::vector<VkDescriptorSet>, 2> pyrSets;        // [pp][level-1]
  std::array<std::vector<VkDescriptorSet>, 2> gmSets;         // [pp][level]
  VkDescriptorSet gmPickSet = VK_NULL_HANDLE;
  std::array<std::array<std::vector<VkDescriptorSet>, 2>, 2> bmSets;  // [pp][dir][level]
  VkDescriptorSet convertSet = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, 2> cellConfSets{}, smoothSets{}, finalSets{};  // [parity]
};

class MotionProvider final : public Provider {
 public:
  MotionProvider();
  ~MotionProvider() override;
  std::string_view name() const override { return "motion"; }
  bool init(FrameContext& ctx) override;
  void record(FrameContext& ctx) override;
  const ImageRef* output() const override { return valid_ ? &outMotion_ : nullptr; }
  const ImageRef* output2() const override { return valid_ ? &outConf_ : nullptr; }
  // MotionSource (refrakt/provider.h) of the current output.
  float scalar() const override { return valid_ ? float(source_) : 0.0f; }

 private:
  static constexpr uint32_t kPreRing = 8;    // luma prologue command buffers
  static constexpr uint32_t kQuerySlots = 16;
  static constexpr uint32_t kQueriesPerSlot = 4;  // 0 luma done, 1 OF result copied, 2/3 OF start/end

  bool createPipelines();
  bool createResources(Dim work, uint32_t queueFamily);
  bool createNvof(Resources& r);
  bool createBuffer(VkBuffer& buf, VkDeviceMemory& mem, VkDeviceSize size);
  void destroyResources(Resources& r);
  bool createImage(Img& img, VkFormat fmt, Dim d, VkImageUsageFlags usage,
                   uint32_t ofUsage = 0);
  void destroyImage(Img& img);
  bool allocSets(Resources& r);
  VkDescriptorSet lumaSet(VkImageView colorView, uint32_t slot);
  const Pipe* lumaPipe(VkFormat colorFormat);
  bool smoothOn() const;
  bool cellConfOn() const { return smoothOn() || settings_.cellConfOut; }

  void barrier(VkCommandBuffer cmd, VkPipelineStageFlags src = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  void initLayouts(VkCommandBuffer cmd);
  void recordLuma(VkCommandBuffer cmd, const FrameContext& ctx, uint32_t slot, bool writeOf);
  void recordCompute(VkCommandBuffer cmd, uint32_t slot, bool history);
  void recordPost(VkCommandBuffer cmd, uint32_t parity);   // cell confidence + smoothing
  void recordFinal(VkCommandBuffer cmd, uint32_t parity, bool valid);
  void recordConsume(VkCommandBuffer cmd, uint32_t parity, int stallQuery);
  bool recordOfJob(uint64_t serial, uint32_t slot, uint32_t qslot);
  VkCommandBuffer acquirePreCmd(uint64_t serial);
  bool sceneCut(FrameContext& ctx) const;
  void switchToCompute(const char* why);
  void timingsBefore(VkCommandBuffer cmd, uint32_t qslot);  // read old results, reset slot
  void writeTs(VkCommandBuffer cmd, VkPipelineStageFlagBits stage, uint32_t qslot, uint32_t q);
  void publishStatus(bool sameFrame);

  std::shared_ptr<DeviceState> ds_;
  VkDevice dev_ = VK_NULL_HANDLE;
  Settings settings_;
  uint32_t lumaDiv_ = 2;
  uint32_t gridPx_ = 4;
  bool useNvof_ = false;
  int source_ = 0;  // MotionSource of the last published frame
  uint32_t queueFamily_ = 0;

  Pipe lumaRgba16f_, lumaRgb10a2_, lumaRgba8_, pyrDown_, gmSad_, gmPick_, blockMatch_,
      convert_, final_, cellConf_, smooth_;
  VkSampler linear_ = VK_NULL_HANDLE, nearest_ = VK_NULL_HANDLE;

  std::unique_ptr<Resources> res_;
  std::vector<std::pair<std::unique_ptr<Resources>, int>> graveyard_;  // deferred destroy

  // NVOF sync
  VkSemaphore mainTL_ = VK_NULL_HANDLE, ofTL_ = VK_NULL_HANDLE;
  VkCommandPool ofPool_ = VK_NULL_HANDLE;
  std::array<VkCommandBuffer, 3> ofCmds_{};
  std::array<uint64_t, 3> ofCmdSerial_{};       // serial last submitted from that slot (0 = none)
  ProviderSync sync_;
  bool syncRegistered_ = false;
  uint64_t lastJobSerial_ = 0;                  // OF job recorded for this serial (0 = none)
  bool lastJobLate_ = false;                    // that job is consumed by the next frame
  uint64_t lastSubmittedOf_ = 0;                // newest OF serial known to be on the queue
  bool awaitingCollect_ = false;
  int missedCollects_ = 0;
  // same-frame prologue (frame queue family)
  VkCommandPool prePool_ = VK_NULL_HANDLE;
  uint32_t prePoolFamily_ = UINT32_MAX;
  std::array<VkCommandBuffer, kPreRing> preCmds_{};
  std::array<uint64_t, kPreRing> preSerial_{};
  bool lastSameFrame_ = false;
  int loggedMode_ = -1;                         // last logged backend/latency mode

  // GPU timings
  VkQueryPool qpool_ = VK_NULL_HANDLE;
  std::array<uint32_t, kQuerySlots> qFlags_{};  // bit0 q0, bit1 q1, bit2 q2+q3 written
  double ofSum_ = 0, stallSum_ = 0;
  uint32_t ofN_ = 0, stallN_ = 0;
  float ofAvg_ = -1, stallAvg_ = -1;
  static constexpr uint32_t kStallRing = 240;    // per-frame same-frame stall samples (ms)
  std::array<float, kStallRing> stallRing_{};
  uint32_t stallRingN_ = 0, stallRingPos_ = 0;
  float stallP50_ = -1, stallP95_ = -1;
  uint32_t stallOver_ = 0;                       // consecutive windows above autoMaxStallMs
  uint32_t lateFrames_ = 0;                      // auto: consecutive frames without the same-frame split
  const char* wantCompute_ = nullptr;            // auto rule: switch at the next record()
  std::array<float, kStallRing> intRing_{};      // CPU interval between record() calls (ms)
  uint32_t intRingN_ = 0, intRingPos_ = 0;
  std::chrono::steady_clock::time_point lastRecordT_{}, probeAt_{};
  bool autoFellBack_ = false;                    // auto rule switched to compute; re-probe pending
  float stallLimitMs_ = -1;                      // current auto limit

  uint64_t serial_ = 0;
  uint64_t lastLumaSerial_ = 0;                 // serial whose luma is in the ring
  bool valid_ = false;
  ImageRef outMotion_{}, outConf_{};
};

}  // namespace refrakt::motion
