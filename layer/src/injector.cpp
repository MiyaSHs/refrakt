// SPDX-License-Identifier: MIT-0
// Injector mode: engine depth capture, depth provider override, recorder,
// hybrid calibration. See injector.h and inj_logic.h.
//
// Depth capture (ideas from the user's own parallax-cap layer, rewritten):
//  * vkCreateImage: depth-format 2D images get TRANSFER_SRC|SAMPLED (retry as
//    the app asked if that fails) and are tracked.
//  * Every render pass (classic or dynamic rendering) counts its draws against
//    its depth attachment; at submit the passes fold into per-frame stats
//    (frame draws, biggest pass, render area of the biggest pass).
//  * At present the main scene depth is picked (inj_logic pickMainDepth) with
//    a 3-present hysteresis. From then on, in the game's own command buffers:
//      - at the end of every pass on that image carrying >= 1/2 of last frame's
//        biggest pass, vkCmdCopyImage into our copy image (same format/samples;
//        the last such pass of the frame wins), and
//      - before a clear of that image (vkCmdClearDepthStencilImage, LOAD_OP_CLEAR)
//        when nothing was copied since the previous clear.
//    Copying is state-free (no pipeline/descriptor binds in the game's cb).
//  * At present (our own submission on the present queue, waiting on the app's
//    semaphores): compute resolve copy -> raw z R32F + inverse depth R16F
//    (MSAA: nearest sample; dynamic resolution: render area stretched), a
//    sparse probe for the reversed-Z vote + normalisation (2 Hz), and when
//    REFRAKT_RECORD is set, the recorder copies (presented colour of the same
//    frame + raw z) every REFRAKT_RECORD_EVERY seconds.
//
// Recorder (REFRAKT_RECORD=dir):
//  * REFRAKT_RECORD_EVERY=s (default 2; 0 = every frame), REFRAKT_RECORD_MAX=n,
//    REFRAKT_RECORD_TRIGGER=path: record only while that file exists and its
//    first byte is not '0' (checked at most every 20 ms; each off->on edge
//    starts a new "clip"). REFRAKT_RECORD_BURST=n (default 2 when EVERY=0,
//    else 1): a burst of n consecutive frames starts only when n staging slots
//    are free, so consecutive pairs survive a slow disk; frames that find no
//    slot are dropped whole and counted ("dropped" in frames.jsonl).
//    REFRAKT_RECORD_RING=n staging slots (default 2 * burst, >= 2): every slot
//    holds one complete frame (colour + depth + targets), so a written frame
//    never mixes data of two frames.
//  * Colour targets, recorded raw next to colour/depth (same frame):
//      REFRAKT_RECORD_MV=1: velocity-buffer candidates (inj_logic scoreMv):
//        2-channel / velocity-like colour images at the main depth's extent,
//        scored on evidence gathered in the game's command buffers: drawn in a
//        pass whose depth attachment is the main depth, written by shaders,
//        transitioned write -> read in the same (or an adjacent) barrier call
//        as a main-depth read (the TAA / upscaler signature: depth + colour +
//        MV read together). The top REFRAKT_RECORD_MV_TOP (3) are copied at
//        every write -> read barrier and at the end of every pass drawing them
//        (last copy of the frame wins), files f<frame>.mv<rank>.raw.
//      REFRAKT_RECORD_GBUFFER=1: every colour attachment of the frame's biggest
//        pass on the main depth (the geometry pass, MRT), copied at the end of
//        passes on main depth with >= 1/2 of last frame's draws of that pass,
//        files f<frame>.gbuf<attachment index>.raw.
//    Their images get TRANSFER_SRC (retried as the app asked on failure; such
//    images are then never candidates). Any failure turns the targets off, never
//    the game.
#include <refrakt/cnum.h>
#include "injector.h"

#include "cam_logic.h"
#include "jitter_logic.h"
#include "engine_profile.h"
#include "inj_logic.h"
#include "logic.h"

#include <refrakt/config.h>
#include <refrakt/log.h>
#include <refrakt/provider.h>

#include "depth_probe.h"
#include "depth_calib.h"
#include "engine_motion.h"
#include "gbuf_decode.h"
#include "gbuf_fit.h"
#include "gbuf_solve.h"
#include "depth_resolve_ms.h"
#include "depth_resolve_ss.h"

#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cstdarg>
#include <span>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <unistd.h>
#include <map>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>

namespace refrakt::layer::inj {

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kSlots = 4;
// REDengine 4 G-buffer attachment indices of the geometry pass (Cyberpunk 2077 2.x, docs/engine-profiles.md
// "REDengine G-buffer"): att 0 base colour, att 1 world normal, att 2 metal/rough/class/emissive
constexpr int kRedNormalAtt = 1, kRedMaterialAtt = 2, kRedBaseAtt = 0;
constexpr uint32_t kGridW = 64, kGridH = 36, kGridN = kGridW * kGridH;
constexpr uint64_t kRetireAfter = 240;  // presents before a retired target is destroyed

const char* procName() {
  static const std::string n = selfProcessName();  // survives Wine's argv rewrite
  return n.empty() ? "game" : n.c_str();
}

// Engine camera search (engine-reproject motion): REFRAKT_CAMERA=0|1 wins; else on
// when [provider.motion] backend / REFRAKT_MOTION_BACKEND is engine-reproject, or
// for known Source engine processes under Proton (isSourceAutoCameraProcess) unless the
// backend is set to something else.
bool camEnabled() {
  static const bool on = [] {
    if (const char* e = std::getenv("REFRAKT_CAMERA"); e && *e) return std::strcmp(e, "0") != 0;
    std::string b;
    if (const char* e = std::getenv("REFRAKT_MOTION_BACKEND"); e && *e) b = e;
    else if (auto c = refrakt::loadConfigFile(refrakt::defaultConfigPath()))
      if (auto v = c->get("provider.motion", "backend")) b = *v;
    if (b == "engine-reproject") return true;
    return (b.empty() || b == "auto") && isSourceAutoCameraProcess(procName());
  }();
  return on;
}

// Projection jitter for Source games (engine_jitter, default off): sub-pixel
// viewport shift of the 3D draws of the main depth pass (depth test on), removed
// again by engine-reproject (unjittered motion) and handed to the temporal
// effects as FrameContext::jitter. Changes the game's own rendering; single
// player only (off when the command line connects to a server).
struct JitterSettings {
  bool on = false;          // hooks installed (mode on or auto, not online)
  JitterMode mode = JitterMode::Auto;  // auto: only while a temporal effect is in the chain (jitter_logic.h)
  bool phasesSet = false;   // engine_jitter_phases given: no automatic phase count
  uint32_t phases = 8;
  std::string toggleFile;  // REFRAKT_JITTER_TOGGLE: jitter only while it does not start with '0' (A/B tests)
};

bool cmdlineConnects() {
  FILE* f = std::fopen("/proc/self/cmdline", "rb");
  if (!f) return false;
  std::string s(4096, '\0');
  s.resize(std::fread(s.data(), 1, s.size(), f));
  std::fclose(f);
  for (char& c : s)
    if (!c) c = ' ';
  return s.find("+connect") != std::string::npos || s.find("steam://connect") != std::string::npos;
}

const JitterSettings& jitterSettings() {
  static const JitterSettings s = [] {
    JitterSettings r;
    std::optional<refrakt::Config> cfg = refrakt::loadConfigFile(refrakt::defaultConfigPath());
    auto get = [&](const char* env, const char* key) -> std::string {
      if (const char* e = std::getenv(env); e && *e) return e;
      if (cfg)
        if (auto v = cfg->get("provider.motion", key)) return *v;
      return {};
    };
    const std::string j = get("REFRAKT_MOTION_ENGINE_JITTER", "engine_jitter");
    r.mode = parseJitterMode(j.c_str());
    r.on = r.mode != JitterMode::Off;
    const std::string n = get("REFRAKT_MOTION_ENGINE_JITTER_PHASES", "engine_jitter_phases");
    if (!n.empty()) r.phases = uint32_t(std::clamp(std::atoi(n.c_str()), 2, 64)), r.phasesSet = true;
    if (const char* t = std::getenv("REFRAKT_JITTER_TOGGLE"); t && *t) r.toggleFile = t;
    if (r.on && cmdlineConnects()) {
      if (r.mode == JitterMode::On)
        refrakt::log(Level::Warn, "injector: engine_jitter ignored: the game connects to a server (single player only)");
      r.on = false;
    }
    return r;
  }();
  return s;
}

bool jitterEnabled() {
  static const bool on = camEnabled() && jitterSettings().on;
  return on;
}

// Pre-UI colour grab (default on in injector mode; REFRAKT_PREUI=0 turns it off).
bool preUiEnv() {
  static const bool on = [] {
    const char* e = std::getenv("REFRAKT_PREUI");
    return !(e && *e == '0');
  }();
  return on;
}

double envNum(const char* n, double def) {
  const char* v = std::getenv(n);
  if (!v || !*v) return def;
  double d = def;
  return refrakt::parseDouble(v, &d) == v ? def : d;
}

// ---------------------------------------------------------------- tracked state

struct ImgInfo {
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent3D extent{};
  uint32_t layers = 1;
  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
  VkImageType type = VK_IMAGE_TYPE_2D;
  uint64_t serial = 0;
  bool xfer = true;  // colour images: TRANSFER_SRC was added
};

// A colour attachment of a pass (motion vector / G-buffer tracking).
struct ColAtt {
  VkImage img = VK_NULL_HANDLE;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;  // after the pass
  uint32_t index = 0;
};

// Per command buffer: velocity-candidate evidence from barriers.
struct CbMv {
  VkImage img = VK_NULL_HANDLE;
  MvUse use;
  uint32_t lastReadSeq = 0, coSeq = 0;
};

struct RpAtt {
  bool depth = false;
  VkAttachmentLoadOp loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
  VkImageLayout initial = VK_IMAGE_LAYOUT_UNDEFINED, final = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct PassRec {
  VkImage depth = VK_NULL_HANDLE;
  VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;  // after the pass
  uint32_t draws = 0;
  VkRect2D area{};
  ViewVote view;  // viewports of the draws (the 3D view inside a padded / render-scaled target)
  uint32_t vpPos = 0, vpNeg = 0;  // draws with a positive / negative viewport height (Zink: GL FBO vs window)
  bool suspending = false;
  std::vector<ColAtt> cols;  // tracked colour attachments (only with MV / G-buffer recording)
  bool cleared = false;   // depth LOAD_OP_CLEAR at the start of the pass
  bool noExtend = false;  // depth not loaded (CLEAR/DONT_CARE/NONE) or cleared inside the pass: no copy-extend
};

struct CbState {
  VkCommandPool pool = VK_NULL_HANDLE;
  std::vector<PassRec> passes;
  bool inPass = false;
  PassRec cur;
  uint32_t loose = 0;   // draws outside a pass (secondary cbs continuing a render pass)
  uint32_t copies = 0;  // our copies recorded, not yet submitted
  std::vector<CbMv> mv;  // barrier evidence on colour candidates
  uint32_t barrierSeq = 0, lastDepthReadSeq = 0;
  std::vector<std::pair<VkImage, uint32_t>> colCopies;  // our copy image -> copies recorded
  // engine camera (REFRAKT_CAMERA): shadow of the push constants / push data,
  // votes of the current pass, camera stamped on our last depth copy
  std::array<uint8_t, 256> push{};
  uint32_t pushEnd = 0;
  uint32_t camScans = 0;
  // recently searched constant blocks (address + content hash; DXVK 2.x binds ~5 UBOs per draw and
  // may rewrite one in place) and the matrices found there: an unchanged block votes again unsearched
  struct CamSeen {
    uint64_t key = 0, hash = 0;
    uint32_t k = 0;
    std::array<std::array<float, 16>, 2> m{};
  };
  std::array<CamSeen, 16> camSeen{};
  uint32_t camSeenNext = 0;
  CamVotes camVotes;
  std::array<VkDescriptorSet, 8> gfxSets{};  // bound graphics descriptor sets (DXVK 2.x)
  std::array<float, 16> copyCam{};
  bool copyCamOk = false;
  // engine_jitter: the app's dynamic viewports, depth test state, our jitter
  std::array<VkViewport, 4> vp{};
  uint32_t vpN = 0;
  uint8_t vpKind = 0;  // 0 none seen, 1 vkCmdSetViewport, 2 ...WithCount, 3 ...WithCountEXT
  bool vpJit = false;  // our jittered copy is the current state
  int8_t depthTest = -1;
  bool jitUsed = false;  // jitter of this cb chosen (fixed for the whole cb)
  float jit[2] = {0, 0};
  bool copyJitOk = false;
  float copyJit[2] = {0, 0};
  // pre-UI grab (REFRAKT_PREUI): bound pipeline's static depth test (1/0, -1 dynamic,
  // -2 unknown), boundary counter since the last scene draw, the open dynamic
  // rendering pass (to split it around our snapshot copy)
  int8_t pipeDepth = -2;
  int8_t pipeCmp = -2, dynCmp = -1;      // depth compare op: bound pipeline's static one, dynamic state
  eng::Role pipeRole = eng::Role::None;  // engine profile roles of the bound graphics pipeline
  uint64_t pipeVs = 0, pipeFs = 0;       // its shader hashes (trace)
  eng::Role cpipeRole = eng::Role::None; // roles of the bound compute pipeline (compute post passes: REDengine)
  uint64_t pipeCs = 0;                   // its shader hash (trace)
  eng::BoundaryState bnd;                // scene / post / UI boundary search since the last scene draw
  uint64_t bndEpoch = 0;                 // Dev::frameEpoch the bnd state belongs to
  VkImage trCol = VK_NULL_HANDLE;        // first colour attachment of the open pass (trace)
  VkImage preSceneCol = VK_NULL_HANDLE;  // matching colour target of the last scene draw (null: none)
  // matching images drawn into after the last scene draw, with their draw counts: the one with the
  // most draws is where the UI goes (published at submit as Dev::preUiImg for the next frames)
  std::vector<std::pair<VkImage, uint32_t>> preAfter;
  VkImage preCol = VK_NULL_HANDLE;     // snapshot-compatible colour attachment of the open pass
  VkImageLayout preColLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  bool preHasDepth = false;            // the open pass has a depth attachment
  bool preSplit = false;               // the open pass can be ended / restarted by us
  bool preKhr = false;                 // opened with vkCmdBeginRenderingKHR
  bool preDyn = false;                 // the open pass is dynamic rendering
  VkRenderingInfo preRi{};
  std::vector<VkRenderingAttachmentInfo> preCols;
  std::vector<VkRenderingAttachmentFlagsInfoKHR> preColFlags;  // deep copies of the attachments' pNext (maintenance10)
  VkRenderingAttachmentInfo preDepth{}, preStencil{};
  bool preHasD = false, preHasS = false;
  int preSnapSlot = -1, preSnapK = -1;  // snapshot recorded in this cb (latest)
  void reset() {
    passes.clear();
    inPass = false;
    cur = PassRec();
    loose = 0;
    copies = 0;
    mv.clear();
    barrierSeq = lastDepthReadSeq = 0;
    colCopies.clear();
    pushEnd = 0;
    camScans = 0;
    for (CamSeen& e : camSeen) e.key = 0;
    camVotes.clear();
    gfxSets = {};
    copyCamOk = false;
    vpN = 0;
    vpKind = 0;
    vpJit = false;
    depthTest = -1;
    jitUsed = false;
    copyJitOk = false;
    pipeDepth = -2;
    pipeCmp = -2;
    dynCmp = -1;
    pipeRole = eng::Role::None;
    pipeVs = pipeFs = 0;
    cpipeRole = eng::Role::None;
    pipeCs = 0;
    bnd = {};
    trCol = VK_NULL_HANDLE;
    preSceneCol = VK_NULL_HANDLE;
    preAfter.clear();
    preCol = VK_NULL_HANDLE;
    preHasDepth = false;
    preSplit = false;
    preSnapSlot = preSnapK = -1;
  }
};

// Biggest pass of a frame on the main depth with colour attachments (G-buffer pass).
struct GbufPass {
  uint32_t draws = 0;
  std::vector<ColAtt> atts;
};

// A recorded colour target (MV candidate and/or G-buffer attachment), present side.
struct ColTarget {
  VkImage src = VK_NULL_HANDLE;
  uint64_t serial = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{};
  int mvRank = -1, gbufIndex = -1;
  double score = 0;
  std::string reasons;
  VkImage copy = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
};

// What the recording threads need per target (under Dev::chosenMtx).
struct ColChosen {
  VkImage src = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{};
  VkImage copy = VK_NULL_HANDLE;
  bool mv = false, gbuf = false;
};

struct FrameStat {
  uint32_t draws = 0, maxPass = 0;
  VkRect2D maxArea{};
  bool haveView = false;  // maxView: the main viewport of the biggest pass
  VkRect2D maxView{};
  uint32_t vpPos = 0, vpNeg = 0;  // of the biggest pass (depthFlipY)
};

struct Owned {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
};

// Our images for one chosen depth image.
struct Target {
  uint64_t gen = 0;
  VkImage src = VK_NULL_HANDLE;
  uint64_t srcSerial = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t samples = 1;
  VkExtent2D extent{};
  Owned copy, raw, inv;
  bool outInit = false;  // raw/inv transitioned to GENERAL
  bool resolved = false;
  // engine camera (camOn): previous frame's raw z + both frames' cameras
  Owned rawPrev;
  bool rawPrevInit = false;
  uint64_t resolves = 0;                // resolves done into raw
  std::array<float, 16> camCur{}, camPrev{};
  bool camCurOk = false, camPrevOk = false;  // camPrevOk: rawPrev holds that camera's depth
  uint64_t camPresent = 0;              // present of the last resolve
  float jitCur[2] = {0, 0}, jitPrev[2] = {0, 0};  // engine_jitter of raw / rawPrev (px)
  // depth_resolve of raw/inv: inv = disp * invScale (disp = z reversed, 1 - z standard),
  // for the camera uniforms' depth decode (frameCamera)
  float invScale = 0.0f;
  bool invReversed = true, invFlipped = false;
};

// What the recording threads need (guarded by Dev::chosenMtx).
struct Chosen {
  VkImage src = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{};
  VkImage copy = VK_NULL_HANDLE;
  uint32_t prevMaxPass = 0;
  bool copiedSinceClear = false;
};

struct SwapInfo {
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkColorSpaceKHR colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
  VkExtent2D extent{};
  VkImageUsageFlags usage = 0;
  std::vector<VkImage> images;
};

struct Buffer {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  void* map = nullptr;
  VkDeviceSize size = 0;
};

struct Slot {
  VkCommandBuffer cmd = VK_NULL_HANDLE, recCmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  VkSemaphore sem = VK_NULL_HANDLE;
  bool submitted = false;
  VkDescriptorSet resolveSet = VK_NULL_HANDLE, probeSet = VK_NULL_HANDLE;
  uint64_t setGen = 0;
  Buffer probe;
  bool probeRecorded = false;
};

struct RecPart {
  std::string tag;  // file name tag: color, depth, mv0, gbuf2, ...
  VkDeviceSize off = 0, size = 0;
};

struct RecJob {
  RecordMeta meta;
  uint32_t slot = 0;
  std::vector<RecPart> parts;
};

// One staging slot of the recorder ring: holds one complete frame.
struct RecSlot {
  Buffer buf;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
  std::atomic<bool> busy{false};
};

struct Dev {
  DeviceData* dd = nullptr;
  VkDevice device = VK_NULL_HANDLE;

  // next-layer entry points of the hooked functions
// engine camera hooks (only when the camera snoop is on, see camEnabled())
#define CAM_FUNCS(X)                                                                         \
  X(CreateBuffer) X(DestroyBuffer) X(BindBufferMemory) X(BindBufferMemory2)                  \
  X(BindBufferMemory2KHR) X(MapMemory) X(MapMemory2) X(MapMemory2KHR) X(UnmapMemory)          \
  X(UnmapMemory2) X(UnmapMemory2KHR) X(FreeMemory) X(GetBufferDeviceAddress)                  \
  X(GetBufferDeviceAddressKHR) X(GetBufferDeviceAddressEXT) X(CmdCopyBuffer) X(CmdCopyBuffer2) \
  X(CmdCopyBuffer2KHR) X(CmdPushConstants) X(CmdPushConstants2) X(CmdPushConstants2KHR)      \
  X(CmdPushDataEXT) X(CreateDescriptorUpdateTemplate) X(CreateDescriptorUpdateTemplateKHR)      \
  X(DestroyDescriptorUpdateTemplate) X(DestroyDescriptorUpdateTemplateKHR)                    \
  X(UpdateDescriptorSetWithTemplate) X(UpdateDescriptorSetWithTemplateKHR) X(UpdateDescriptorSets) \
  X(CmdBindDescriptorSets)
// viewports: always shadowed (resolve area of the main depth); depth test: only for engine_jitter
#define VP_FUNCS(X) X(CmdSetViewport) X(CmdSetViewportWithCount) X(CmdSetViewportWithCountEXT)
#define JIT_FUNCS(X) VP_FUNCS(X) X(CmdSetDepthTestEnable) X(CmdSetDepthTestEnableEXT) X(CmdSetDepthCompareOp) \
  X(CmdSetDepthCompareOpEXT)
// pre-UI grab: static depth test of graphics pipelines (+ the dynamic state above)
// + engine profiles: shader modules (recognition, dumps, replacement)
#define PRE_FUNCS(X) X(CreateGraphicsPipelines) X(DestroyPipeline) X(CmdBindPipeline) X(CreateShaderModule) \
  X(DestroyShaderModule) X(CreateComputePipelines) X(CmdDispatch) X(CmdDispatchIndirect) X(CmdDispatchBase)
#define INJ_FUNCS(X)                                                                         \
  X(CreateImage) X(DestroyImage) X(CreateImageView) X(DestroyImageView) X(CreateFramebuffer) \
  X(DestroyFramebuffer) X(CreateRenderPass) X(CreateRenderPass2) X(CreateRenderPass2KHR)     \
  X(DestroyRenderPass) X(AllocateCommandBuffers) X(FreeCommandBuffers) X(ResetCommandPool)   \
  X(DestroyCommandPool) X(BeginCommandBuffer) X(ResetCommandBuffer) X(CmdBeginRenderPass)    \
  X(CmdBeginRenderPass2) X(CmdBeginRenderPass2KHR) X(CmdEndRenderPass) X(CmdEndRenderPass2)  \
  X(CmdEndRenderPass2KHR) X(CmdBeginRendering) X(CmdBeginRenderingKHR) X(CmdEndRendering)    \
  X(CmdEndRenderingKHR) X(CmdDraw) X(CmdDrawIndexed) X(CmdDrawIndirect)                      \
  X(CmdDrawIndexedIndirect) X(CmdDrawIndirectCount) X(CmdDrawIndirectCountKHR)               \
  X(CmdDrawIndexedIndirectCount) X(CmdDrawIndexedIndirectCountKHR) X(CmdDrawMeshTasksEXT)    \
  X(CmdDrawMeshTasksIndirectEXT) X(CmdDrawMeshTasksIndirectCountEXT)                         \
  X(CmdDrawMultiEXT) X(CmdDrawMultiIndexedEXT) X(CmdDrawIndirectByteCountEXT)                \
  X(CmdClearDepthStencilImage) X(CmdClearAttachments) X(CmdExecuteCommands) X(QueueSubmit) X(QueueSubmit2)          \
  X(QueueSubmit2KHR) X(GetDeviceImageMemoryRequirements) X(GetDeviceImageMemoryRequirementsKHR) \
  X(CmdPipelineBarrier) X(CmdPipelineBarrier2) X(CmdPipelineBarrier2KHR)
#define INJ_DECL(n) PFN_vk##n n = nullptr;
  INJ_FUNCS(INJ_DECL)
  CAM_FUNCS(INJ_DECL)
  JIT_FUNCS(INJ_DECL)
  PRE_FUNCS(INJ_DECL)
#undef INJ_DECL

  // pre-UI colour grab (REFRAKT_PREUI, default on in injector mode)
  bool preOn = false;
  std::unordered_map<VkImage, ImgInfo> preImages;     // under m: colour attachments + swapchain images
  std::unordered_map<VkImageView, VkImage> preViews;  // under m
  std::unordered_map<VkImage, int> swapImgs;           // under m: swapchain images (frame-end marker)
  std::unordered_map<VkImageView, VkImage> swapViews;  // under m: views of swapchain images
  std::shared_mutex pipeM;
  struct PipeInfo {
    int8_t depth = -2;  // static depth test: 1/0, -1 dynamic, -2 unknown
    int8_t cmp = -2;    // static depth compare op (VkCompareOp), -1 dynamic, -2 unknown
    eng::Role role = eng::Role::None;
    uint64_t vs = 0, fs = 0, cs = 0;
  };
  std::unordered_map<VkPipeline, PipeInfo> pipes;     // under pipeM (graphics and compute)
  // engine profile (engine_profile.h, docs/engine-profiles.md)
  eng::Engine engine = eng::Engine::Unknown;
  std::vector<eng::ShaderRule> rules;
  bool uiRule = false;                                // a UiStart rule exists for the engine
  struct ModInfo {
    uint64_t hash = 0;
    uint32_t stages = 0;
    eng::Role role = eng::Role::None;
  };
  std::unordered_map<VkShaderModule, ModInfo> modules;  // under pipeM
  eng::FingerprintVote fpVote;                          // under pipeM
  bool postAfterSmall = false;  // structural post rule (Source): UI-image draw after bloom = post composite
  bool preHardMask = false;     // REFRAKT_PREUI_HARD=1: hard UI mask in the composite for any engine
  // boundary state carried from the last command buffer recorded in this frame
  std::atomic<uint64_t> bndCarry{0}, bndSerial{~0ull}, presentSerial{0};
  // frame epoch of the boundary state: bumped at the present blit when blitEnd (DXVK records the next
  // frame before the layer sees the present), else at vkQueuePresentKHR
  std::atomic<uint64_t> frameEpoch{0};
  bool blitEnd = false;  // Source profile (REFRAKT_PREUI_BLIT_END=0/1 overrides)
  std::atomic<VkImage> sceneColCarry{VK_NULL_HANDLE};
  std::string shaderDump, shaderReplace;                // REFRAKT_SHADER_DUMP / REFRAKT_SHADER_REPLACE dirs
  std::atomic<uint64_t> roleModsN{0}, replacedN{0}, postDrawsN{0}, uiDrawsN{0};
  // REFRAKT_ENGINE_TRACE: every draw of a few frames (pass, target, depth state, shaders, role)
  FILE* trace = nullptr;
  std::mutex traceM;
  std::atomic<bool> traceOn{false};
  uint64_t traceAt = 600, traceFrames = 2, traceEvery = 0, prePresents = 0;  // under preM
  std::unordered_map<VkImage, ImgInfo> trImages;          // under m (trace only: every colour attachment)
  std::unordered_map<VkImageView, VkImage> trViews;       // under m
  std::mutex preM;
  VkFormat preFmt = VK_FORMAT_UNDEFINED;              // targets (owned by swapchain.cpp)
  VkExtent2D preExt{};
  std::array<VkImage, kPreRing> preTargets{};
  std::atomic<int> preK{-1};                          // boundary to snapshot at (-1: none)
  std::atomic<uint32_t> preSlotRec{0};                // target slot for the frame being recorded
  PreUiTracker preTrack;                              // under preM
  uint64_t preSubmitSeq = 0, preConsumedSeq = 0;      // under preM
  int preSubmitSlot = -1, preSubmitK = -1;            // under preM: latest submitted snapshot
  PreUiFrame preFrame;                                // under preM: this present's snapshot
  std::atomic<VkImage> preUiImg{VK_NULL_HANDLE};      // image the UI was drawn into (last frames)
  std::atomic<uint64_t> preSplitsN{0}, preSnapsN{0}, preNoSplitN{0};
  Clock::time_point preLastLog{};
  int preForceK = -1;  // REFRAKT_PREUI_K=n: always snapshot at boundary n (diagnosis; still validated)

  // engine camera (cam_logic.h): buffer / memory / device address tracking so
  // that a constant buffer address found in push data can be read on the CPU
  // (directly when host-mapped, or through the staging copy that filled it).
  bool camOn = false;
  struct CamBuf {
    VkDeviceSize size = 0, memOff = 0;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint64_t va = 0;
  };
  struct CamMem {
    uint8_t* map = nullptr;
    VkDeviceSize off = 0, size = 0;
  };
  struct DmaReg {
    uint64_t va = 0;                 // device address of the destination (0: buffer without one)
    VkBuffer buf = VK_NULL_HANDLE;   // destination buffer + offset (descriptor path, DXVK 2.x)
    VkDeviceSize off = 0;
    VkDeviceSize size = 0;
    const uint8_t* host = nullptr;
  };
  std::shared_mutex camM;
  std::unordered_map<VkBuffer, CamBuf> camBufs;
  std::unordered_map<VkDeviceMemory, CamMem> camMems;
  std::map<uint64_t, VkBuffer> camVa;  // device address -> buffer
  struct TplUbo {
    uint32_t offset = 0, stride = 0, count = 0;
  };
  std::unordered_map<VkDescriptorUpdateTemplate, std::vector<TplUbo>> camTpl;
  std::unordered_map<VkDescriptorSet, std::vector<VkDescriptorBufferInfo>> camSetUbos;
  std::atomic<bool> camHaveSetUbos{false};
  std::atomic<uint64_t> camNs{0};      // CPU time of the camera search since the last present
  std::vector<float> camCpuUs;         // present side: per-frame totals since the last log
  std::vector<float> engGpuMs;         // provider side (pm): engine_motion.comp GPU time per frame
  VkQueryPool engQ = VK_NULL_HANDLE;
  std::array<uint8_t, 8> engQUsed{};
  float tsPeriod = 1.0f;
  FILE* camDump = nullptr;  // REFRAKT_CAMERA_DUMP
  std::mutex camDumpMtx;
  size_t camDumpBytes = 0;
  std::array<DmaReg, 256> camDma{};    // recent staging -> device-local copies (newest at camDmaNext - 1)
  uint32_t camDmaNext = 0;
  std::atomic<uint64_t> camVaMin{~0ull}, camVaMax{0};
  std::atomic<uint64_t> camScansN{0}, camHitsN{0}, camMatsN{0}, camFramesN{0}, camFoundN{0};
  std::atomic<uint64_t> camStagedN{0};  // descriptor reads served from a staging copy's source
  CamVotes camChosenVotes;            // under chosenMtx: main depth passes since its last clear
  std::array<float, 16> camFrame{};   // under fm: camera of the last submitted depth copy
  bool camFrameOk = false;            // under fm
  Clock::time_point camLastLog{};
  // engine_jitter
  bool jitOn = false;                     // hooks installed (jitterEnabled)
  bool zink = false;                      // OpenGL on Mesa Zink (engine "mesa zink")
  int flipMode = -1;                      // REFRAKT_INJ_FLIP_Y: -1 auto, 0 never, 1 always (depthFlipY)
  bool flipLogged = false, flipLast = false;
  std::atomic<bool> jitActive{false};     // jitter the next frames (camera found, toggle on)
  std::atomic<uint32_t> jitPhase{0};
  std::atomic<uint64_t> jitDrawsN{0}, jitEligibleN{0}, jitNoDepthStateN{0};
  float jitFrame[2] = {0, 0};             // under fm: jitter of the last submitted depth copy
  bool jitFrameOk = false;                // under fm
  float jitLast[2] = {0, 0};              // under chosenMtx: jitter last chosen by a cb
  bool jitLastOk = false;
  bool jitToggle = true;
  // jitter policy (jitter_logic.h): a jitter the game puts into its own projection, the chain's
  // temporal consumers (set by swapchain.cpp), the phase count in use and the status for stats.json
  GameJitterDetector gameJit;              // present thread
  std::atomic<bool> gameJitOn{false};
  std::atomic<bool> temporalChain{false};
  std::atomic<uint32_t> jitPhasesNow{8};
  std::mutex jitStatusM;
  std::string jitStatus;                   // under jitStatusM
  const char* jitWhyLogged = nullptr;      // present thread
  // REFRAKT_ENGINE_MOTION_TOGGLE file starting with '0': engine-reproject off, the optical flow
  // provider inside delivers the whole frame (A/B tests against compute motion in one session)
  std::atomic<bool> engToggle{true};
  bool jitCamOk = false;                  // camera of the last presented frame

  // tracked objects
  std::shared_mutex m;
  std::unordered_map<VkImage, ImgInfo> images;  // depth images only
  std::unordered_map<VkImageView, VkImage> views;  // views of depth images only
  std::unordered_map<VkRenderPass, std::vector<RpAtt>> renderPasses;
  std::unordered_map<VkFramebuffer, std::vector<VkImageView>> framebuffers;
  std::unordered_map<VkCommandBuffer, std::unique_ptr<CbState>> cbs;
  std::unordered_map<VkSwapchainKHR, SwapInfo> swapchains;
  uint64_t imageSerial = 0;

  std::mutex fm;  // frame stats
  std::unordered_map<VkImage, FrameStat> frame;
  std::atomic<uint64_t> copiesSubmitted{0};

  std::mutex chosenMtx;
  Chosen chosen;

  // colour targets: motion vectors (REFRAKT_RECORD_MV) / G-buffer (REFRAKT_RECORD_GBUFFER)
  bool mvOn = false, gbufOn = false;
  std::atomic<bool> colOn{false};  // either, and not failed
  std::unordered_map<VkImage, ImgInfo> colImages;     // under m
  std::unordered_map<VkImageView, VkImage> colViews;  // under m (mip 0 / layer 0 views)
  std::atomic<VkImage> mainDepth{VK_NULL_HANDLE};
  std::unordered_map<VkImage, MvUse> colFrame;              // under fm
  GbufPass gbufFrame;                                       // under fm
  std::unordered_map<VkImage, uint32_t> colCopiesFrame;     // under fm: our copy image -> copies
  std::vector<ColChosen> colChosen;                         // under chosenMtx
  uint32_t gbufMinDraws = 0;                                // under chosenMtx
  // present side (pm)
  MvTracker mvTracker{3};
  std::vector<std::unique_ptr<ColTarget>> colTargets;
  std::deque<std::pair<uint64_t, std::unique_ptr<ColTarget>>> colRetired;
  std::vector<std::pair<VkImage, uint32_t>> gbufSig, gbufPending;
  uint32_t gbufPassDraws = 0;
  int gbufPendingCount = 0;
  std::unordered_map<VkImage, uint32_t> colCopiesNow;  // this present's copies per copy image
  // G-buffer providers ("normals" / "material"; REFRAKT_GBUFFER=0|1, default on for engines with a known layout)
  int gbufLayout = -1;          // 0 Unreal, 1 REDengine, -1 off
  float gbufFov = 70.f;         // assumed vertical FOV of the depth-normal camera (REFRAKT_GBUFFER_FOV)
  float gbufAlpha = 0.75f;      // weight of this frame's rotation fit (REFRAKT_GBUFFER_ALPHA)
  int redNormalAtt = -1, redMaterialAtt = -1, redBaseAtt = -1;  // REDengine attachment indices
  uint64_t gbufCopiedAt = 0;    // under pm: present of the last G-buffer copy
  struct GbufDec {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline fit = VK_NULL_HANDLE, solve = VK_NULL_HANDLE, decode = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 8> sets{};
    uint32_t setIdx = 0;
    Buffer samples, state;
    Owned normals, material, base;
    VkExtent2D ext{};
    bool failed = false, valid = false, announced = false;
    uint64_t lastFrame = 0;
    Clock::time_point lastLog{};
  } gbd;  // under pm

  // present side (pm)
  std::mutex pm;
  uint64_t presents = 0, lastCopies = 0, targetGen = 0, lastResolvePresent = 0;
  std::unique_ptr<Target> target;
  std::deque<std::pair<uint64_t, std::unique_ptr<Target>>> retired;
  VkImage pendingPick = VK_NULL_HANDLE;
  int pendingCount = 0;
  FrameStat chosenStat;
  uint32_t family = UINT32_MAX;
  VkCommandPool pool = VK_NULL_HANDLE;
  Slot slots[kSlots];
  uint32_t slotIdx = 0;
  bool gpuReady = false, gpuFailed = false;
  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout resolveDsl = VK_NULL_HANDLE, probeDsl = VK_NULL_HANDLE;
  VkPipelineLayout resolvePl = VK_NULL_HANDLE, probePl = VK_NULL_HANDLE;
  VkPipeline resolveSS = VK_NULL_HANDLE, resolveMS = VK_NULL_HANDLE, probePipe = VK_NULL_HANDLE;
  VkDescriptorPool descPool = VK_NULL_HANDLE;
  ReversedZDetector rz;
  bool reversed = true;
  float scale = 1.0f;
  Clock::time_point t0 = Clock::now(), lastProbe{}, lastRec{}, lastHybrid{};
  bool warnedNoDepth = false;
  bool debug = false;  // REFRAKT_INJ_DEBUG=1
  // REFRAKT_INJ_COPY_EXTEND=1: once a copy was made since the last clear, every later pass that loads (does not
  // clear) the chosen depth copies again at its end: its content is a superset. Source splits the main view over
  // several passes (framebuffer copies for refract/eye shaders); entities drawn after the biggest pass were missing.
  bool copyExtend = false;

  // hybrid calibration (provider side, under pm)
  VkDescriptorSet hybridSet = VK_NULL_HANDLE;
  Buffer hybrid;
  bool hybridRecorded = false;
  bool hybridLog = true;
  // applying the fit while engine depth is missing (REFRAKT_HYBRID_APPLY=0: off)
  bool hybridApply = true;
  AffineFit lastFit;
  float lastFitScale = 1.0f;
  Clock::time_point lastFitTime{};
  VkDescriptorSetLayout calibDsl = VK_NULL_HANDLE;
  VkPipelineLayout calibPl = VK_NULL_HANDLE;
  VkPipeline calibPipe = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, 8> calibSets{};
  Owned calibOut;
  VkExtent2D calibExt{};
  bool calibInit = false;
  // engine-reproject motion (provider side, under pm)
  VkDescriptorSetLayout engDsl = VK_NULL_HANDLE;
  VkPipelineLayout engPl = VK_NULL_HANDLE;
  VkPipeline engPipe = VK_NULL_HANDLE;
  VkDescriptorPool engPool = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, 8> engSets{};
  Owned engMotion, engConf;
  VkExtent2D engExt{};
  bool engFailed = false;

  // recorder
  std::string recRoot;     // REFRAKT_RECORD
  std::string sessionDir;  // created on first capture
  double recEvery = 2.0;
  int recMax = 100000, recCount = 0;
  std::vector<std::unique_ptr<RecSlot>> ring;
  uint32_t ringSize = 2;
  ClipGate gate;
  std::string trigger;  // REFRAKT_RECORD_TRIGGER
  bool trigOn = false;
  int clip = 0;
  Clock::time_point lastTrig{}, lastDropLog{};
  uint64_t droppedLogged = 0;
  std::thread writer;
  std::mutex wm;
  std::condition_variable wcv;
  std::deque<RecJob> jobs;
  std::atomic<bool> stop{false};
  FILE* framesFile = nullptr;
  FILE* calibFile = nullptr;
  bool memCoherent = true;

  const refrakt::DeviceDispatch& vk() const { return dd->vk; }
};

std::mutex g_devMtx;
std::unordered_map<void*, std::unique_ptr<Dev>> g_devs;
std::atomic<uint64_t> g_devGen{1};
std::atomic<uint64_t> g_cbGen{1};
std::once_flag g_providerOnce;

Dev* devOf(void* key) {
  thread_local void* lastKey = nullptr;
  thread_local Dev* lastDev = nullptr;
  thread_local uint64_t lastGen = 0;
  const uint64_t gen = g_devGen.load(std::memory_order_acquire);
  if (key == lastKey && gen == lastGen) return lastDev;
  std::lock_guard lk(g_devMtx);
  auto it = g_devs.find(key);
  lastKey = key;
  lastDev = it == g_devs.end() ? nullptr : it->second.get();
  lastGen = gen;
  return lastDev;
}
template <typename T>
Dev* dev(T h) {
  return devOf(dispatchKey(h));
}
Dev* devByHandle(VkDevice d) {
  std::lock_guard lk(g_devMtx);
  auto it = g_devs.find(dispatchKey(d));
  return it == g_devs.end() ? nullptr : it->second.get();
}

// Draw hooks run thousands of times a frame: one-entry per-thread cache.
CbState* cbState(Dev* d, VkCommandBuffer cb) {
  thread_local VkCommandBuffer lastCb = VK_NULL_HANDLE;
  thread_local CbState* lastState = nullptr;
  thread_local uint64_t lastGen = 0;
  const uint64_t gen = g_cbGen.load(std::memory_order_acquire);
  if (cb == lastCb && gen == lastGen) return lastState;
  std::shared_lock lk(d->m);
  auto it = d->cbs.find(cb);
  lastCb = cb;
  lastState = it == d->cbs.end() ? nullptr : it->second.get();
  lastGen = gen;
  return lastState;
}

// ---------------------------------------------------------------- Vulkan helpers (our own objects)

uint32_t memType(Dev* d, uint32_t bits, VkMemoryPropertyFlags want) {
  const auto& mp = d->dd->memProps;
  for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
    if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
  return UINT32_MAX;
}

bool makeBuffer(Dev* d, Buffer& b, VkDeviceSize size, VkBufferUsageFlags usage) {
  const auto& v = d->vk();
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = size;
  bi.usage = usage;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (v.CreateBuffer(d->device, &bi, nullptr, &b.buf) != VK_SUCCESS) return false;
  VkMemoryRequirements req{};
  v.GetBufferMemoryRequirements(d->device, b.buf, &req);
  const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
  uint32_t t = memType(d, req.memoryTypeBits, hv | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
  if (t == UINT32_MAX) t = memType(d, req.memoryTypeBits, hv | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  if (t == UINT32_MAX) {
    t = memType(d, req.memoryTypeBits, hv);
    d->memCoherent = false;
  }
  if (t == UINT32_MAX) return false;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = t;
  if (v.AllocateMemory(d->device, &ai, nullptr, &b.mem) != VK_SUCCESS) return false;
  if (v.BindBufferMemory(d->device, b.buf, b.mem, 0) != VK_SUCCESS) return false;
  if (v.MapMemory(d->device, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map) != VK_SUCCESS) return false;
  b.size = size;
  return true;
}

void freeBuffer(Dev* d, Buffer& b) {
  const auto& v = d->vk();
  if (b.map) v.UnmapMemory(d->device, b.mem);
  if (b.buf) v.DestroyBuffer(d->device, b.buf, nullptr);
  if (b.mem) v.FreeMemory(d->device, b.mem, nullptr);
  b = {};
}

void invalidate(Dev* d, Buffer& b) {
  if (d->memCoherent) return;
  VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
  r.memory = b.mem;
  r.size = VK_WHOLE_SIZE;
  d->vk().InvalidateMappedMemoryRanges(d->device, 1, &r);
}

bool makeImage(Dev* d, Owned& o, VkFormat fmt, VkExtent2D ext, uint32_t samples, VkImageUsageFlags usage,
               VkImageAspectFlags viewAspect) {
  const auto& v = d->vk();
  VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ici.imageType = VK_IMAGE_TYPE_2D;
  ici.format = fmt;
  ici.extent = {ext.width, ext.height, 1};
  ici.mipLevels = 1;
  ici.arrayLayers = 1;
  ici.samples = VkSampleCountFlagBits(samples);
  ici.tiling = VK_IMAGE_TILING_OPTIMAL;
  ici.usage = usage;
  // The game's queues and the present queue may differ: no ownership transfers.
  std::vector<uint32_t> fams;
  for (uint32_t i = 0; i < d->dd->families.size(); ++i) fams.push_back(i);
  if (fams.size() > 1) {
    ici.sharingMode = VK_SHARING_MODE_CONCURRENT;
    ici.queueFamilyIndexCount = uint32_t(fams.size());
    ici.pQueueFamilyIndices = fams.data();
  }
  ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (v.CreateImage(d->device, &ici, nullptr, &o.image) != VK_SUCCESS) return false;
  VkMemoryRequirements req{};
  v.GetImageMemoryRequirements(d->device, o.image, &req);
  uint32_t t = memType(d, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (t == UINT32_MAX) return false;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  ai.memoryTypeIndex = t;
  if (v.AllocateMemory(d->device, &ai, nullptr, &o.mem) != VK_SUCCESS) return false;
  if (v.BindImageMemory(d->device, o.image, o.mem, 0) != VK_SUCCESS) return false;
  VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vci.image = o.image;
  vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vci.format = fmt;
  vci.subresourceRange = {viewAspect, 0, 1, 0, 1};
  return v.CreateImageView(d->device, &vci, nullptr, &o.view) == VK_SUCCESS;
}

void freeImage(Dev* d, Owned& o) {
  const auto& v = d->vk();
  if (o.view) v.DestroyImageView(d->device, o.view, nullptr);
  if (o.image) v.DestroyImage(d->device, o.image, nullptr);
  if (o.mem) v.FreeMemory(d->device, o.mem, nullptr);
  o = {};
}

void freeTarget(Dev* d, Target& t) {
  freeImage(d, t.copy);
  freeImage(d, t.raw);
  freeImage(d, t.inv);
  freeImage(d, t.rawPrev);
}

VkPipeline makePipe(Dev* d, std::span<const uint32_t> spv, VkPipelineLayout pl) {
  const auto& v = d->vk();
  VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smi.codeSize = spv.size_bytes();
  smi.pCode = spv.data();
  VkShaderModule mod = VK_NULL_HANDLE;
  if (v.CreateShaderModule(d->device, &smi, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = mod;
  cpi.stage.pName = "main";
  cpi.layout = pl;
  VkPipeline p = VK_NULL_HANDLE;
  if (v.CreateComputePipelines(d->device, VK_NULL_HANDLE, 1, &cpi, nullptr, &p) != VK_SUCCESS) p = VK_NULL_HANDLE;
  v.DestroyShaderModule(d->device, mod, nullptr);
  return p;
}

struct ResolvePC {
  int32_t outSize[2], areaOffset[2], areaSize[2];
  int32_t samples, reversed;
  float scale;
  int32_t flipY;  // GL framebuffer object on Zink: row 0 = bottom (depthFlipY)
};
struct ProbePC {
  int32_t grid[2];
  int32_t hasModel;
};
struct CalibPC {
  int32_t size[2];
  float k, c;
};

// Pipelines, sampler, descriptor pool, per-slot objects on `family` (pm held).
bool setupGpu(Dev* d, uint32_t family) {
  if (d->gpuReady && d->family == family) return true;
  if (d->gpuFailed) return false;
  if (d->gpuReady) {  // present queue family changed: not supported, stay on the first one
    return false;
  }
  const auto& v = d->vk();
  d->family = family;
  auto fail = [&](const char* what) {
    refrakt::log(Level::Warn, "injector: GPU setup failed (%s); engine depth disabled", what);
    d->gpuFailed = true;
    return false;
  };
  VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
  sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  if (v.CreateSampler(d->device, &sci, nullptr, &d->sampler) != VK_SUCCESS) return fail("sampler");

  auto dsl = [&](std::initializer_list<VkDescriptorType> types, VkDescriptorSetLayout* out, VkPipelineLayout* pl,
                 uint32_t pcSize) {
    std::vector<VkDescriptorSetLayoutBinding> b;
    uint32_t i = 0;
    for (auto t : types) b.push_back({i++, t, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = uint32_t(b.size());
    ci.pBindings = b.data();
    if (v.CreateDescriptorSetLayout(d->device, &ci, nullptr, out) != VK_SUCCESS) return false;
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize};
    VkPipelineLayoutCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pci.setLayoutCount = 1;
    pci.pSetLayouts = out;
    pci.pushConstantRangeCount = 1;
    pci.pPushConstantRanges = &pr;
    return v.CreatePipelineLayout(d->device, &pci, nullptr, pl) == VK_SUCCESS;
  };
  const auto CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  if (!dsl({CIS, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, &d->resolveDsl, &d->resolvePl,
           sizeof(ResolvePC)) ||
      !dsl({CIS, CIS, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &d->probeDsl, &d->probePl, sizeof(ProbePC)) ||
      !dsl({CIS, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, &d->calibDsl, &d->calibPl, sizeof(CalibPC)))
    return fail("layouts");
  d->resolveSS = makePipe(d, depth_resolve_ss, d->resolvePl);
  d->resolveMS = makePipe(d, depth_resolve_ms, d->resolvePl);
  d->probePipe = makePipe(d, depth_probe, d->probePl);
  d->calibPipe = makePipe(d, depth_calib, d->calibPl);
  if (!d->resolveSS || !d->probePipe) return fail("pipelines");

  const uint32_t sets = kSlots * 2 + 1 + uint32_t(d->calibSets.size());
  VkDescriptorPoolSize ps[3] = {{CIS, sets * 2}, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, sets * 2},
                                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, sets}};
  VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpi.maxSets = sets;
  dpi.poolSizeCount = 3;
  dpi.pPoolSizes = ps;
  if (v.CreateDescriptorPool(d->device, &dpi, nullptr, &d->descPool) != VK_SUCCESS) return fail("descriptor pool");

  VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpi.queueFamilyIndex = family;
  if (v.CreateCommandPool(d->device, &cpi, nullptr, &d->pool) != VK_SUCCESS) return fail("command pool");
  for (Slot& s : d->slots) {
    VkCommandBuffer cbs[2];
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = d->pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 2;
    if (v.AllocateCommandBuffers(d->device, &ai, cbs) != VK_SUCCESS) return fail("command buffers");
    for (VkCommandBuffer c : cbs)
      if (d->dd->setLoaderData && d->dd->setLoaderData(d->device, c) != VK_SUCCESS) return fail("loader data");
    s.cmd = cbs[0];
    s.recCmd = cbs[1];
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkSemaphoreCreateInfo smi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    if (v.CreateFence(d->device, &fci, nullptr, &s.fence) != VK_SUCCESS ||
        v.CreateSemaphore(d->device, &smi, nullptr, &s.sem) != VK_SUCCESS)
      return fail("sync");
    VkDescriptorSetLayout l[2] = {d->resolveDsl, d->probeDsl};
    VkDescriptorSet st[2];
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = d->descPool;
    dai.descriptorSetCount = 2;
    dai.pSetLayouts = l;
    if (v.AllocateDescriptorSets(d->device, &dai, st) != VK_SUCCESS) return fail("descriptor sets");
    s.resolveSet = st[0];
    s.probeSet = st[1];
    if (!makeBuffer(d, s.probe, kGridN * 2 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
      return fail("probe buffer");
  }
  {
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool = d->descPool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &d->probeDsl;
    if (v.AllocateDescriptorSets(d->device, &dai, &d->hybridSet) != VK_SUCCESS) return fail("hybrid set");
    if (!makeBuffer(d, d->hybrid, kGridN * 2 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT))
      return fail("hybrid buffer");
    std::array<VkDescriptorSetLayout, 8> cl;
    cl.fill(d->calibDsl);
    dai.descriptorSetCount = uint32_t(cl.size());
    dai.pSetLayouts = cl.data();
    if (d->calibPipe && v.AllocateDescriptorSets(d->device, &dai, d->calibSets.data()) != VK_SUCCESS)
      d->calibPipe = VK_NULL_HANDLE;  // optional: model depth then stays uncalibrated
  }
  d->gpuReady = true;
  return true;
}

void writeSets(Dev* d, VkDescriptorSet set, std::initializer_list<VkDescriptorImageInfo> imgs,
               std::initializer_list<VkDescriptorType> types, const VkDescriptorBufferInfo* buf) {
  VkWriteDescriptorSet w[4]{};
  auto it = imgs.begin();
  auto ty = types.begin();
  uint32_t n = 0;
  for (; ty != types.end(); ++ty, ++n) {
    w[n] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w[n].dstSet = set;
    w[n].dstBinding = n;
    w[n].descriptorCount = 1;
    w[n].descriptorType = *ty;
    if (*ty == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) w[n].pBufferInfo = buf;
    else w[n].pImageInfo = &*it++;
  }
  d->vk().UpdateDescriptorSets(d->device, n, w, 0, nullptr);
}

// ---------------------------------------------------------------- recorder

void writerLoop(Dev* d) {
  for (;;) {
    RecJob job;
    {
      std::unique_lock lk(d->wm);
      d->wcv.wait(lk, [&] { return d->stop.load() || !d->jobs.empty(); });
      if (d->jobs.empty()) return;
      job = d->jobs.front();
      d->jobs.pop_front();
    }
    RecSlot& slot = *d->ring[job.slot];
    VkResult r;
    while ((r = d->vk().WaitForFences(d->device, 1, &slot.fence, VK_TRUE, 1'000'000'000ull)) == VK_TIMEOUT &&
           !d->stop) {
    }
    if (r == VK_SUCCESS) {
      invalidate(d, slot.buf);
      const char* base = static_cast<const char*>(slot.buf.map);
      bool ok = true;
      for (const RecPart& p : job.parts) {
        std::string path = d->sessionDir + "/" + recordFileName(job.meta.frame, p.tag.c_str());
        FILE* f = std::fopen(path.c_str(), "wb");
        ok = ok && f && std::fwrite(base + p.off, 1, p.size, f) == p.size;
        if (f) std::fclose(f);
      }
      if (ok && d->framesFile) {
        std::string line = recordJson(job.meta);
        std::fputs(line.c_str(), d->framesFile);
        std::fflush(d->framesFile);
      } else if (!ok) {
        refrakt::log(Level::Warn, "recorder: write failed in %s", d->sessionDir.c_str());
      }
    }
    slot.busy = false;
  }
}

bool ensureSession(Dev* d, const SwapInfo& sc) {
  if (!d->sessionDir.empty()) return d->framesFile != nullptr;
  char ts[32];
  std::time_t now = std::time(nullptr);
  std::tm tm{};
  localtime_r(&now, &tm);
  std::strftime(ts, sizeof ts, "%Y%m%d-%H%M%S", &tm);
  ::mkdir(d->recRoot.c_str(), 0755);
  d->sessionDir = d->recRoot + "/" + procName() + "-" + ts;
  if (::mkdir(d->sessionDir.c_str(), 0755) != 0 && errno != EEXIST) {
    refrakt::log(Level::Warn, "recorder: cannot create %s", d->sessionDir.c_str());
    return false;
  }
  if (FILE* f = std::fopen((d->sessionDir + "/session.json").c_str(), "w")) {
    std::fprintf(f,
                 "{\"name\":\"%s\",\"recorder\":\"refrakt-layer\",\"swapchain\":{\"w\":%u,\"h\":%u,\"format\":%d,"
                 "\"colorspace\":%d},\"depth_file\":\"resolved raw z, f32 (D32_SFLOAT layout), render area "
                 "stretched to the depth image size\",\"every\":%.3f,\"burst\":%u,\"ring\":%u,\"trigger\":%s,"
                 "\"mv\":%s,\"gbuffer\":%s,\"target_files\":\"raw texels of mip 0 / layer 0 in the image's own "
                 "format, rows tightly packed (w * texel bytes)\"}\n",
                 procName(), sc.extent.width, sc.extent.height, int(sc.format), int(sc.colorSpace), d->recEvery,
                 d->gate.burst, d->ringSize, d->trigger.empty() ? "false" : "true", d->mvOn ? "true" : "false",
                 d->gbufOn ? "true" : "false");
    std::fclose(f);
  }
  d->framesFile = std::fopen((d->sessionDir + "/frames.jsonl").c_str(), "a");
  d->calibFile = std::fopen((d->sessionDir + "/calib.jsonl").c_str(), "a");
  refrakt::log(Level::Info, "recorder: session %s (every %.3f s, burst %u, ring %u%s%s%s)", d->sessionDir.c_str(),
               d->recEvery, d->gate.burst, d->ringSize, d->trigger.empty() ? "" : ", trigger file",
               d->mvOn ? ", motion vectors" : "", d->gbufOn ? ", G-buffer" : "");
  return d->framesFile != nullptr;
}

// ---------------------------------------------------------------- depth copy (recording threads)

void recordDepthCopy(Dev* d, VkCommandBuffer cb, CbState* st, const Chosen& c, VkImageLayout from) {
  if (from == VK_IMAGE_LAYOUT_UNDEFINED || from == VK_IMAGE_LAYOUT_PREINITIALIZED || !c.copy) return;
  const auto& v = d->vk();
  VkImageMemoryBarrier b[2]{};
  b[0] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b[0].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  b[0].oldLayout = from;
  b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  b[0].srcQueueFamilyIndex = b[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b[0].image = c.src;
  b[0].subresourceRange = {barrierAspect(c.format, from), 0, 1, 0, 1};
  b[1] = b[0];
  b[1].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;  // our last resolve
  b[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;  // fully overwritten
  b[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b[1].image = c.copy;
  b[1].subresourceRange = {fullAspect(c.format), 0, 1, 0, 1};
  v.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                       nullptr, 2, b);
  VkImageCopy r{};
  r.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
  r.dstSubresource = r.srcSubresource;
  r.extent = {c.extent.width, c.extent.height, 1};
  v.CmdCopyImage(cb, c.src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, c.copy, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
  b[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  b[0].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  b[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  b[0].newLayout = from;
  b[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  b[1].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
  b[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
  v.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                       nullptr, 2, b);
  ++st->copies;
  if (d->camOn) st->copyCamOk = d->camChosenVotes.winner(st->copyCam);  // chosenMtx held by the callers
  if (d->jitOn) {  // the jitter this depth was rendered with (this cb's, else the last one chosen)
    st->copyJitOk = st->jitUsed || d->jitLastOk;  // false: unjittered (stamped 0, 0)
    st->copyJit[0] = st->jitUsed ? st->jit[0] : d->jitLast[0];
    st->copyJit[1] = st->jitUsed ? st->jit[1] : d->jitLast[1];
  }
}

// A clear of `image` is about to be recorded (outside a render pass) with the
// image in `layout`: copy first if nothing was copied since the last clear.
void clearEvent(Dev* d, VkCommandBuffer cb, CbState* st, VkImage image, VkImageLayout layout) {
  std::lock_guard lk(d->chosenMtx);
  Chosen& c = d->chosen;
  if (!c.src || c.src != image) return;
  if (!c.copiedSinceClear && c.prevMaxPass > 0 && st) recordDepthCopy(d, cb, st, c, layout);
  c.copiedSinceClear = false;
  d->camChosenVotes.clear();
}

void passEnded(Dev* d, VkCommandBuffer cb, CbState* st, const PassRec& p) {
  if (!p.depth || !p.draws || p.suspending) return;
  std::lock_guard lk(d->chosenMtx);
  Chosen& c = d->chosen;
  if (!c.src || c.src != p.depth) return;
  if (d->camOn && st) {
    if (p.cleared) d->camChosenVotes.clear();
    for (size_t i = 0; i < st->camVotes.used; ++i)
      for (uint32_t k = 0; k < st->camVotes.n[i]; ++k) d->camChosenVotes.add(st->camVotes.m[i]);
    st->camVotes.clear();
  }
  const bool extend = d->copyExtend && c.copiedSinceClear && !p.noExtend;
  if (!extend && !copyAtPassEnd(p.draws, c.prevMaxPass)) return;
  recordDepthCopy(d, cb, st, c, p.layout);
  c.copiedSinceClear = true;
}

// ---------------------------------------------------------------- colour targets (recording threads)

// Copy a colour target (mip 0 / layer 0, currently in `from`) into our copy image.
void recordColorCopy(Dev* d, VkCommandBuffer cb, CbState* st, const ColChosen& c, VkImageLayout from) {
  if (from == VK_IMAGE_LAYOUT_UNDEFINED || from == VK_IMAGE_LAYOUT_PREINITIALIZED || !c.copy) return;
  const auto& v = d->vk();
  VkImageMemoryBarrier b[2]{};
  b[0] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  b[0].oldLayout = from;
  b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  b[0].srcQueueFamilyIndex = b[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b[0].image = c.src;
  b[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  b[1] = b[0];
  b[1].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;  // the recorder's last read
  b[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;  // fully overwritten
  b[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b[1].image = c.copy;
  v.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                       nullptr, 2, b);
  VkImageCopy r{};
  r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  r.dstSubresource = r.srcSubresource;
  r.extent = {c.extent.width, c.extent.height, 1};
  v.CmdCopyImage(cb, c.src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, c.copy, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
  b[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  b[0].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  b[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  b[0].newLayout = from;
  b[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;  // recorder / G-buffer providers
  b[1].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
  b[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
  v.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                       nullptr, 2, b);
  for (auto& [img, n] : st->colCopies)
    if (img == c.copy) {
      ++n;
      return;
    }
  st->colCopies.push_back({c.copy, 1});
}

// End of a pass with tracked colour attachments: copy chosen targets.
void colPassEnded(Dev* d, VkCommandBuffer cb, CbState* st, const PassRec& p) {
  if (p.cols.empty() || !p.draws || p.suspending || !d->colOn.load(std::memory_order_relaxed)) return;
  const VkImage main = d->mainDepth.load(std::memory_order_relaxed);
  std::lock_guard lk(d->chosenMtx);
  if (d->colChosen.empty()) return;
  const bool gbufPass = main && p.depth == main && p.draws >= d->gbufMinDraws;
  for (const ColAtt& a : p.cols)
    for (const ColChosen& c : d->colChosen)
      if (c.src == a.img && (c.mv || (c.gbuf && gbufPass))) recordColorCopy(d, cb, st, c, a.layout);
}

CbMv& cbMv(CbState* s, VkImage img) {
  for (CbMv& m : s->mv)
    if (m.img == img) return m;
  s->mv.push_back({});
  s->mv.back().img = img;
  return s->mv.back();
}

constexpr uint64_t kReadAccess = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                                 VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
constexpr uint64_t kShaderWrite = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
constexpr uint64_t kWriteAccess = kShaderWrite | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT |
                                  VK_ACCESS_2_TRANSFER_WRITE_BIT;

bool readLayout(VkImageLayout l, uint64_t dstAccess) {
  switch (l) {
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL: return true;
    case VK_IMAGE_LAYOUT_GENERAL: return (dstAccess & kReadAccess) != 0;
    default: return false;
  }
}

struct BarImg {
  VkImage image;
  VkImageLayout oldL, newL;
  uint64_t srcA, dstA;
  VkImageSubresourceRange range;
  bool qfot;
};

// Before the game's barrier: gather evidence; returns the chosen MV targets to
// copy after it (write -> read transitions of chosen images).
void barrierPre(Dev* d, CbState* s, const BarImg* b, uint32_t n, std::vector<std::pair<ColChosen, VkImageLayout>>& copy) {
  if (!s || s->inPass || !n) return;
  const VkImage main = d->mainDepth.load(std::memory_order_relaxed);
  const uint32_t seq = ++s->barrierSeq;
  bool depthRead = false;
  for (uint32_t i = 0; i < n; ++i)
    if (main && b[i].image == main && readLayout(b[i].newL, b[i].dstA)) depthRead = true;
  const bool nearDepth = depthRead || (s->lastDepthReadSeq && seq - s->lastDepthReadSeq <= 2);
  bool any = false;
  {
    std::shared_lock lk(d->m);
    if (d->colImages.empty()) return;
    for (uint32_t i = 0; i < n; ++i) {
      const BarImg& x = b[i];
      if (!(x.srcA & kWriteAccess) && x.oldL != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) continue;
      if (!readLayout(x.newL, x.dstA) || !(x.dstA & kReadAccess)) continue;
      if (!d->colImages.count(x.image)) continue;
      CbMv& m = cbMv(s, x.image);
      ++m.use.reads;
      if (x.srcA & kShaderWrite) ++m.use.shaderWrites;
      m.lastReadSeq = seq;
      if (nearDepth) {
        ++m.use.readsWithDepth;
        m.coSeq = seq;
      }
      if (!x.qfot && (x.range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) && x.range.baseMipLevel == 0 &&
          x.range.baseArrayLayer == 0)
        any = true;
    }
  }
  if (depthRead) {
    s->lastDepthReadSeq = seq;
    for (CbMv& m : s->mv)  // MV transitioned just before the depth
      if (m.lastReadSeq && m.coSeq != m.lastReadSeq && seq - m.lastReadSeq <= 2) {
        ++m.use.readsWithDepth;
        m.coSeq = m.lastReadSeq;
      }
  }
  if (!any) return;
  std::lock_guard lk(d->chosenMtx);
  for (uint32_t i = 0; i < n; ++i) {
    const BarImg& x = b[i];
    if (x.qfot || !(x.range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) || x.range.baseMipLevel || x.range.baseArrayLayer)
      continue;
    if (!(x.srcA & kWriteAccess) && x.oldL != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) continue;
    if (!readLayout(x.newL, x.dstA) || !(x.dstA & kReadAccess)) continue;
    for (const ColChosen& c : d->colChosen)
      if (c.src == x.image && c.mv) copy.push_back({c, x.newL});
  }
}

void barrierPost(Dev* d, VkCommandBuffer cb, CbState* s,
                 const std::vector<std::pair<ColChosen, VkImageLayout>>& copy) {
  for (const auto& [c, layout] : copy) recordColorCopy(d, cb, s, c, layout);
}

VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier(VkCommandBuffer cb, VkPipelineStageFlags ss, VkPipelineStageFlags ds,
                                              VkDependencyFlags df, uint32_t nm, const VkMemoryBarrier* mb,
                                              uint32_t nb, const VkBufferMemoryBarrier* bb, uint32_t ni,
                                              const VkImageMemoryBarrier* ib) {
  Dev* d = dev(cb);
  if (!ni || !d->colOn.load(std::memory_order_relaxed)) {
    d->CmdPipelineBarrier(cb, ss, ds, df, nm, mb, nb, bb, ni, ib);
    return;
  }
  CbState* s = cbState(d, cb);
  thread_local std::vector<BarImg> bi;
  thread_local std::vector<std::pair<ColChosen, VkImageLayout>> copy;
  bi.clear();
  copy.clear();
  for (uint32_t i = 0; i < ni; ++i)
    bi.push_back({ib[i].image, ib[i].oldLayout, ib[i].newLayout, ib[i].srcAccessMask, ib[i].dstAccessMask,
                  ib[i].subresourceRange, ib[i].srcQueueFamilyIndex != ib[i].dstQueueFamilyIndex});
  barrierPre(d, s, bi.data(), ni, copy);
  d->CmdPipelineBarrier(cb, ss, ds, df, nm, mb, nb, bb, ni, ib);
  if (!copy.empty() && s) barrierPost(d, cb, s, copy);
}

void barrier2(Dev* d, PFN_vkCmdPipelineBarrier2 fn, VkCommandBuffer cb, const VkDependencyInfo* di) {
  if (!di || !di->imageMemoryBarrierCount || !d->colOn.load(std::memory_order_relaxed)) {
    fn(cb, di);
    return;
  }
  CbState* s = cbState(d, cb);
  thread_local std::vector<BarImg> bi;
  thread_local std::vector<std::pair<ColChosen, VkImageLayout>> copy;
  bi.clear();
  copy.clear();
  for (uint32_t i = 0; i < di->imageMemoryBarrierCount; ++i) {
    const VkImageMemoryBarrier2& x = di->pImageMemoryBarriers[i];
    bi.push_back({x.image, x.oldLayout, x.newLayout, x.srcAccessMask, x.dstAccessMask, x.subresourceRange,
                  x.srcQueueFamilyIndex != x.dstQueueFamilyIndex});
  }
  barrierPre(d, s, bi.data(), uint32_t(bi.size()), copy);
  fn(cb, di);
  if (!copy.empty() && s) barrierPost(d, cb, s, copy);
}
VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier2(VkCommandBuffer cb, const VkDependencyInfo* di) {
  Dev* d = dev(cb);
  barrier2(d, d->CmdPipelineBarrier2, cb, di);
}
VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier2KHR(VkCommandBuffer cb, const VkDependencyInfo* di) {
  Dev* d = dev(cb);
  barrier2(d, d->CmdPipelineBarrier2KHR, cb, di);
}

void beginPass(CbState* s, const PassRec& p) {
  s->inPass = true;
  s->cur = p;
  s->cur.draws = 0;
  s->camScans = 0;
  for (CbState::CamSeen& e : s->camSeen) e.key = 0;
  s->camVotes.clear();
}

PassRec endPass(CbState* s) {
  PassRec p = s->cur;
  s->inPass = false;
  s->preCol = VK_NULL_HANDLE;
  s->preHasDepth = false;
  s->preSplit = false;
  if (p.depth || p.draws) s->passes.push_back(p);
  s->cur = PassRec();
  return p;
}

// ---------------------------------------------------------------- hooks

// A colour render target the pre-UI grab may snapshot (gets TRANSFER_SRC): 2D,
// single-sample, a format a swapchain can have, at least 640x360.
bool wantPre(Dev* d, const VkImageCreateInfo* ci) {
  if (!d->preOn || ci->imageType != VK_IMAGE_TYPE_2D || ci->samples != VK_SAMPLE_COUNT_1_BIT ||
      ci->extent.depth != 1 || ci->mipLevels != 1 || isDepthFormat(ci->format) ||
      !(ci->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) || ci->extent.width < 640 || ci->extent.height < 360 ||
      (ci->flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT))
    return false;
  switch (ci->format) {
    case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB: case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
      return true;
    default:
      return false;
  }
}

// A colour image worth tracking as MV / G-buffer candidate (gets TRANSFER_SRC).
bool wantColor(Dev* d, const VkImageCreateInfo* ci) {
  if (!d->colOn.load(std::memory_order_relaxed) || ci->imageType != VK_IMAGE_TYPE_2D || isDepthFormat(ci->format) ||
      ci->samples != VK_SAMPLE_COUNT_1_BIT || ci->extent.depth != 1 || !rawTexelBytes(ci->format))
    return false;
  if (!(ci->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT))) return false;
  if (ci->flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) return false;
  return d->gbufOn || (d->mvOn && mvFormatPrior(ci->format) >= 0);
}

VkResult createImage(Dev* d, VkDevice device, const VkImageCreateInfo* ci, const VkAllocationCallbacks* alloc,
                     VkImage* out) {
  const bool track = ci->imageType == VK_IMAGE_TYPE_2D && isDepthFormat(ci->format);
  VkResult r;
  if (track) {
    VkImageCreateInfo mod = *ci;
    mod.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    r = d->CreateImage(device, &mod, alloc, out);
    if (r != VK_SUCCESS) r = d->CreateImage(device, ci, alloc, out);  // as the game asked
  } else if (const bool wc = wantColor(d, ci), wp = wantPre(d, ci); wc || wp) {
    VkImageCreateInfo mod = *ci;
    mod.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    bool xfer = true;
    r = d->CreateImage(device, &mod, alloc, out);
    if (r != VK_SUCCESS) {
      xfer = (ci->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
      r = d->CreateImage(device, ci, alloc, out);
    }
    if (r != VK_SUCCESS) return r;
    ImgInfo ii;
    ii.format = ci->format;
    ii.extent = ci->extent;
    ii.layers = ci->arrayLayers;
    ii.samples = ci->samples;
    ii.type = ci->imageType;
    ii.xfer = xfer;
    std::unique_lock lk(d->m);
    ii.serial = ++d->imageSerial;
    if (wc) d->colImages[*out] = ii;
    if (wp && xfer) d->preImages[*out] = ii;
    return r;
  } else {
    return d->CreateImage(device, ci, alloc, out);
  }
  if (r != VK_SUCCESS) return r;
  ImgInfo ii;
  ii.format = ci->format;
  ii.extent = ci->extent;
  ii.layers = ci->arrayLayers;
  ii.samples = ci->samples;
  ii.type = ci->imageType;
  std::unique_lock lk(d->m);
  ii.serial = ++d->imageSerial;
  d->images[*out] = ii;
  return r;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateImage(VkDevice device, const VkImageCreateInfo* ci,
                                           const VkAllocationCallbacks* alloc, VkImage* out) {
  Dev* d = dev(device);
  const VkResult r = createImage(d, device, ci, alloc, out);
  if (d->trace && r == VK_SUCCESS && (ci->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {  // REFRAKT_ENGINE_TRACE
    ImgInfo ii;
    ii.format = ci->format;
    ii.extent = ci->extent;
    std::unique_lock lk(d->m);
    d->trImages[*out] = ii;
  }
  return r;
}

// vkd3d-proton sizes placed resources from the create info before creating the
// image (maintenance4): report the requirements of the image CreateImage really makes.
void deviceImageReqs(Dev* d, PFN_vkGetDeviceImageMemoryRequirements fn, VkDevice device,
                     const VkDeviceImageMemoryRequirements* info, VkMemoryRequirements2* out) {
  const VkImageCreateInfo* ci = info ? info->pCreateInfo : nullptr;
  const bool depth = ci && ci->imageType == VK_IMAGE_TYPE_2D && isDepthFormat(ci->format);
  if (depth || (ci && (wantColor(d, ci) || wantPre(d, ci)))) {
    VkImageCreateInfo mod = *ci;
    mod.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT | (depth ? VK_IMAGE_USAGE_SAMPLED_BIT : 0);
    VkDeviceImageMemoryRequirements m = *info;
    m.pCreateInfo = &mod;
    fn(device, &m, out);
    return;
  }
  fn(device, info, out);
}
VKAPI_ATTR void VKAPI_CALL GetDeviceImageMemoryRequirements(VkDevice device, const VkDeviceImageMemoryRequirements* info,
                                                            VkMemoryRequirements2* out) {
  deviceImageReqs(dev(device), dev(device)->GetDeviceImageMemoryRequirements, device, info, out);
}
VKAPI_ATTR void VKAPI_CALL GetDeviceImageMemoryRequirementsKHR(VkDevice device,
                                                               const VkDeviceImageMemoryRequirements* info,
                                                               VkMemoryRequirements2* out) {
  deviceImageReqs(dev(device), dev(device)->GetDeviceImageMemoryRequirementsKHR, device, info, out);
}

VKAPI_ATTR void VKAPI_CALL DestroyImage(VkDevice device, VkImage image, const VkAllocationCallbacks* alloc) {
  Dev* d = dev(device);
  if (image) {
    bool tracked, col = false;
    {
      std::unique_lock lk(d->m);
      tracked = d->images.erase(image) > 0;
      if (!tracked && !d->colImages.empty()) col = d->colImages.erase(image) > 0;
      if (!tracked && !d->preImages.empty()) d->preImages.erase(image);
      if (d->trace) d->trImages.erase(image);
      VkImage cur = image;
      d->preUiImg.compare_exchange_strong(cur, VK_NULL_HANDLE);
    }
    if (tracked) {
      {
        std::lock_guard lk(d->fm);
        d->frame.erase(image);
      }
      std::lock_guard lk(d->chosenMtx);
      if (d->chosen.src == image) {
        d->chosen = Chosen();  // stop copying; present side re-picks
        d->mainDepth = VK_NULL_HANDLE;
      }
    }
    if (col) {
      {
        std::lock_guard lk(d->fm);
        d->colFrame.erase(image);
      }
      std::lock_guard lk(d->chosenMtx);  // stop copying it; the present side drops the target
      auto& c = d->colChosen;
      c.erase(std::remove_if(c.begin(), c.end(), [&](const ColChosen& x) { return x.src == image; }), c.end());
    }
  }
  d->DestroyImage(device, image, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateImageView(VkDevice device, const VkImageViewCreateInfo* ci,
                                               const VkAllocationCallbacks* alloc, VkImageView* out) {
  Dev* d = dev(device);
  VkResult r = d->CreateImageView(device, ci, alloc, out);
  if (r != VK_SUCCESS) return r;
  std::unique_lock lk(d->m);
  if (d->images.count(ci->image)) {
    d->views[*out] = ci->image;
  } else if (ci->subresourceRange.baseMipLevel == 0 && ci->subresourceRange.baseArrayLayer == 0) {
    if (d->colImages.count(ci->image)) d->colViews[*out] = ci->image;
    if (d->preImages.count(ci->image)) d->preViews[*out] = ci->image;
  }
  if (d->swapImgs.count(ci->image)) d->swapViews[*out] = ci->image;
  if (d->trace && d->trImages.count(ci->image)) d->trViews[*out] = ci->image;
  return r;
}

VKAPI_ATTR void VKAPI_CALL DestroyImageView(VkDevice device, VkImageView view, const VkAllocationCallbacks* alloc) {
  Dev* d = dev(device);
  if (view) {
    std::unique_lock lk(d->m);
    if (!d->views.erase(view)) {
      d->colViews.erase(view);
      d->preViews.erase(view);
    }
    if (d->trace) d->trViews.erase(view);
    d->swapViews.erase(view);
  }
  d->DestroyImageView(device, view, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateFramebuffer(VkDevice device, const VkFramebufferCreateInfo* ci,
                                                 const VkAllocationCallbacks* alloc, VkFramebuffer* out) {
  Dev* d = dev(device);
  VkResult r = d->CreateFramebuffer(device, ci, alloc, out);
  if (r != VK_SUCCESS) return r;
  std::vector<VkImageView> v;
  if (!(ci->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) && ci->pAttachments)
    v.assign(ci->pAttachments, ci->pAttachments + ci->attachmentCount);
  std::unique_lock lk(d->m);
  d->framebuffers[*out] = std::move(v);
  return r;
}

VKAPI_ATTR void VKAPI_CALL DestroyFramebuffer(VkDevice device, VkFramebuffer fb, const VkAllocationCallbacks* alloc) {
  Dev* d = dev(device);
  if (fb) {
    std::unique_lock lk(d->m);
    d->framebuffers.erase(fb);
  }
  d->DestroyFramebuffer(device, fb, alloc);
}

template <typename Att>
std::vector<Att> storeDepth(uint32_t n, const Att* a) {
  std::vector<Att> v(a, a + n);
  for (auto& x : v)
    if (isDepthFormat(x.format) && x.storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE) x.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  return v;
}

template <typename Att>
void storeRp(Dev* d, VkRenderPass rp, uint32_t n, const Att* a) {
  std::vector<RpAtt> v(n);
  for (uint32_t i = 0; i < n; ++i) {
    v[i].depth = isDepthFormat(a[i].format);
    v[i].loadOp = a[i].loadOp;
    v[i].initial = a[i].initialLayout;
    v[i].final = a[i].finalLayout;
  }
  std::unique_lock lk(d->m);
  d->renderPasses[rp] = std::move(v);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateRenderPass(VkDevice device, const VkRenderPassCreateInfo* ci,
                                                const VkAllocationCallbacks* alloc, VkRenderPass* out) {
  Dev* d = dev(device);
  // Depth contents must survive the pass to be copied after it (STORE_OP_DONT_CARE
  // would let the driver discard them).
  VkRenderPassCreateInfo mod = *ci;
  auto atts = storeDepth(ci->attachmentCount, ci->pAttachments);
  mod.pAttachments = atts.data();
  VkResult r = d->CreateRenderPass(device, &mod, alloc, out);
  if (r != VK_SUCCESS) r = d->CreateRenderPass(device, ci, alloc, out);
  if (r == VK_SUCCESS) storeRp(d, *out, ci->attachmentCount, ci->pAttachments);
  return r;
}
VKAPI_ATTR VkResult VKAPI_CALL CreateRenderPass2(VkDevice device, const VkRenderPassCreateInfo2* ci,
                                                 const VkAllocationCallbacks* alloc, VkRenderPass* out) {
  Dev* d = dev(device);
  // Depth contents must survive the pass to be copied after it (STORE_OP_DONT_CARE
  // would let the driver discard them).
  VkRenderPassCreateInfo2 mod = *ci;
  auto atts = storeDepth(ci->attachmentCount, ci->pAttachments);
  mod.pAttachments = atts.data();
  VkResult r = d->CreateRenderPass2(device, &mod, alloc, out);
  if (r != VK_SUCCESS) r = d->CreateRenderPass2(device, ci, alloc, out);
  if (r == VK_SUCCESS) storeRp(d, *out, ci->attachmentCount, ci->pAttachments);
  return r;
}
VKAPI_ATTR VkResult VKAPI_CALL CreateRenderPass2KHR(VkDevice device, const VkRenderPassCreateInfo2* ci,
                                                    const VkAllocationCallbacks* alloc, VkRenderPass* out) {
  Dev* d = dev(device);
  // Depth contents must survive the pass to be copied after it (STORE_OP_DONT_CARE
  // would let the driver discard them).
  VkRenderPassCreateInfo2 mod = *ci;
  auto atts = storeDepth(ci->attachmentCount, ci->pAttachments);
  mod.pAttachments = atts.data();
  VkResult r = d->CreateRenderPass2KHR(device, &mod, alloc, out);
  if (r != VK_SUCCESS) r = d->CreateRenderPass2KHR(device, ci, alloc, out);
  if (r == VK_SUCCESS) storeRp(d, *out, ci->attachmentCount, ci->pAttachments);
  return r;
}
VKAPI_ATTR void VKAPI_CALL DestroyRenderPass(VkDevice device, VkRenderPass rp, const VkAllocationCallbacks* alloc) {
  Dev* d = dev(device);
  if (rp) {
    std::unique_lock lk(d->m);
    d->renderPasses.erase(rp);
  }
  d->DestroyRenderPass(device, rp, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL AllocateCommandBuffers(VkDevice device, const VkCommandBufferAllocateInfo* ai,
                                                      VkCommandBuffer* out) {
  Dev* d = dev(device);
  VkResult r = d->AllocateCommandBuffers(device, ai, out);
  if (r != VK_SUCCESS) return r;
  std::unique_lock lk(d->m);
  for (uint32_t i = 0; i < ai->commandBufferCount; ++i) {
    auto st = std::make_unique<CbState>();
    st->pool = ai->commandPool;
    d->cbs[out[i]] = std::move(st);
  }
  g_cbGen.fetch_add(1, std::memory_order_acq_rel);
  return r;
}

VKAPI_ATTR void VKAPI_CALL FreeCommandBuffers(VkDevice device, VkCommandPool pool, uint32_t n,
                                              const VkCommandBuffer* cbs) {
  Dev* d = dev(device);
  {
    std::unique_lock lk(d->m);
    for (uint32_t i = 0; i < n; ++i)
      if (cbs[i]) d->cbs.erase(cbs[i]);
    g_cbGen.fetch_add(1, std::memory_order_acq_rel);
  }
  d->FreeCommandBuffers(device, pool, n, cbs);
}

VKAPI_ATTR VkResult VKAPI_CALL ResetCommandPool(VkDevice device, VkCommandPool pool, VkCommandPoolResetFlags f) {
  Dev* d = dev(device);
  {
    std::shared_lock lk(d->m);
    for (auto& [cb, st] : d->cbs)
      if (st->pool == pool) st->reset();
  }
  return d->ResetCommandPool(device, pool, f);
}

VKAPI_ATTR void VKAPI_CALL DestroyCommandPool(VkDevice device, VkCommandPool pool, const VkAllocationCallbacks* alloc) {
  Dev* d = dev(device);
  if (pool) {
    std::unique_lock lk(d->m);
    for (auto it = d->cbs.begin(); it != d->cbs.end();)
      it = it->second->pool == pool ? d->cbs.erase(it) : std::next(it);
    g_cbGen.fetch_add(1, std::memory_order_acq_rel);
  }
  d->DestroyCommandPool(device, pool, alloc);
}

VKAPI_ATTR VkResult VKAPI_CALL BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi) {
  Dev* d = dev(cb);
  if (CbState* s = cbState(d, cb)) {
    s->reset();
    // pre-UI: the scene, post and UI of one frame can be in different command buffers (DXVK
    // submits the bloom / post composite separately): continue from the last recorded state
    // of this frame (recording order; DXVK records on one thread)
    s->bndEpoch = d->frameEpoch.load(std::memory_order_relaxed);
    if (d->preOn && d->bndSerial.load(std::memory_order_relaxed) == s->bndEpoch) {
      s->bnd = eng::BoundaryState::unpack(d->bndCarry.load(std::memory_order_relaxed));
      s->preSceneCol = d->sceneColCarry.load(std::memory_order_relaxed);
    }
  }
  return d->BeginCommandBuffer(cb, bi);
}

VKAPI_ATTR VkResult VKAPI_CALL ResetCommandBuffer(VkCommandBuffer cb, VkCommandBufferResetFlags f) {
  Dev* d = dev(cb);
  if (CbState* s = cbState(d, cb)) s->reset();
  return d->ResetCommandBuffer(cb, f);
}

// Classic render pass: framebuffer (or imageless list) -> depth image; the
// render pass -> load op and layouts. Records a pre-clear copy if needed.
// Depth test of the next draw: on only when enabled and the compare op is not ALWAYS (D3D9 UI is
// often drawn with ZENABLE and ZFUNC_ALWAYS, which would otherwise count as a scene draw).
inline int effDepthTest(const CbState* s) {
  const int dt = s->pipeDepth >= 0 ? s->pipeDepth : s->depthTest;
  const int cmp = s->pipeCmp >= 0 ? s->pipeCmp : s->dynCmp;
  return dt == 1 && cmp == VK_COMPARE_OP_ALWAYS ? 0 : dt;
}

// REFRAKT_ENGINE_TRACE: one line per draw / pass while a traced frame is recorded.
void traceLine(Dev* d, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
void traceLine(Dev* d, const char* fmt, ...) {
  std::lock_guard lk(d->traceM);
  if (!d->trace) return;
  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(d->trace, fmt, ap);
  va_end(ap);
}

static bool preMatchesLocked(Dev* d, VkImage img);

void beginRenderPass(Dev* d, VkCommandBuffer cb, const VkRenderPassBeginInfo* bi) {
  CbState* s = cbState(d, cb);
  if (!s) return;
  PassRec p;
  p.area = bi->renderArea;
  RpAtt att;
  {
    std::shared_lock lk(d->m);
    const std::vector<VkImageView>* views = nullptr;
    auto fb = d->framebuffers.find(bi->framebuffer);
    if (fb != d->framebuffers.end() && !fb->second.empty()) views = &fb->second;
    std::vector<VkImageView> imageless;
    if (!views) {
      for (auto* n = static_cast<const VkBaseInStructure*>(bi->pNext); n; n = n->pNext)
        if (n->sType == VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO) {
          auto* a = reinterpret_cast<const VkRenderPassAttachmentBeginInfo*>(n);
          imageless.assign(a->pAttachments, a->pAttachments + a->attachmentCount);
          views = &imageless;
        }
    }
    auto rp = d->renderPasses.find(bi->renderPass);
    if (views && rp != d->renderPasses.end() && !d->colViews.empty()) {
      for (size_t i = 0; i < views->size() && i < rp->second.size(); ++i) {
        if (rp->second[i].depth) continue;
        auto cv = d->colViews.find((*views)[i]);
        if (cv != d->colViews.end()) p.cols.push_back({cv->second, rp->second[i].final, uint32_t(i)});
      }
    }
    if (d->preOn && views && rp != d->renderPasses.end()) {
      for (size_t i = 0; i < views->size() && i < rp->second.size(); ++i) {
        if (rp->second[i].depth) {
          s->preHasDepth = true;
          continue;
        }
        auto pv = d->preViews.find((*views)[i]);
        if (pv != d->preViews.end() && !s->preCol && preMatchesLocked(d, pv->second)) s->preCol = pv->second;
        s->preDyn = false;
      }
    }
    s->trCol = VK_NULL_HANDLE;
    if (d->trace && views && rp != d->renderPasses.end())
      for (size_t i = 0; i < views->size() && i < rp->second.size() && !s->trCol; ++i)
        if (!rp->second[i].depth)
          if (auto tv = d->trViews.find((*views)[i]); tv != d->trViews.end()) s->trCol = tv->second;
    if (views && rp != d->renderPasses.end()) {
      for (size_t i = 0; i < views->size() && i < rp->second.size(); ++i) {
        if (!rp->second[i].depth) continue;
        auto vi = d->views.find((*views)[i]);
        if (vi == d->views.end()) continue;
        p.depth = vi->second;
        att = rp->second[i];
        p.layout = att.final;
        break;
      }
    }
  }
  if (p.depth && att.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) clearEvent(d, cb, s, p.depth, att.initial);
  p.cleared = p.depth && att.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
  // copy-extend: a pass that does not LOAD depth (CLEAR, DONT_CARE, NONE) starts from no scene depth
  p.noExtend = p.depth && att.loadOp != VK_ATTACHMENT_LOAD_OP_LOAD;
  beginPass(s, p);
  if (d->traceOn.load(std::memory_order_relaxed))
    traceLine(d, "B rp cb=%p col=%p depth=%p clear=%d area=%ux%u\n", (void*)cb, (void*)s->trCol, (void*)p.depth,
              int(p.cleared), bi->renderArea.extent.width, bi->renderArea.extent.height);
}

void endRenderPass(Dev* d, VkCommandBuffer cb) {
  CbState* s = cbState(d, cb);
  if (!s) return;
  PassRec p = endPass(s);
  passEnded(d, cb, s, p);
  colPassEnded(d, cb, s, p);
}

VKAPI_ATTR void VKAPI_CALL CmdBeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo* bi,
                                              VkSubpassContents c) {
  Dev* d = dev(cb);
  beginRenderPass(d, cb, bi);
  d->CmdBeginRenderPass(cb, bi, c);
}
VKAPI_ATTR void VKAPI_CALL CmdBeginRenderPass2(VkCommandBuffer cb, const VkRenderPassBeginInfo* bi,
                                               const VkSubpassBeginInfo* sb) {
  Dev* d = dev(cb);
  beginRenderPass(d, cb, bi);
  d->CmdBeginRenderPass2(cb, bi, sb);
}
VKAPI_ATTR void VKAPI_CALL CmdBeginRenderPass2KHR(VkCommandBuffer cb, const VkRenderPassBeginInfo* bi,
                                                  const VkSubpassBeginInfo* sb) {
  Dev* d = dev(cb);
  beginRenderPass(d, cb, bi);
  d->CmdBeginRenderPass2KHR(cb, bi, sb);
}
VKAPI_ATTR void VKAPI_CALL CmdEndRenderPass(VkCommandBuffer cb) {
  Dev* d = dev(cb);
  d->CmdEndRenderPass(cb);
  endRenderPass(d, cb);
}
VKAPI_ATTR void VKAPI_CALL CmdEndRenderPass2(VkCommandBuffer cb, const VkSubpassEndInfo* se) {
  Dev* d = dev(cb);
  d->CmdEndRenderPass2(cb, se);
  endRenderPass(d, cb);
}
VKAPI_ATTR void VKAPI_CALL CmdEndRenderPass2KHR(VkCommandBuffer cb, const VkSubpassEndInfo* se) {
  Dev* d = dev(cb);
  d->CmdEndRenderPass2KHR(cb, se);
  endRenderPass(d, cb);
}

// Dynamic rendering (DXVK 2, vkd3d-proton): attachments and layouts are explicit.
void beginRendering(Dev* d, VkCommandBuffer cb, const VkRenderingInfo* ri) {
  CbState* s = cbState(d, cb);
  if (!s) return;
  PassRec p;
  p.area = ri->renderArea;
  bool cleared = false, noLoad = false;
  {
    std::shared_lock lk(d->m);
    const VkRenderingAttachmentInfo* a = ri->pDepthAttachment && ri->pDepthAttachment->imageView
                                             ? ri->pDepthAttachment
                                             : nullptr;
    if (a) {
      auto vi = d->views.find(a->imageView);
      if (vi != d->views.end()) {
        p.depth = vi->second;
        p.layout = a->imageLayout;
        cleared = a->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
        noLoad = a->loadOp != VK_ATTACHMENT_LOAD_OP_LOAD;
      }
    }
    s->trCol = VK_NULL_HANDLE;
    if (d->trace && ri->pColorAttachments)
      for (uint32_t i = 0; i < ri->colorAttachmentCount && !s->trCol; ++i)
        if (auto tv = d->trViews.find(ri->pColorAttachments[i].imageView); tv != d->trViews.end()) s->trCol = tv->second;
    if (!d->colViews.empty() && ri->pColorAttachments)
      for (uint32_t i = 0; i < ri->colorAttachmentCount; ++i) {
        auto cv = d->colViews.find(ri->pColorAttachments[i].imageView);
        if (cv != d->colViews.end()) p.cols.push_back({cv->second, ri->pColorAttachments[i].imageLayout, i});
      }
  }
  p.suspending = (ri->flags & VK_RENDERING_SUSPENDING_BIT) != 0;
  if (p.depth && cleared && !(ri->flags & VK_RENDERING_RESUMING_BIT)) clearEvent(d, cb, s, p.depth, p.layout);
  p.cleared = p.depth && cleared && !(ri->flags & VK_RENDERING_RESUMING_BIT);
  p.noExtend = p.depth && noLoad && !(ri->flags & VK_RENDERING_RESUMING_BIT);
  beginPass(s, p);
  if (d->traceOn.load(std::memory_order_relaxed)) {
    // every colour attachment: image:WxH:format (G-buffer layouts)
    std::string atts;
    {
      std::shared_lock lk(d->m);
      for (uint32_t i = 0; ri->pColorAttachments && i < ri->colorAttachmentCount; ++i) {
        char b[96];
        VkImage im = VK_NULL_HANDLE;
        ImgInfo ii{};
        if (auto tv = d->trViews.find(ri->pColorAttachments[i].imageView); tv != d->trViews.end()) {
          im = tv->second;
          if (auto ti = d->trImages.find(im); ti != d->trImages.end()) ii = ti->second;
        }
        std::snprintf(b, sizeof b, " a%u=%p:%ux%u:%d", i, (void*)im, ii.extent.width, ii.extent.height, int(ii.format));
        atts += b;
      }
    }
    traceLine(d, "B dyn cb=%p col=%p n=%u depth=%p clear=%d flags=%x area=%ux%u%s\n", (void*)cb, (void*)s->trCol,
              ri->colorAttachmentCount, (void*)p.depth, int(p.cleared), unsigned(ri->flags), ri->renderArea.extent.width,
              ri->renderArea.extent.height, atts.c_str());
  }
}

// Depth (and chosen colour targets) must survive the pass: STORE_OP_DONT_CARE -> STORE.
// Pre-UI grab: note the pass's snapshot-compatible colour attachment and whether we
// can end / restart it around a copy (no pNext, no suspend/resume, no resolves,
// no secondary command buffers). Returns true when its store ops must become STORE.
// Snapshot target match (caller holds d->m): same size as the swapchain and a format the
// split can read as the swapchain's. Only such draws count as pre-UI boundary candidates
// (HDR/bloom targets of other formats or sizes are post-processing, not the UI).
static bool preMatchesLocked(Dev* d, VkImage img) {
  auto it = d->preImages.find(img);
  if (it == d->preImages.end()) return false;
  std::lock_guard lk(d->preM);
  return d->preTargets[0] && preUiCompatible(it->second.format, d->preFmt) &&
         it->second.extent.width == d->preExt.width && it->second.extent.height == d->preExt.height;
}

bool preBeginRendering(Dev* d, CbState* s, const VkRenderingInfo* ri, bool khr) {
  s->preCol = VK_NULL_HANDLE;
  s->preSplit = false;
  s->preDyn = true;
  s->preHasDepth = (ri->pDepthAttachment && ri->pDepthAttachment->imageView) ||
                   (ri->pStencilAttachment && ri->pStencilAttachment->imageView);
  if (!ri->pColorAttachments) return false;
  {
    std::shared_lock lk(d->m);
    // A pass into a swapchain image that is not the UI image is the present blit (DXVK): the frame's
    // recording is over. Stop carrying its boundary state, because DXVK may record the next frame's
    // command buffers before this frame's vkQueuePresentKHR (TF2 native: the next scene otherwise
    // continues as "after the post composite" with this frame's snapshot already taken).
    if (d->blitEnd && !d->swapViews.empty())
      for (uint32_t i = 0; i < ri->colorAttachmentCount; ++i)
        if (auto pv = d->swapViews.find(ri->pColorAttachments[i].imageView);
            pv != d->swapViews.end() &&
            pv->second != d->preUiImg.load(std::memory_order_relaxed)) {
          d->frameEpoch.fetch_add(1, std::memory_order_relaxed);  // the cb's next draw resets its state
          break;
        }
    for (uint32_t i = 0; i < ri->colorAttachmentCount && !s->preCol; ++i) {
      auto pv = d->preViews.find(ri->pColorAttachments[i].imageView);
      if (pv != d->preViews.end() && preMatchesLocked(d, pv->second)) {
        s->preCol = pv->second;
        s->preColLayout = ri->pColorAttachments[i].imageLayout;
      }
    }
  }
  if (!s->preCol) return false;
  int why = 0;  // first reason the pass cannot be split (debug log)
  if (ri->pNext) why = 1;
  else if (ri->flags & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)) why = 2;
  else if (ri->flags & VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) why = 3;
  // attachment pNext: only VkRenderingAttachmentFlagsInfoKHR (DXVK 3 with maintenance10), deep-copied below
  auto okNext = [](const void* n) {
    auto* b = static_cast<const VkBaseInStructure*>(n);
    return !b || (b->sType == VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR && !b->pNext);
  };
  auto plain = [&](const VkRenderingAttachmentInfo* a) {
    return !a || (okNext(a->pNext) && a->resolveMode == VK_RESOLVE_MODE_NONE);
  };
  int attS = 0, attR = 0;
  for (uint32_t i = 0; !why && i < ri->colorAttachmentCount; ++i)
    if (!plain(&ri->pColorAttachments[i])) {
      why = 4;
      attS = ri->pColorAttachments[i].pNext ? int(static_cast<const VkBaseInStructure*>(ri->pColorAttachments[i].pNext)->sType) : 0;
      attR = int(ri->pColorAttachments[i].resolveMode);
    }
  if (!why && !(plain(ri->pDepthAttachment) && plain(ri->pStencilAttachment))) why = 5;
  if (why) {
    static std::atomic<uint32_t> logged{0};
    if (d->debug && !(logged.fetch_or(1u << why) & (1u << why)))
      refrakt::log(Level::Info, "pre-UI: pass not splittable (reason %d: 1 pNext sType %d, 2 suspend/resume, "
                   "3 secondary cbs, 4/5 attachment pNext or resolve; attachment pNext sType %d resolve %d)", why,
                   ri->pNext ? int(static_cast<const VkBaseInStructure*>(ri->pNext)->sType) : 0, attS, attR);
    return false;
  }
  s->preSplit = true;
  s->preKhr = khr;
  s->preRi = *ri;
  s->preCols.assign(ri->pColorAttachments, ri->pColorAttachments + ri->colorAttachmentCount);
  s->preColFlags.resize(s->preCols.size() + 2);  // + depth, stencil; never reallocated while pointed to
  auto deep = [](VkRenderingAttachmentInfo& a, VkRenderingAttachmentFlagsInfoKHR& f) {
    if (!a.pNext) return;
    f = *static_cast<const VkRenderingAttachmentFlagsInfoKHR*>(a.pNext);
    f.pNext = nullptr;
    a.pNext = &f;
  };
  for (size_t i = 0; i < s->preCols.size(); ++i) {
    auto& a = s->preCols[i];
    deep(a, s->preColFlags[i]);
    if (a.imageView && a.storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE) a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  }
  s->preHasD = ri->pDepthAttachment != nullptr;
  s->preHasS = ri->pStencilAttachment != nullptr;
  if (s->preHasD) {
    s->preDepth = *ri->pDepthAttachment;
    deep(s->preDepth, s->preColFlags[s->preCols.size()]);
  }
  if (s->preHasS) {
    s->preStencil = *ri->pStencilAttachment;
    deep(s->preStencil, s->preColFlags[s->preCols.size() + 1]);
  }
  for (VkRenderingAttachmentInfo* a : {&s->preDepth, &s->preStencil})
    if (a->imageView && a->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE) a->storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  return true;
}

void beginRenderingHook(Dev* d, PFN_vkCmdBeginRendering fn, VkCommandBuffer cb, const VkRenderingInfo* ri) {
  beginRendering(d, cb, ri);
  if (d->preOn) {
    CbState* s = cbState(d, cb);
    if (s && s->inPass && preBeginRendering(d, s, ri, fn == d->CmdBeginRenderingKHR && fn != d->CmdBeginRendering)) {
      // the first half of a split pass must keep its results (STORE), the rest as the app asked
      VkRenderingInfo mod = *ri;
      mod.pColorAttachments = s->preCols.data();
      if (s->preHasD) mod.pDepthAttachment = &s->preDepth;
      if (s->preHasS) mod.pStencilAttachment = ri->pStencilAttachment == ri->pDepthAttachment ? &s->preDepth : &s->preStencil;
      fn(cb, &mod);
      return;
    }
  }
  const bool patchDepth = ri->pDepthAttachment && ri->pDepthAttachment->storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE;
  thread_local std::vector<VkRenderingAttachmentInfo> cols;
  bool patchCol = false;
  if (d->colOn.load(std::memory_order_relaxed) && ri->colorAttachmentCount && ri->pColorAttachments) {
    CbState* s = cbState(d, cb);
    if (s && s->inPass && !s->cur.cols.empty()) {
      std::lock_guard lk(d->chosenMtx);
      for (const ColAtt& a : s->cur.cols) {
        if (a.index >= ri->colorAttachmentCount ||
            ri->pColorAttachments[a.index].storeOp != VK_ATTACHMENT_STORE_OP_DONT_CARE)
          continue;
        for (const ColChosen& c : d->colChosen)
          if (c.src == a.img) {
            if (!patchCol) cols.assign(ri->pColorAttachments, ri->pColorAttachments + ri->colorAttachmentCount);
            patchCol = true;
            cols[a.index].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
          }
      }
    }
  }
  if (!patchDepth && !patchCol) {
    fn(cb, ri);
    return;
  }
  VkRenderingInfo mod = *ri;
  VkRenderingAttachmentInfo da{};
  if (patchDepth) {
    da = *ri->pDepthAttachment;
    da.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    mod.pDepthAttachment = &da;
    if (ri->pStencilAttachment == ri->pDepthAttachment) mod.pStencilAttachment = &da;
  }
  if (patchCol) mod.pColorAttachments = cols.data();
  fn(cb, &mod);
}

VKAPI_ATTR void VKAPI_CALL CmdBeginRendering(VkCommandBuffer cb, const VkRenderingInfo* ri) {
  Dev* d = dev(cb);
  beginRenderingHook(d, d->CmdBeginRendering, cb, ri);
}
VKAPI_ATTR void VKAPI_CALL CmdBeginRenderingKHR(VkCommandBuffer cb, const VkRenderingInfo* ri) {
  Dev* d = dev(cb);
  beginRenderingHook(d, d->CmdBeginRenderingKHR, cb, ri);
}
VKAPI_ATTR void VKAPI_CALL CmdEndRendering(VkCommandBuffer cb) {
  Dev* d = dev(cb);
  d->CmdEndRendering(cb);
  endRenderPass(d, cb);
}
VKAPI_ATTR void VKAPI_CALL CmdEndRenderingKHR(VkCommandBuffer cb) {
  Dev* d = dev(cb);
  d->CmdEndRenderingKHR(cb);
  endRenderPass(d, cb);
}

VKAPI_ATTR void VKAPI_CALL CmdClearDepthStencilImage(VkCommandBuffer cb, VkImage image, VkImageLayout layout,
                                                     const VkClearDepthStencilValue* v, uint32_t n,
                                                     const VkImageSubresourceRange* ranges) {
  Dev* d = dev(cb);
  CbState* s = cbState(d, cb);
  if (s && !s->inPass) clearEvent(d, cb, s, image, layout);
  d->CmdClearDepthStencilImage(cb, image, layout, v, n, ranges);
}

// A depth clear inside a render pass (vkCmdClearAttachments, e.g. D3D9 Clear(ZBUFFER) before a 2D/overlay
// pass): the depth at the end of this pass is not the scene's, so copy-extend must not copy it.
VKAPI_ATTR void VKAPI_CALL CmdClearAttachments(VkCommandBuffer cb, uint32_t na, const VkClearAttachment* atts,
                                               uint32_t nr, const VkClearRect* rects) {
  Dev* d = dev(cb);
  if (CbState* s = cbState(d, cb); s && s->inPass && s->cur.depth)
    for (uint32_t i = 0; i < na; ++i)
      if (atts[i].aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) s->cur.noExtend = true;
  d->CmdClearAttachments(cb, na, atts, nr, rects);
}

// ---------------------------------------------------------------- engine camera (recording threads)
//
// Source on DXVK: every draw's vertex shader constants are a slice of a
// constant buffer whose device address DXVK passes in push data
// (VK_EXT_descriptor_heap) or push constants (descriptor buffer / BDA path).
// On discrete GPUs the slice is filled from a host-visible staging buffer by
// a vkCmdCopyBuffer recorded before the draw (d3d9.deviceLocalConstantBuffers),
// else the buffer itself is host-mapped. For draws of the main depth pass the
// 8-byte values of the push shadow that are tracked device addresses are
// resolved to host memory and scanned for a perspective matrix (cam_logic.h).
// Only reads; the game's commands are never changed.

constexpr uint32_t kCamScansPerPass = 64;  // draws per pass whose constants are scanned
constexpr size_t kCamReadBytes = 512;      // constants read per address (32 x float4)

// Host pointer of `va` and the bytes readable from there (shared lock on camM held).
const uint8_t* camHost(Dev* d, uint64_t va, size_t& avail) {
  const size_t N = d->camDma.size();
  for (size_t k = 0; k < N; ++k) {
    const Dev::DmaReg& r = d->camDma[(d->camDmaNext + N - 1 - k) % N];
    if (!r.host || !r.va) continue;
    if (va >= r.va && va < r.va + r.size) {
      avail = size_t(r.va + r.size - va);
      return r.host + (va - r.va);
    }
  }
  auto it = d->camVa.upper_bound(va);
  if (it == d->camVa.begin()) return nullptr;
  --it;
  auto b = d->camBufs.find(it->second);
  if (b == d->camBufs.end() || va >= b->second.va + b->second.size) return nullptr;
  auto m = d->camMems.find(b->second.mem);
  if (m == d->camMems.end() || !m->second.map) return nullptr;
  const VkDeviceSize off = b->second.memOff + (va - b->second.va);
  if (off < m->second.off || off >= m->second.off + m->second.size) return nullptr;
  avail = size_t(std::min<VkDeviceSize>(b->second.va + b->second.size - va, m->second.off + m->second.size - off));
  return m->second.map + (off - m->second.off);
}

// REFRAKT_CAM_STAGED=1: the descriptor path reads a staging copy's source instead of the destination.
// Opt-in: in TF2 (DXVK 2.3, 2026-12-14) no constant buffer was fed by a copy (0 staged reads in the
// A/B) and the ring lookup per descriptor cost ~1.7 ms CPU/frame.
bool camStagedReads() {
  static const bool on = [] {
    const char* e = std::getenv("REFRAKT_CAM_STAGED");
    return e && *e == '1';
  }();
  return on;
}

// Host pointer of the staging source of (buf, off) if a recent vkCmdCopyBuffer wrote it (lock on camM held).
const uint8_t* camDmaHost(Dev* d, VkBuffer buf, VkDeviceSize off, VkDeviceSize& avail) {
  const size_t N = d->camDma.size();
  for (size_t k = 0; k < N; ++k) {
    const Dev::DmaReg& r = d->camDma[(d->camDmaNext + N - 1 - k) % N];
    if (!r.host || r.buf != buf) continue;
    if (off >= r.off && off < r.off + r.size) {
      avail = r.off + r.size - off;
      return r.host + (off - r.off);
    }
  }
  return nullptr;
}

// Host pointer of a buffer's start, nullptr unless host-mapped (lock on camM held).
const uint8_t* camBufHost(Dev* d, VkBuffer buf, VkDeviceSize& size) {
  auto b = d->camBufs.find(buf);
  if (b == d->camBufs.end() || !b->second.mem) return nullptr;
  auto m = d->camMems.find(b->second.mem);
  if (m == d->camMems.end() || !m->second.map || b->second.memOff < m->second.off) return nullptr;
  size = b->second.size;
  return m->second.map + (b->second.memOff - m->second.off);
}

// REFRAKT_CAMERA_DUMP=file: raw records of what the scan reads (offline analysis):
// u32 kind (1 push shadow, 2 constants), u32 bytes, u64 key, then the bytes. Capped at ~64 MB.
void camDumpRec(Dev* d, uint32_t kind, uint64_t key, const void* p, uint32_t n) {
  if (!d->camDump) return;
  std::lock_guard lk(d->camDumpMtx);
  if (d->camDumpBytes > (64u << 20)) return;
  std::fwrite(&kind, 4, 1, d->camDump);
  std::fwrite(&n, 4, 1, d->camDump);
  std::fwrite(&key, 8, 1, d->camDump);
  std::fwrite(p, 1, n, d->camDump);
  d->camDumpBytes += 16 + n;
}

struct CamTimer {  // adds the scope's duration to Dev::camNs (per-frame CPU cost of the camera search)
  Dev* d;
  Clock::time_point t0 = Clock::now();
  explicit CamTimer(Dev* dv) : d(dv) {}
  ~CamTimer() {
    d->camNs.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count()),
                       std::memory_order_relaxed);
  }
};

uint64_t camHash(const void* p, size_t n) {  // FNV-1a over 8-byte words
  uint64_t h = 1469598103934665603ull, w;
  for (size_t i = 0; i + 8 <= n; i += 8) {
    std::memcpy(&w, static_cast<const uint8_t*>(p) + i, 8);
    h = (h ^ w) * 1099511628211ull;
  }
  return h ^ n;
}

// true (and the cached matrices voted) when this block was searched recently in this pass
bool camSeenHit(CbState* s, uint64_t key, uint64_t hash) {
  for (const CbState::CamSeen& e : s->camSeen)
    if (e.key == key && e.hash == hash) {
      for (uint32_t i = 0; i < e.k; ++i) s->camVotes.add(e.m[i]);
      return true;
    }
  return false;
}

void camSeenAdd(CbState* s, uint64_t key, uint64_t hash, const std::array<float, 16>* found, size_t k) {
  CbState::CamSeen& e = s->camSeen[s->camSeenNext++ % s->camSeen.size()];
  e.key = key;
  e.hash = hash;
  e.k = uint32_t(std::min<size_t>(k, e.m.size()));
  for (uint32_t i = 0; i < e.k; ++i) e.m[i] = found[i];
}

void camScan(Dev* d, CbState* s) {
  CamTimer timer(d);
  ++s->camScans;
  const uint64_t lo = d->camVaMin.load(std::memory_order_relaxed), hi = d->camVaMax.load(std::memory_order_relaxed);
  alignas(16) float buf[kCamReadBytes / 4];
  std::array<float, 16> found[4];
  d->camScansN.fetch_add(1, std::memory_order_relaxed);
  camDumpRec(d, 1, s->cur.draws, s->push.data(), s->pushEnd);
  for (uint32_t o = 0; o + 8 <= s->pushEnd; o += 8) {
    uint64_t va;
    std::memcpy(&va, s->push.data() + o, 8);
    if (va < lo || va >= hi || (va & 15)) continue;
    size_t n = 0;
    {
      std::shared_lock lk(d->camM);
      size_t avail = 0;
      const uint8_t* p = camHost(d, va, avail);
      if (!p) continue;
      n = std::min(avail, kCamReadBytes) & ~size_t(15);
      std::memcpy(buf, p, n);
    }
    const uint64_t hh = camHash(buf, n);
    if (camSeenHit(s, va, hh)) continue;
    d->camHitsN.fetch_add(1, std::memory_order_relaxed);
    camDumpRec(d, 2, va, buf, uint32_t(n));
    const size_t k = findViewProj(buf, n / 16, found, 4);
    camSeenAdd(s, va, hh, found, k);
    for (size_t i = 0; i < k; ++i) s->camVotes.add(found[i]);
    if (k) d->camMatsN.fetch_add(k, std::memory_order_relaxed);
  }
  // DXVK 2.x: constant buffers are uniform buffer descriptors of the bound sets
  if (!d->camHaveSetUbos.load(std::memory_order_relaxed)) return;
  for (VkDescriptorSet set : s->gfxSets) {
    if (!set) continue;
    std::shared_lock lk(d->camM);
    auto it = d->camSetUbos.find(set);
    if (it == d->camSetUbos.end()) continue;
    for (const VkDescriptorBufferInfo& bi : it->second) {
      VkDeviceSize avail = 0;
      const bool staged = camStagedReads();
      const uint8_t* src = staged ? camDmaHost(d, bi.buffer, bi.offset, avail) : nullptr;  // staged: read the source
      if (src) {
        d->camStagedN.fetch_add(1, std::memory_order_relaxed);
      } else {
        VkDeviceSize size = 0;
        const uint8_t* base = camBufHost(d, bi.buffer, size);
        if (!base || bi.offset >= size) continue;
        src = base + bi.offset;
        avail = size - bi.offset;
      }
      const uint64_t key = reinterpret_cast<uint64_t>(src);
      if (bi.range != VK_WHOLE_SIZE) avail = std::min(avail, bi.range);
      const size_t n = std::min<size_t>(size_t(avail), kCamReadBytes) & ~size_t(15);
      std::memcpy(buf, src, n);
      const uint64_t hh = camHash(buf, n);
      if (camSeenHit(s, key, hh)) continue;
      d->camHitsN.fetch_add(1, std::memory_order_relaxed);
      camDumpRec(d, 3, key, buf, uint32_t(n));
      const size_t k = findViewProj(buf, n / 16, found, 4);
      camSeenAdd(s, key, hh, found, k);
      for (size_t i = 0; i < k; ++i) s->camVotes.add(found[i]);
      if (k) d->camMatsN.fetch_add(k, std::memory_order_relaxed);
    }
  }
}

// ---- descriptor sets (DXVK 2.x): set -> its uniform buffer descriptors
VkResult createTpl(Dev* d, PFN_vkCreateDescriptorUpdateTemplate fn, VkDevice device,
                   const VkDescriptorUpdateTemplateCreateInfo* ci, const VkAllocationCallbacks* alloc,
                   VkDescriptorUpdateTemplate* t) {
  VkResult r = fn(device, ci, alloc, t);
  if (r == VK_SUCCESS && d->camOn && ci->templateType == VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET) {
    std::vector<Dev::TplUbo> u;
    for (uint32_t i = 0; i < ci->descriptorUpdateEntryCount; ++i) {
      const auto& e = ci->pDescriptorUpdateEntries[i];
      if (e.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER)
        u.push_back({uint32_t(e.offset), uint32_t(e.stride), e.descriptorCount});
    }
    if (!u.empty()) {
      std::unique_lock lk(d->camM);
      d->camTpl[*t] = std::move(u);
    }
  }
  return r;
}
VKAPI_ATTR VkResult VKAPI_CALL CreateDescriptorUpdateTemplate(VkDevice device,
                                                              const VkDescriptorUpdateTemplateCreateInfo* ci,
                                                              const VkAllocationCallbacks* alloc,
                                                              VkDescriptorUpdateTemplate* t) {
  Dev* d = dev(device);
  return createTpl(d, d->CreateDescriptorUpdateTemplate, device, ci, alloc, t);
}
VKAPI_ATTR VkResult VKAPI_CALL CreateDescriptorUpdateTemplateKHR(VkDevice device,
                                                                 const VkDescriptorUpdateTemplateCreateInfo* ci,
                                                                 const VkAllocationCallbacks* alloc,
                                                                 VkDescriptorUpdateTemplate* t) {
  Dev* d = dev(device);
  return createTpl(d, d->CreateDescriptorUpdateTemplateKHR, device, ci, alloc, t);
}
void camTplDestroyed(Dev* d, VkDescriptorUpdateTemplate t) {
  if (!d->camOn || !t) return;
  std::unique_lock lk(d->camM);
  d->camTpl.erase(t);
}
VKAPI_ATTR void VKAPI_CALL DestroyDescriptorUpdateTemplate(VkDevice device, VkDescriptorUpdateTemplate t,
                                                           const VkAllocationCallbacks* alloc) {
  Dev* d = dev(device);
  camTplDestroyed(d, t);
  d->DestroyDescriptorUpdateTemplate(device, t, alloc);
}
VKAPI_ATTR void VKAPI_CALL DestroyDescriptorUpdateTemplateKHR(VkDevice device, VkDescriptorUpdateTemplate t,
                                                              const VkAllocationCallbacks* alloc) {
  Dev* d = dev(device);
  camTplDestroyed(d, t);
  d->DestroyDescriptorUpdateTemplateKHR(device, t, alloc);
}
void camTplUpdate(Dev* d, VkDescriptorSet set, VkDescriptorUpdateTemplate t, const void* data) {
  if (!d->camOn || !data) return;
  CamTimer timer(d);
  std::unique_lock lk(d->camM);
  auto it = d->camTpl.find(t);
  if (it == d->camTpl.end()) return;
  auto& v = d->camSetUbos[set];
  v.clear();
  for (const Dev::TplUbo& e : it->second)
    for (uint32_t i = 0; i < e.count; ++i)
      v.push_back(*reinterpret_cast<const VkDescriptorBufferInfo*>(static_cast<const uint8_t*>(data) + e.offset +
                                                                   size_t(i) * e.stride));
  d->camHaveSetUbos.store(true, std::memory_order_relaxed);
}
VKAPI_ATTR void VKAPI_CALL UpdateDescriptorSetWithTemplate(VkDevice device, VkDescriptorSet set,
                                                           VkDescriptorUpdateTemplate t, const void* data) {
  Dev* d = dev(device);
  camTplUpdate(d, set, t, data);
  d->UpdateDescriptorSetWithTemplate(device, set, t, data);
}
VKAPI_ATTR void VKAPI_CALL UpdateDescriptorSetWithTemplateKHR(VkDevice device, VkDescriptorSet set,
                                                              VkDescriptorUpdateTemplate t, const void* data) {
  Dev* d = dev(device);
  camTplUpdate(d, set, t, data);
  d->UpdateDescriptorSetWithTemplateKHR(device, set, t, data);
}
VKAPI_ATTR void VKAPI_CALL UpdateDescriptorSets(VkDevice device, uint32_t nw, const VkWriteDescriptorSet* w,
                                                uint32_t nc, const VkCopyDescriptorSet* c) {
  Dev* d = dev(device);
  if (d->camOn)
    for (uint32_t i = 0; i < nw; ++i) {
      if (w[i].descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || !w[i].pBufferInfo) continue;
      std::unique_lock lk(d->camM);
      auto& v = d->camSetUbos[w[i].dstSet];
      if (w[i].dstBinding == 0 && w[i].dstArrayElement == 0) v.clear();
      for (uint32_t k = 0; k < w[i].descriptorCount && v.size() < 16; ++k) v.push_back(w[i].pBufferInfo[k]);
      d->camHaveSetUbos.store(true, std::memory_order_relaxed);
    }
  d->UpdateDescriptorSets(device, nw, w, nc, c);
}
VKAPI_ATTR void VKAPI_CALL CmdBindDescriptorSets(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout l,
                                                 uint32_t first, uint32_t n, const VkDescriptorSet* sets, uint32_t nd,
                                                 const uint32_t* dyn) {
  Dev* d = dev(cb);
  if (d->camOn && bp == VK_PIPELINE_BIND_POINT_GRAPHICS)
    if (CbState* s = cbState(d, cb))
      for (uint32_t i = 0; i < n; ++i)
        if (first + i < s->gfxSets.size()) s->gfxSets[first + i] = sets[i];
  d->CmdBindDescriptorSets(cb, bp, l, first, n, sets, nd, dyn);
}

inline void camDraw(Dev* d, CbState* s) {
  if (!d->camOn || !s->inPass || s->camScans >= kCamScansPerPass) return;
  const VkImage main = d->mainDepth.load(std::memory_order_relaxed);
  if (!main || s->cur.depth != main) return;
  camScan(d, s);
}

void camPush(Dev* d, VkCommandBuffer cb, uint32_t offset, uint32_t size, const void* data) {
  if (!d->camOn || !data) return;
  CbState* s = cbState(d, cb);
  if (!s || offset >= s->push.size()) return;
  const uint32_t n = std::min<uint32_t>(size, uint32_t(s->push.size()) - offset);
  std::memcpy(s->push.data() + offset, data, n);
  s->pushEnd = std::max(s->pushEnd, offset + n);
}

void camTrackVa(Dev* d, VkBuffer buf, uint64_t va) {
  if (!va) return;
  std::unique_lock lk(d->camM);
  auto it = d->camBufs.find(buf);
  if (it == d->camBufs.end()) return;
  if (it->second.va && it->second.va != va) d->camVa.erase(it->second.va);
  it->second.va = va;
  d->camVa[va] = buf;
  uint64_t cur = d->camVaMin.load();
  while (va < cur && !d->camVaMin.compare_exchange_weak(cur, va)) {}
  const uint64_t end = va + it->second.size;
  cur = d->camVaMax.load();
  while (end > cur && !d->camVaMax.compare_exchange_weak(cur, end)) {}
}

void camCopy(Dev* d, VkBuffer src, VkBuffer dst, uint32_t n, const VkDeviceSize* srcOff, const VkDeviceSize* dstOff,
             const VkDeviceSize* size, uint32_t stride) {
  CamTimer timer(d);
  std::unique_lock lk(d->camM);
  // Destinations with a device address (DXVK 3 push data) or bound as uniform buffer descriptors
  // (DXVK 2.x): any buffer we track. The copy runs on the GPU later, so the destination's own
  // memory still holds an OLDER frame's constants while the command buffer is recorded; the
  // staging source already holds this draw's (TF2 one-frame-off camera, 2026-12-11).
  auto db = d->camBufs.find(dst);
  if (db == d->camBufs.end()) return;
  // without a device address only the descriptor path reads it: skip until uniform-buffer sets are seen
  // (keeps the ring for the push-data path and the scan cost down in DXVK 3)
  if (!db->second.va && !(camStagedReads() && d->camHaveSetUbos.load(std::memory_order_relaxed))) return;
  VkDeviceSize srcSize = 0;
  const uint8_t* host = camBufHost(d, src, srcSize);
  if (!host) return;
  auto at = [stride](const VkDeviceSize* p, uint32_t i) {
    return *reinterpret_cast<const VkDeviceSize*>(reinterpret_cast<const uint8_t*>(p) + size_t(i) * stride);
  };
  for (uint32_t i = 0; i < n; ++i) {
    const VkDeviceSize so = at(srcOff, i), dof = at(dstOff, i), sz = at(size, i);
    if (!sz || so + sz > srcSize) continue;
    Dev::DmaReg& r = d->camDma[d->camDmaNext++ % d->camDma.size()];
    r.va = db->second.va ? db->second.va + dof : 0;
    r.buf = dst;
    r.off = dof;
    r.size = sz;
    r.host = host + so;
  }
}

VKAPI_ATTR VkResult VKAPI_CALL CreateBuffer(VkDevice device, const VkBufferCreateInfo* ci,
                                            const VkAllocationCallbacks* alloc, VkBuffer* buf) {
  Dev* d = dev(device);
  VkResult r = d->CreateBuffer(device, ci, alloc, buf);
  if (r == VK_SUCCESS && d->camOn) {
    std::unique_lock lk(d->camM);
    d->camBufs[*buf] = Dev::CamBuf{ci->size};
  }
  return r;
}
VKAPI_ATTR void VKAPI_CALL DestroyBuffer(VkDevice device, VkBuffer buf, const VkAllocationCallbacks* alloc) {
  Dev* d = dev(device);
  if (buf && d->camOn) {
    std::unique_lock lk(d->camM);
    auto it = d->camBufs.find(buf);
    if (it != d->camBufs.end()) {
      if (it->second.va) {
        auto v = d->camVa.find(it->second.va);
        if (v != d->camVa.end() && v->second == buf) d->camVa.erase(v);
        for (auto& r : d->camDma)  // a stale region must never resolve
          if (r.host && r.va >= it->second.va && r.va < it->second.va + it->second.size) r = Dev::DmaReg{};
      }
      d->camBufs.erase(it);
    }
  }
  d->DestroyBuffer(device, buf, alloc);
}
void camBind(Dev* d, VkBuffer buf, VkDeviceMemory mem, VkDeviceSize off) {
  std::unique_lock lk(d->camM);
  auto it = d->camBufs.find(buf);
  if (it == d->camBufs.end()) return;
  it->second.mem = mem;
  it->second.memOff = off;
}
VKAPI_ATTR VkResult VKAPI_CALL BindBufferMemory(VkDevice device, VkBuffer buf, VkDeviceMemory mem, VkDeviceSize off) {
  Dev* d = dev(device);
  VkResult r = d->BindBufferMemory(device, buf, mem, off);
  if (r == VK_SUCCESS && d->camOn) camBind(d, buf, mem, off);
  return r;
}
VkResult bindBuf2(Dev* d, PFN_vkBindBufferMemory2 fn, VkDevice device, uint32_t n, const VkBindBufferMemoryInfo* bi) {
  VkResult r = fn(device, n, bi);
  if (r == VK_SUCCESS && d->camOn)
    for (uint32_t i = 0; i < n; ++i) camBind(d, bi[i].buffer, bi[i].memory, bi[i].memoryOffset);
  return r;
}
VKAPI_ATTR VkResult VKAPI_CALL BindBufferMemory2(VkDevice device, uint32_t n, const VkBindBufferMemoryInfo* bi) {
  Dev* d = dev(device);
  return bindBuf2(d, d->BindBufferMemory2, device, n, bi);
}
VKAPI_ATTR VkResult VKAPI_CALL BindBufferMemory2KHR(VkDevice device, uint32_t n, const VkBindBufferMemoryInfo* bi) {
  Dev* d = dev(device);
  return bindBuf2(d, d->BindBufferMemory2KHR, device, n, bi);
}
void camMap(Dev* d, VkDeviceMemory mem, VkDeviceSize off, VkDeviceSize size, void* p) {
  std::unique_lock lk(d->camM);
  Dev::CamMem& m = d->camMems[mem];
  m.map = static_cast<uint8_t*>(p);
  m.off = off;
  m.size = size == VK_WHOLE_SIZE ? (VkDeviceSize(1) << 40) : size;
}
void camUnmap(Dev* d, VkDeviceMemory mem) {
  std::unique_lock lk(d->camM);
  if (d->camMems.erase(mem))
    for (auto& r : d->camDma) r = Dev::DmaReg{};  // rare: drop every staging region
}
VKAPI_ATTR VkResult VKAPI_CALL MapMemory(VkDevice device, VkDeviceMemory mem, VkDeviceSize off, VkDeviceSize size,
                                         VkMemoryMapFlags f, void** pp) {
  Dev* d = dev(device);
  VkResult r = d->MapMemory(device, mem, off, size, f, pp);
  if (r == VK_SUCCESS && d->camOn && pp) camMap(d, mem, off, size, *pp);
  return r;
}
VkResult map2(Dev* d, PFN_vkMapMemory2 fn, VkDevice device, const VkMemoryMapInfo* mi, void** pp) {
  VkResult r = fn(device, mi, pp);
  if (r == VK_SUCCESS && d->camOn && pp) camMap(d, mi->memory, mi->offset, mi->size, *pp);
  return r;
}
VKAPI_ATTR VkResult VKAPI_CALL MapMemory2(VkDevice device, const VkMemoryMapInfo* mi, void** pp) {
  Dev* d = dev(device);
  return map2(d, d->MapMemory2, device, mi, pp);
}
VKAPI_ATTR VkResult VKAPI_CALL MapMemory2KHR(VkDevice device, const VkMemoryMapInfo* mi, void** pp) {
  Dev* d = dev(device);
  return map2(d, d->MapMemory2KHR, device, mi, pp);
}
VKAPI_ATTR void VKAPI_CALL UnmapMemory(VkDevice device, VkDeviceMemory mem) {
  Dev* d = dev(device);
  if (d->camOn) camUnmap(d, mem);
  d->UnmapMemory(device, mem);
}
VKAPI_ATTR VkResult VKAPI_CALL UnmapMemory2(VkDevice device, const VkMemoryUnmapInfo* ui) {
  Dev* d = dev(device);
  if (d->camOn && ui) camUnmap(d, ui->memory);
  return d->UnmapMemory2(device, ui);
}
VKAPI_ATTR VkResult VKAPI_CALL UnmapMemory2KHR(VkDevice device, const VkMemoryUnmapInfo* ui) {
  Dev* d = dev(device);
  if (d->camOn && ui) camUnmap(d, ui->memory);
  return d->UnmapMemory2KHR(device, ui);
}
VKAPI_ATTR void VKAPI_CALL FreeMemory(VkDevice device, VkDeviceMemory mem, const VkAllocationCallbacks* alloc) {
  Dev* d = dev(device);
  if (mem && d->camOn) camUnmap(d, mem);
  d->FreeMemory(device, mem, alloc);
}
#define CAM_BDA(name)                                                                                  \
  VKAPI_ATTR VkDeviceAddress VKAPI_CALL name(VkDevice device, const VkBufferDeviceAddressInfo* info) { \
    Dev* d = dev(device);                                                                              \
    const VkDeviceAddress a = d->name(device, info);                                                   \
    if (d->camOn && info) camTrackVa(d, info->buffer, a);                                              \
    return a;                                                                                          \
  }
CAM_BDA(GetBufferDeviceAddress)
CAM_BDA(GetBufferDeviceAddressKHR)
CAM_BDA(GetBufferDeviceAddressEXT)
#undef CAM_BDA
VKAPI_ATTR void VKAPI_CALL CmdCopyBuffer(VkCommandBuffer cb, VkBuffer src, VkBuffer dst, uint32_t n,
                                         const VkBufferCopy* r) {
  Dev* d = dev(cb);
  if (d->camOn && n)
    camCopy(d, src, dst, n, &r->srcOffset, &r->dstOffset, &r->size, uint32_t(sizeof(VkBufferCopy)));
  d->CmdCopyBuffer(cb, src, dst, n, r);
}
void copyBuf2(Dev* d, PFN_vkCmdCopyBuffer2 fn, VkCommandBuffer cb, const VkCopyBufferInfo2* ci) {
  if (d->camOn && ci && ci->regionCount)
    camCopy(d, ci->srcBuffer, ci->dstBuffer, ci->regionCount, &ci->pRegions->srcOffset, &ci->pRegions->dstOffset,
            &ci->pRegions->size, uint32_t(sizeof(VkBufferCopy2)));
  fn(cb, ci);
}
VKAPI_ATTR void VKAPI_CALL CmdCopyBuffer2(VkCommandBuffer cb, const VkCopyBufferInfo2* ci) {
  Dev* d = dev(cb);
  copyBuf2(d, d->CmdCopyBuffer2, cb, ci);
}
VKAPI_ATTR void VKAPI_CALL CmdCopyBuffer2KHR(VkCommandBuffer cb, const VkCopyBufferInfo2* ci) {
  Dev* d = dev(cb);
  copyBuf2(d, d->CmdCopyBuffer2KHR, cb, ci);
}
VKAPI_ATTR void VKAPI_CALL CmdPushConstants(VkCommandBuffer cb, VkPipelineLayout l, VkShaderStageFlags st, uint32_t off,
                                            uint32_t size, const void* data) {
  Dev* d = dev(cb);
  camPush(d, cb, off, size, data);
  d->CmdPushConstants(cb, l, st, off, size, data);
}
VKAPI_ATTR void VKAPI_CALL CmdPushConstants2(VkCommandBuffer cb, const VkPushConstantsInfo* pi) {
  Dev* d = dev(cb);
  if (pi) camPush(d, cb, pi->offset, pi->size, pi->pValues);
  d->CmdPushConstants2(cb, pi);
}
VKAPI_ATTR void VKAPI_CALL CmdPushConstants2KHR(VkCommandBuffer cb, const VkPushConstantsInfo* pi) {
  Dev* d = dev(cb);
  if (pi) camPush(d, cb, pi->offset, pi->size, pi->pValues);
  d->CmdPushConstants2KHR(cb, pi);
}
VKAPI_ATTR void VKAPI_CALL CmdPushDataEXT(VkCommandBuffer cb, const VkPushDataInfoEXT* pi) {
  Dev* d = dev(cb);
  if (pi) camPush(d, cb, pi->offset, uint32_t(pi->data.size), pi->data.address);
  if (d->CmdPushDataEXT) d->CmdPushDataEXT(cb, pi);
}

// engine_jitter: before a draw, make the dynamic viewport the jittered one for 3D draws of the
// main depth pass (depth test on) and the app's own for everything else (HUD, 2D, post passes).
void jitEmit(Dev* d, VkCommandBuffer cb, CbState* s, bool jit) {
  std::array<VkViewport, 4> v = s->vp;
  if (jit)
    for (uint32_t i = 0; i < s->vpN; ++i) {
      v[i].x += s->jit[0];
      v[i].y += s->jit[1];
    }
  if (s->vpKind == 1 && d->CmdSetViewport) d->CmdSetViewport(cb, 0, s->vpN, v.data());
  else if (s->vpKind == 2 && d->CmdSetViewportWithCount) d->CmdSetViewportWithCount(cb, s->vpN, v.data());
  else if (s->vpKind == 3 && d->CmdSetViewportWithCountEXT) d->CmdSetViewportWithCountEXT(cb, s->vpN, v.data());
  s->vpJit = jit;
}

inline void jitDraw(Dev* d, VkCommandBuffer cb, CbState* s) {
  bool want = false;
  if (s->inPass && s->vpKind && s->vpN && d->jitActive.load(std::memory_order_relaxed)) {
    const VkImage main = d->mainDepth.load(std::memory_order_relaxed);
    if (main && s->cur.depth == main) {
      d->jitEligibleN.fetch_add(1, std::memory_order_relaxed);
      if (s->depthTest < 0) d->jitNoDepthStateN.fetch_add(1, std::memory_order_relaxed);
      want = s->depthTest == 1;
    }
  }
  if (want && !s->jitUsed) {
    jitterOffset(d->jitPhase.load(std::memory_order_relaxed), d->jitPhasesNow.load(std::memory_order_relaxed), s->jit);
    s->jitUsed = true;
    std::lock_guard lk(d->chosenMtx);
    d->jitLast[0] = s->jit[0];
    d->jitLast[1] = s->jit[1];
    d->jitLastOk = true;
  }
  if (want) d->jitDrawsN.fetch_add(1, std::memory_order_relaxed);
  if (want != s->vpJit) jitEmit(d, cb, s, want);
}

VKAPI_ATTR void VKAPI_CALL CmdSetViewport(VkCommandBuffer cb, uint32_t first, uint32_t n, const VkViewport* v) {
  Dev* d = dev(cb);
  if (CbState* s = cbState(d, cb); s && v) {
    if (first + n <= s->vp.size()) {
      std::copy(v, v + n, s->vp.begin() + first);
      s->vpN = std::max(s->vpN, first + n);
      s->vpKind = 1;
    } else {
      s->vpKind = 0;  // more viewports than we shadow: never touch them
    }
    s->vpJit = false;
  }
  d->CmdSetViewport(cb, first, n, v);
}
void jitViewportCount(Dev* d, VkCommandBuffer cb, uint32_t n, const VkViewport* v, uint8_t kind) {
  if (CbState* s = cbState(d, cb); s && v) {
    if (n && n <= s->vp.size()) {
      std::copy(v, v + n, s->vp.begin());
      s->vpN = n;
      s->vpKind = kind;
    } else {
      s->vpKind = 0;
    }
    s->vpJit = false;
  }
}
VKAPI_ATTR void VKAPI_CALL CmdSetViewportWithCount(VkCommandBuffer cb, uint32_t n, const VkViewport* v) {
  Dev* d = dev(cb);
  jitViewportCount(d, cb, n, v, 2);
  d->CmdSetViewportWithCount(cb, n, v);
}
VKAPI_ATTR void VKAPI_CALL CmdSetViewportWithCountEXT(VkCommandBuffer cb, uint32_t n, const VkViewport* v) {
  Dev* d = dev(cb);
  jitViewportCount(d, cb, n, v, 3);
  d->CmdSetViewportWithCountEXT(cb, n, v);
}
VKAPI_ATTR void VKAPI_CALL CmdSetDepthTestEnable(VkCommandBuffer cb, VkBool32 on) {
  Dev* d = dev(cb);
  if (CbState* s = cbState(d, cb)) s->depthTest = on ? 1 : 0;
  d->CmdSetDepthTestEnable(cb, on);
}
VKAPI_ATTR void VKAPI_CALL CmdSetDepthCompareOp(VkCommandBuffer cb, VkCompareOp op) {
  Dev* d = dev(cb);
  if (CbState* s = cbState(d, cb)) s->dynCmp = int8_t(op);
  d->CmdSetDepthCompareOp(cb, op);
}
VKAPI_ATTR void VKAPI_CALL CmdSetDepthCompareOpEXT(VkCommandBuffer cb, VkCompareOp op) {
  Dev* d = dev(cb);
  if (CbState* s = cbState(d, cb)) s->dynCmp = int8_t(op);
  d->CmdSetDepthCompareOpEXT(cb, op);
}
VKAPI_ATTR void VKAPI_CALL CmdSetDepthTestEnableEXT(VkCommandBuffer cb, VkBool32 on) {
  Dev* d = dev(cb);
  if (CbState* s = cbState(d, cb)) s->depthTest = on ? 1 : 0;
  d->CmdSetDepthTestEnableEXT(cb, on);
}

// ---------------------------------------------------------------- pre-UI grab (recording threads)

// Static depth test of a pipeline (1/0, -1 dynamic, -2 unknown); libraries under pipeM (shared).
int8_t pipeStaticDepth(Dev* d, const VkGraphicsPipelineCreateInfo& ci) {
  if (ci.pDynamicState)
    for (uint32_t i = 0; i < ci.pDynamicState->dynamicStateCount; ++i)
      if (ci.pDynamicState->pDynamicStates[i] == VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE) return -1;
  if (ci.pDepthStencilState) return ci.pDepthStencilState->depthTestEnable ? 1 : 0;
  for (auto* n = static_cast<const VkBaseInStructure*>(ci.pNext); n; n = n->pNext)
    if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR) {
      auto* l = reinterpret_cast<const VkPipelineLibraryCreateInfoKHR*>(n);
      for (uint32_t i = 0; i < l->libraryCount; ++i) {
        auto it = d->pipes.find(l->pLibraries[i]);
        if (it != d->pipes.end() && it->second.depth != -2) return it->second.depth;
      }
    }
  return -2;
}

// ---- engine profile: shader modules (recognition, dumps, replacement) ----

// Analyse one SPIR-V module: roles under the active engine, fingerprint vote, dump.
Dev::ModInfo shaderSeen(Dev* d, const uint32_t* code, size_t bytes, eng::SpvInfo* keep = nullptr) {
  Dev::ModInfo mi;
  eng::SpvInfo si = eng::analyseSpirv(code, bytes / 4);
  if (!si.valid) return mi;
  mi.hash = si.hash;
  mi.stages = si.stages;
  std::string why;
  mi.role = eng::matchRoles(d->rules, d->engine, si, &why);
  bool fp = false;
  if (d->engine == eng::Engine::Unknown)
    for (const eng::ShaderRule& r : d->rules)
      if (r.fingerprint && r.engine != eng::Engine::Unknown && eng::ruleMatches(r, r.engine, si)) {
        std::unique_lock lk(d->pipeM);
        d->fpVote.add(r.engine, si.hash);
        fp = true;
      }
  if (fp) {
    eng::Engine w;
    {
      std::shared_lock lk(d->pipeM);
      w = d->fpVote.winner();
    }
    if (w != eng::Engine::Unknown && d->engine == eng::Engine::Unknown) {
      d->engine = w;  // benign race: only ever set once from Unknown, read relaxed by recorders
      d->uiRule = std::any_of(d->rules.begin(), d->rules.end(), [&](const eng::ShaderRule& r) {
        return eng::has(r.role, eng::Role::UiStart) && (r.engine == w || r.engine == eng::Engine::Unknown);
      });
      refrakt::log(Level::Info, "engine profile: %s (shader fingerprints); shaders created earlier keep no role",
                   eng::engineName(w));
    }
  }
  if (mi.role != eng::Role::None) {
    d->roleModsN.fetch_add(1, std::memory_order_relaxed);
    if (d->debug)
      refrakt::log(Level::Info, "engine profile: shader %016llx (%u words, %u tex reads) = %s (rule %s)",
                   (unsigned long long)si.hash, si.words, si.texReads, eng::roleNames(mi.role).c_str(), why.c_str());
  }
  if (!d->shaderDump.empty()) {
    char path[512];
    std::snprintf(path, sizeof path, "%s/%016llx.spv", d->shaderDump.c_str(), (unsigned long long)si.hash);
    struct stat st{};
    if (stat(path, &st) != 0)
      if (FILE* f = std::fopen(path, "wb")) {
        std::fwrite(code, 1, bytes, f);
        std::fclose(f);
        std::snprintf(path, sizeof path, "%s/modules.tsv", d->shaderDump.c_str());
        if (FILE* t = std::fopen(path, "a")) {
          std::fprintf(t, "%016llx\t%x\t%u\t%u\t%zu\t%s\t%s\n", (unsigned long long)si.hash, si.stages, si.words,
                       si.texReads, si.fconsts.size(), eng::roleNames(mi.role).c_str(),
                       si.entries.empty() ? "" : si.entries[0].c_str());
          std::fclose(t);
        }
      }
  }
  if (keep) *keep = std::move(si);
  return mi;
}

// REFRAKT_SHADER_REPLACE=dir: dir/<hash>.spv replaces the module with that hash when it has
// the same stages and entry points. Returns the words to use (empty: keep the original).
std::vector<uint32_t> shaderReplacement(Dev* d, const eng::SpvInfo& si) {
  if (d->shaderReplace.empty() || !si.valid) return {};
  char path[512];
  std::snprintf(path, sizeof path, "%s/%016llx.spv", d->shaderReplace.c_str(), (unsigned long long)si.hash);
  FILE* f = std::fopen(path, "rb");
  if (!f) return {};
  std::vector<uint32_t> w;
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (n > 0 && n < (64 << 20) && n % 4 == 0) {
    w.resize(size_t(n) / 4);
    if (std::fread(w.data(), 1, size_t(n), f) != size_t(n)) w.clear();
  }
  std::fclose(f);
  const std::string why = eng::replacementProblem(si, w.data(), w.size() * 4);
  if (!why.empty()) {
    refrakt::log(Level::Warn, "shader replace: %s ignored (%s); the game's shader is used", path, why.c_str());
    return {};
  }
  return w;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* ci,
                                                  const VkAllocationCallbacks* alloc, VkShaderModule* out) {
  Dev* d = dev(device);
  eng::SpvInfo si;
  const Dev::ModInfo mi = shaderSeen(d, ci->pCode, ci->codeSize, d->shaderReplace.empty() ? nullptr : &si);
  VkResult r = VK_ERROR_UNKNOWN;
  bool replaced = false;
  if (const std::vector<uint32_t> w = shaderReplacement(d, si); !w.empty()) {
    VkShaderModuleCreateInfo m = *ci;
    m.pCode = w.data();
    m.codeSize = w.size() * 4;
    r = d->CreateShaderModule(device, &m, alloc, out);
    replaced = r == VK_SUCCESS;
    if (replaced) {
      d->replacedN.fetch_add(1, std::memory_order_relaxed);
      refrakt::log(Level::Info, "shader replace: %016llx replaced", (unsigned long long)mi.hash);
    } else {
      refrakt::log(Level::Warn, "shader replace: %016llx failed to create (%d); the game's shader is used",
                   (unsigned long long)mi.hash, int(r));
    }
  }
  if (!replaced) r = d->CreateShaderModule(device, ci, alloc, out);  // fail-open
  if (r == VK_SUCCESS && out && *out && mi.hash) {
    std::unique_lock lk(d->pipeM);
    d->modules[*out] = mi;
  }
  return r;
}
VKAPI_ATTR void VKAPI_CALL DestroyShaderModule(VkDevice device, VkShaderModule m, const VkAllocationCallbacks* alloc) {
  Dev* d = dev(device);
  if (m) {
    std::unique_lock lk(d->pipeM);
    d->modules.erase(m);
  }
  d->DestroyShaderModule(device, m, alloc);
}

// Static depth compare op (-1 dynamic, -2 unknown).
int8_t pipeStaticCmp(const VkGraphicsPipelineCreateInfo& ci) {
  if (ci.pDynamicState)
    for (uint32_t i = 0; i < ci.pDynamicState->dynamicStateCount; ++i)
      if (ci.pDynamicState->pDynamicStates[i] == VK_DYNAMIC_STATE_DEPTH_COMPARE_OP) return -1;
  return ci.pDepthStencilState ? int8_t(ci.pDepthStencilState->depthCompareOp) : int8_t(-2);
}

// Roles and shader hashes of a pipeline from its stages (modules, inline SPIR-V) and libraries.
Dev::PipeInfo pipeInfoOf(Dev* d, const VkGraphicsPipelineCreateInfo& ci) {
  Dev::PipeInfo pi;
  pi.cmp = pipeStaticCmp(ci);
  auto addStage = [&](uint32_t stage, const Dev::ModInfo& m) {
    pi.role = pi.role | m.role;
    if (stage & VK_SHADER_STAGE_VERTEX_BIT) pi.vs = m.hash;
    if (stage & VK_SHADER_STAGE_FRAGMENT_BIT) pi.fs = m.hash;
  };
  for (uint32_t i = 0; ci.pStages && i < ci.stageCount; ++i) {
    const VkPipelineShaderStageCreateInfo& st = ci.pStages[i];
    if (st.module) {
      std::shared_lock lk(d->pipeM);
      auto it = d->modules.find(st.module);
      if (it != d->modules.end()) addStage(st.stage, it->second);
      continue;
    }
    for (auto* n = static_cast<const VkBaseInStructure*>(st.pNext); n; n = n->pNext)
      if (n->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {  // maintenance5 / GPL inline module
        auto* m = reinterpret_cast<const VkShaderModuleCreateInfo*>(n);
        addStage(st.stage, shaderSeen(d, m->pCode, m->codeSize));
      }
  }
  pi.depth = -2;
  {
    std::shared_lock lk(d->pipeM);
    pi.depth = pipeStaticDepth(d, ci);
    for (auto* n = static_cast<const VkBaseInStructure*>(ci.pNext); n; n = n->pNext)
      if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR) {
        auto* l = reinterpret_cast<const VkPipelineLibraryCreateInfoKHR*>(n);
        for (uint32_t i = 0; i < l->libraryCount; ++i) {
          auto it = d->pipes.find(l->pLibraries[i]);
          if (it == d->pipes.end()) continue;
          pi.role = pi.role | it->second.role;
          if (pi.cmp == -2) pi.cmp = it->second.cmp;
          if (it->second.vs) pi.vs = it->second.vs;
          if (it->second.fs) pi.fs = it->second.fs;
        }
      }
  }
  return pi;
}

// Inline SPIR-V (pNext VkShaderModuleCreateInfo) with a replacement file: a patched copy of
// the create infos. Returns false when nothing is replaced.
bool inlineReplace(Dev* d, uint32_t n, const VkGraphicsPipelineCreateInfo* ci,
                   std::vector<VkGraphicsPipelineCreateInfo>& cis, std::vector<VkPipelineShaderStageCreateInfo>& stages,
                   std::vector<VkShaderModuleCreateInfo>& mods, std::vector<std::vector<uint32_t>>& code) {
  if (d->shaderReplace.empty()) return false;
  size_t total = 0;
  for (uint32_t i = 0; i < n; ++i) total += ci[i].stageCount;
  stages.clear();
  stages.reserve(total);
  mods.clear();
  mods.reserve(total);
  code.clear();
  code.reserve(total);
  cis.assign(ci, ci + n);
  bool any = false;
  for (uint32_t i = 0; i < n; ++i) {
    const size_t base = stages.size();
    for (uint32_t k = 0; k < ci[i].stageCount; ++k) {
      VkPipelineShaderStageCreateInfo st = ci[i].pStages[k];
      if (!st.module && st.pNext) {
        auto* m = static_cast<const VkBaseInStructure*>(st.pNext);
        if (m->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {  // only a first-in-chain module is patched
          auto* mc = reinterpret_cast<const VkShaderModuleCreateInfo*>(m);
          const eng::SpvInfo si = eng::analyseSpirv(mc->pCode, mc->codeSize / 4);
          std::vector<uint32_t> w = shaderReplacement(d, si);
          if (!w.empty()) {
            code.push_back(std::move(w));
            VkShaderModuleCreateInfo nm = *mc;
            nm.pCode = code.back().data();
            nm.codeSize = code.back().size() * 4;
            mods.push_back(nm);
            st.pNext = &mods.back();
            any = true;
          }
        }
      }
      stages.push_back(st);
    }
    cis[i].pStages = stages.data() + base;
  }
  return any;
}

VKAPI_ATTR VkResult VKAPI_CALL CreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t n,
                                                       const VkGraphicsPipelineCreateInfo* ci,
                                                       const VkAllocationCallbacks* alloc, VkPipeline* out) {
  Dev* d = dev(device);
  VkResult r = VK_ERROR_UNKNOWN;
  bool done = false;
  {
    thread_local std::vector<VkGraphicsPipelineCreateInfo> cis;
    thread_local std::vector<VkPipelineShaderStageCreateInfo> stages;
    thread_local std::vector<VkShaderModuleCreateInfo> mods;
    thread_local std::vector<std::vector<uint32_t>> code;
    if (inlineReplace(d, n, ci, cis, stages, mods, code)) {
      r = d->CreateGraphicsPipelines(device, cache, n, cis.data(), alloc, out);
      done = r >= 0;
      if (done) d->replacedN.fetch_add(1, std::memory_order_relaxed);
      else
        refrakt::log(Level::Warn, "shader replace: pipeline with replaced inline SPIR-V failed (%d); game's shaders used",
                     int(r));
    }
  }
  if (!done) r = d->CreateGraphicsPipelines(device, cache, n, ci, alloc, out);  // fail-open
  if (r >= 0 && out) {
    thread_local std::vector<Dev::PipeInfo> v;
    v.resize(n);
    for (uint32_t i = 0; i < n; ++i) v[i] = out[i] ? pipeInfoOf(d, ci[i]) : Dev::PipeInfo{};
    std::unique_lock lk(d->pipeM);
    for (uint32_t i = 0; i < n; ++i)
      if (out[i]) d->pipes[out[i]] = v[i];
  }
  return r;
}
// Compute pipelines: the compute shader's hash and roles (engines that tonemap / composite in
// compute, REDengine; trace lines for dispatches). Replacement is not applied to compute.
VKAPI_ATTR VkResult VKAPI_CALL CreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t n,
                                                      const VkComputePipelineCreateInfo* ci,
                                                      const VkAllocationCallbacks* alloc, VkPipeline* out) {
  Dev* d = dev(device);
  const VkResult r = d->CreateComputePipelines(device, cache, n, ci, alloc, out);
  if (r >= 0 && out) {
    thread_local std::vector<Dev::PipeInfo> v;
    v.assign(n, Dev::PipeInfo{});
    for (uint32_t i = 0; i < n; ++i) {
      if (!out[i]) continue;
      const VkPipelineShaderStageCreateInfo& st = ci[i].stage;
      Dev::ModInfo m;
      if (st.module) {
        std::shared_lock lk(d->pipeM);
        if (auto it = d->modules.find(st.module); it != d->modules.end()) m = it->second;
      } else {
        for (auto* x = static_cast<const VkBaseInStructure*>(st.pNext); x; x = x->pNext)
          if (x->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
            auto* mc = reinterpret_cast<const VkShaderModuleCreateInfo*>(x);
            m = shaderSeen(d, mc->pCode, mc->codeSize);
          }
      }
      v[i].role = m.role;
      v[i].cs = m.hash;
    }
    std::unique_lock lk(d->pipeM);
    for (uint32_t i = 0; i < n; ++i)
      if (out[i]) d->pipes[out[i]] = v[i];
  }
  return r;
}

VKAPI_ATTR void VKAPI_CALL DestroyPipeline(VkDevice device, VkPipeline p, const VkAllocationCallbacks* alloc) {
  Dev* d = dev(device);
  if (p) {
    std::unique_lock lk(d->pipeM);
    d->pipes.erase(p);
  }
  d->DestroyPipeline(device, p, alloc);
}
VKAPI_ATTR void VKAPI_CALL CmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p) {
  Dev* d = dev(cb);
  if (bp == VK_PIPELINE_BIND_POINT_COMPUTE)
    if (CbState* s = cbState(d, cb)) {
      std::shared_lock lk(d->pipeM);
      auto it = d->pipes.find(p);
      s->cpipeRole = it == d->pipes.end() ? eng::Role::None : it->second.role;
      s->pipeCs = it == d->pipes.end() ? 0 : it->second.cs;
    }
  if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS)
    if (CbState* s = cbState(d, cb)) {
      std::shared_lock lk(d->pipeM);
      auto it = d->pipes.find(p);
      if (it == d->pipes.end()) {
        s->pipeDepth = -2;
        s->pipeCmp = -2;
        s->pipeRole = eng::Role::None;
        s->pipeVs = s->pipeFs = 0;
      } else {
        s->pipeDepth = it->second.depth;
        s->pipeCmp = it->second.cmp;
        s->pipeRole = it->second.role;
        s->pipeVs = it->second.vs;
        s->pipeFs = it->second.fs;
      }
    }
  d->CmdBindPipeline(cb, bp, p);
}

// End the open dynamic rendering pass, copy its candidate colour attachment into
// our snapshot target, restart the pass (everything LOADed) so the app's draw goes on.
void preSnapshot(Dev* d, VkCommandBuffer cb, CbState* s, int k) {
  if (!s->preSplit) {
    d->preNoSplitN.fetch_add(1, std::memory_order_relaxed);
    static std::atomic<bool> logged{false};
    if (d->debug && !logged.exchange(true))
      refrakt::log(Level::Info, "pre-UI: boundary draw in a pass we cannot split (%s)",
                   s->preDyn ? "dynamic rendering" : "render pass object");
    return;
  }
  VkImage tgt = VK_NULL_HANDLE;
  VkExtent2D ext{};
  int slot = 0;
  {
    std::lock_guard lk(d->preM);
    slot = int(d->preSlotRec.load(std::memory_order_relaxed) % kPreRing);
    tgt = d->preTargets[slot];
    ext = d->preExt;
    if (!tgt) return;  // preCol already matched the targets at pass begin (preMatchesLocked)
  }
  const auto& v = d->vk();
  (s->preKhr ? d->CmdEndRenderingKHR : d->CmdEndRendering)(cb);
  const VkImageLayout from = s->preColLayout;
  VkImageMemoryBarrier b[2]{};
  b[0] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  b[0].oldLayout = from;
  b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  b[0].srcQueueFamilyIndex = b[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b[0].image = s->preCol;
  b[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  b[1] = b[0];
  b[1].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;  // our last read (present side)
  b[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;  // fully overwritten
  b[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b[1].image = tgt;
  // depth/stencil written by the first half are read by the second (next rendering instance)
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                     VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  const VkPipelineStageFlags att = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                   VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  v.CmdPipelineBarrier(cb, att | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, att | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb,
                       0, nullptr, 2, b);
  VkFormat srcFmt = VK_FORMAT_UNDEFINED;
  {
    std::shared_lock lk(d->m);
    if (auto it = d->preImages.find(s->preCol); it != d->preImages.end()) srcFmt = it->second.format;
  }
  if (preUiNeedsBlit(srcFmt, d->preFmt)) {  // 10-bit backbuffer -> 8-bit snapshot (same size: no filtering)
    VkImageBlit bl{};
    bl.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bl.dstSubresource = bl.srcSubresource;
    bl.srcOffsets[1] = {int32_t(ext.width), int32_t(ext.height), 1};
    bl.dstOffsets[1] = bl.srcOffsets[1];
    v.CmdBlitImage(cb, s->preCol, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tgt, VK_IMAGE_LAYOUT_GENERAL, 1, &bl,
                   VK_FILTER_NEAREST);
  } else {
    VkImageCopy r{};
    r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.dstSubresource = r.srcSubresource;
    r.extent = {ext.width, ext.height, 1};
    v.CmdCopyImage(cb, s->preCol, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tgt, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
  }
  b[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  b[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  b[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  b[0].newLayout = from;
  b[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  b[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  b[1].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
  b[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
  v.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                       nullptr, 2, b);
  VkRenderingInfo ri = s->preRi;
  ri.pNext = nullptr;
  thread_local std::vector<VkRenderingAttachmentInfo> cols;
  cols = s->preCols;
  for (auto& a : cols) a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
  VkRenderingAttachmentInfo da = s->preDepth, sa = s->preStencil;
  da.loadOp = sa.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
  ri.pColorAttachments = cols.data();
  ri.pDepthAttachment = s->preHasD ? &da : nullptr;
  ri.pStencilAttachment = s->preHasS ? (s->preRi.pStencilAttachment == s->preRi.pDepthAttachment ? &da : &sa) : nullptr;
  (s->preKhr ? d->CmdBeginRenderingKHR : d->CmdBeginRendering)(cb, &ri);
  s->preSnapSlot = slot;
  s->preSnapK = k;
  d->preSplitsN.fetch_add(1, std::memory_order_relaxed);
}

void traceDraw(Dev* d, VkCommandBuffer cb, CbState* s, PreDraw c, int dt, uint32_t n, int bnd) {
  ImgInfo ci{};
  {
    std::shared_lock lk(d->m);
    if (auto it = d->trImages.find(s->trCol); it != d->trImages.end()) ci = it->second;
  }
  const VkImage ui = d->preUiImg.load(std::memory_order_relaxed);
  const char* cls = c == PreDraw::Scene ? "scene" : c == PreDraw::Candidate ? "cand" : "other";
  VkRect2D vr = s->vpN ? viewportRect(s->vp[0]) : VkRect2D{};
  traceLine(d,
            "D cb=%p col=%p %ux%u f%d%s depth=%p%s dt=%d cmp=%d cls=%s bnd=%d j=%u posts=%u n=%u vp=%dx%d+%d+%d vs=%016llx "
            "fs=%016llx role=%s\n",
            (void*)cb, (void*)s->trCol, ci.extent.width, ci.extent.height, int(ci.format),
            s->trCol && s->trCol == ui ? "(ui)" : "", (void*)s->cur.depth,
            s->cur.depth && s->cur.depth == d->mainDepth.load(std::memory_order_relaxed) ? "(main)" : "", dt,
            s->pipeCmp >= 0 ? s->pipeCmp : s->dynCmp, cls, bnd,
            s->bnd.j, s->bnd.posts, n, int(vr.extent.width), int(vr.extent.height), vr.offset.x, vr.offset.y,
            (unsigned long long)s->pipeVs, (unsigned long long)s->pipeFs, eng::roleNames(s->pipeRole).c_str());
}

// The boundary state of this cb belongs to the current frame (a new frame started after this cb began:
// present blit / present): continue that frame's state.
inline void preSync(Dev* d, CbState* s) {
  if (const uint64_t fe = d->frameEpoch.load(std::memory_order_relaxed); s->bndEpoch != fe) {
    // a new frame started after this cb began (present blit / present): continue that frame's state
    s->bndEpoch = fe;
    if (d->bndSerial.load(std::memory_order_relaxed) == fe) {
      s->bnd = eng::BoundaryState::unpack(d->bndCarry.load(std::memory_order_relaxed));
      s->preSceneCol = d->sceneColCarry.load(std::memory_order_relaxed);
    } else {
      s->bnd = {};
      s->preSceneCol = VK_NULL_HANDLE;
    }
  }
}

inline void preDraw(Dev* d, VkCommandBuffer cb, CbState* s, uint32_t n) {
  preSync(d, s);
  const VkImage main = d->mainDepth.load(std::memory_order_relaxed);
  const int dt = effDepthTest(s);
  PreDraw c = classifyPreDraw(s->inPass, main && s->cur.depth == main, dt, s->preHasDepth, s->preCol != nullptr);
  // once the post composite finished the scene, depth-tested draws are UI (Source's VGUI clears depth
  // and draws the crosshair / HUD with LEQUAL) and must not re-arm the search
  if (c == PreDraw::Scene && s->bnd.sceneEnded() && s->preCol) c = PreDraw::Candidate;
  const bool tr = d->traceOn.load(std::memory_order_relaxed);
  if (eng::has(s->pipeRole, eng::Role::UiStart)) d->uiDrawsN.fetch_add(1, std::memory_order_relaxed);
  auto carry = [&] {
    d->bndCarry.store(s->bnd.pack(), std::memory_order_relaxed);
    d->sceneColCarry.store(s->preSceneCol, std::memory_order_relaxed);
    d->bndSerial.store(s->bndEpoch, std::memory_order_relaxed);
  };
  if (c == PreDraw::Scene) {
    s->bnd.scene();
    s->preSceneCol = s->preCol;
    s->preAfter.clear();
    carry();
    if (tr) traceDraw(d, cb, s, c, dt, n, -1);
    return;
  }
  if (c != PreDraw::Candidate || !s->bnd.armed) {
    if (s->bnd.armed && !s->bnd.small && s->inPass && d->postAfterSmall) {  // bloom / blur work after the scene
      eng::noteTarget(s->bnd, s->cur.area.extent.width, s->cur.area.extent.height, d->preExt.width, d->preExt.height);
      if (s->bnd.small) carry();
    }
    if (tr) traceDraw(d, cb, s, c, dt, n, -1);
    return;
  }
  {
    auto it = std::find_if(s->preAfter.begin(), s->preAfter.end(), [&](auto& e) { return e.first == s->preCol; });
    if (it == s->preAfter.end()) s->preAfter.push_back({s->preCol, 1});
    else ++it->second;
  }
  // The UI goes on top of the image that gets the most draws after the scene (Source: the
  // backbuffer, which also receives the bloom/tonemap composite of the scene RT; DXVK's
  // present blit into the swapchain image is a single draw). Until that is known: the
  // scene's own target. When the scene target is snapshot-compatible, only draws into it
  // count (Source: bloom / FullFrameFB copies in other full-size targets are not boundaries).
  const VkImage ui = d->preUiImg.load(std::memory_order_relaxed);
  if ((ui ? s->preCol != ui : (s->preSceneCol && s->preCol != s->preSceneCol)) ||
      (s->preSceneCol && s->preCol != s->preSceneCol)) {
    if (tr) traceDraw(d, cb, s, c, dt, n, -1);
    return;
  }
  // Engine profile: a recognised post composite (ScenePost) re-arms the search, so boundary k
  // counts from the end of the post pass; with a UiStart rule only the UI shader starts it.
  const bool wasPost = s->bnd.posts;
  const int j = eng::boundaryIndex(s->bnd, s->pipeRole, d->uiRule, d->postAfterSmall);
  if (s->bnd.posts != wasPost) d->postDrawsN.fetch_add(1, std::memory_order_relaxed);
  carry();
  if (tr) traceDraw(d, cb, s, c, dt, n, j);
  const int k = d->preK.load(std::memory_order_relaxed);
  if (j < 0 || k < 0) return;
  if (j == k && !s->bnd.snapped) {
    preSnapshot(d, cb, s, k);
    s->bnd.snapped = s->preSnapSlot >= 0;
    carry();
  }
}

inline void countDraw(Dev* d, VkCommandBuffer cb, uint32_t n) {
  if (CbState* s = cbState(d, cb)) {
    if (s->inPass) {
      s->cur.draws += n;
      if (s->vpKind && s->vpN) {
        s->cur.view.add(viewportRect(s->vp[0]), n);
        (s->vp[0].height < 0 ? s->cur.vpNeg : s->cur.vpPos) += n;
      }
    } else {
      s->loose += n;
    }
    camDraw(d, s);
    if (d->jitOn) jitDraw(d, cb, s);
    if (d->preOn) preDraw(d, cb, s, n);
  }
}

// Compute dispatches: trace lines, and a compute pass with the ScenePost role (an engine that
// tonemaps / composites the scene in compute) re-arms the boundary search like a post draw.
inline void dispatchSeen(Dev* d, VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
  CbState* s = cbState(d, cb);
  if (!s) return;
  if (d->traceOn.load(std::memory_order_relaxed))
    traceLine(d, "C cb=%p cs=%016llx g=%ux%ux%u role=%s\n", (void*)cb, (unsigned long long)s->pipeCs, x, y, z,
              eng::roleNames(s->cpipeRole).c_str());
  if (!eng::has(s->cpipeRole, eng::Role::ScenePost)) return;
  preSync(d, s);
  s->bnd.post();
  d->postDrawsN.fetch_add(1, std::memory_order_relaxed);
  d->bndCarry.store(s->bnd.pack(), std::memory_order_relaxed);
  d->sceneColCarry.store(s->preSceneCol, std::memory_order_relaxed);
  d->bndSerial.store(s->bndEpoch, std::memory_order_relaxed);
}
VKAPI_ATTR void VKAPI_CALL CmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
  Dev* d = dev(cb);
  dispatchSeen(d, cb, x, y, z);
  d->CmdDispatch(cb, x, y, z);
}
VKAPI_ATTR void VKAPI_CALL CmdDispatchBase(VkCommandBuffer cb, uint32_t bx, uint32_t by, uint32_t bz, uint32_t x,
                                           uint32_t y, uint32_t z) {
  Dev* d = dev(cb);
  dispatchSeen(d, cb, x, y, z);
  d->CmdDispatchBase(cb, bx, by, bz, x, y, z);
}
VKAPI_ATTR void VKAPI_CALL CmdDispatchIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o) {
  Dev* d = dev(cb);
  dispatchSeen(d, cb, 0, 0, 0);
  d->CmdDispatchIndirect(cb, b, o);
}

#define DRAW_HOOK(name, count, params, args) \
  VKAPI_ATTR void VKAPI_CALL name params {   \
    Dev* d = dev(cb);                        \
    countDraw(d, cb, count);                 \
    d->name args;                            \
  }
DRAW_HOOK(CmdDraw, 1u, (VkCommandBuffer cb, uint32_t a, uint32_t b, uint32_t c, uint32_t e), (cb, a, b, c, e))
DRAW_HOOK(CmdDrawIndexed, 1u, (VkCommandBuffer cb, uint32_t a, uint32_t b, uint32_t c, int32_t e, uint32_t f),
          (cb, a, b, c, e, f))
DRAW_HOOK(CmdDrawIndirect, n ? n : 1u, (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s),
          (cb, b, o, n, s))
DRAW_HOOK(CmdDrawIndexedIndirect, n ? n : 1u,
          (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s), (cb, b, o, n, s))
DRAW_HOOK(CmdDrawIndirectCount, n ? n : 1u,
          (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t n, uint32_t s),
          (cb, b, o, c, co, n, s))
DRAW_HOOK(CmdDrawIndirectCountKHR, n ? n : 1u,
          (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t n, uint32_t s),
          (cb, b, o, c, co, n, s))
DRAW_HOOK(CmdDrawIndexedIndirectCount, n ? n : 1u,
          (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t n, uint32_t s),
          (cb, b, o, c, co, n, s))
DRAW_HOOK(CmdDrawIndexedIndirectCountKHR, n ? n : 1u,
          (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t n, uint32_t s),
          (cb, b, o, c, co, n, s))
DRAW_HOOK(CmdDrawMeshTasksEXT, 1u, (VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z), (cb, x, y, z))
DRAW_HOOK(CmdDrawMeshTasksIndirectEXT, n ? n : 1u,
          (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s), (cb, b, o, n, s))
DRAW_HOOK(CmdDrawMeshTasksIndirectCountEXT, n ? n : 1u,
          (VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t n, uint32_t s),
          (cb, b, o, c, co, n, s))
// VK_EXT_multi_draw (Zink's glMultiDraw* / most GL draws on NVIDIA) and transform feedback
// draws (Zink's glDrawTransformFeedback)
DRAW_HOOK(CmdDrawMultiEXT, n ? n : 1u,
          (VkCommandBuffer cb, uint32_t n, const VkMultiDrawInfoEXT* i, uint32_t ic, uint32_t fi, uint32_t s),
          (cb, n, i, ic, fi, s))
DRAW_HOOK(CmdDrawMultiIndexedEXT, n ? n : 1u,
          (VkCommandBuffer cb, uint32_t n, const VkMultiDrawIndexedInfoEXT* i, uint32_t ic, uint32_t fi, uint32_t s,
           const int32_t* vo),
          (cb, n, i, ic, fi, s, vo))
DRAW_HOOK(CmdDrawIndirectByteCountEXT, 1u,
          (VkCommandBuffer cb, uint32_t ic, uint32_t fi, VkBuffer b, VkDeviceSize o, uint32_t co, uint32_t vs),
          (cb, ic, fi, b, o, co, vs))
#undef DRAW_HOOK

VKAPI_ATTR void VKAPI_CALL CmdExecuteCommands(VkCommandBuffer cb, uint32_t n, const VkCommandBuffer* secs) {
  Dev* d = dev(cb);
  if (CbState* s = cbState(d, cb)) {
    for (uint32_t i = 0; i < n; ++i) {
      CbState* t = cbState(d, secs[i]);
      if (!t) continue;
      uint32_t draws = t->loose;
      if (s->inPass) {
        for (const PassRec& p : t->passes) draws += p.draws;
        s->cur.draws += draws;
      } else {
        s->passes.insert(s->passes.end(), t->passes.begin(), t->passes.end());
        s->loose += draws;
      }
      s->copies += t->copies;
      t->copies = 0;
      for (const CbMv& m : t->mv) cbMv(s, m.img).use.add(m.use);
      t->mv.clear();
      for (auto& [img, k] : t->colCopies) {
        bool found = false;
        for (auto& [i2, k2] : s->colCopies)
          if (i2 == img) k2 += k, found = true;
        if (!found) s->colCopies.push_back({img, k});
      }
      t->colCopies.clear();
    }
    // cbState() of the secondaries replaced the per-thread cache entry; the next
    // cbState(cb) call re-looks it up.
  }
  d->CmdExecuteCommands(cb, n, secs);
}

void submitted(Dev* d, uint32_t n, const VkCommandBuffer* cbs) {
  thread_local std::vector<PassRec> passes;
  thread_local std::vector<CbMv> mvs;
  thread_local std::vector<std::pair<VkImage, uint32_t>> colCopies;
  passes.clear();
  mvs.clear();
  colCopies.clear();
  uint64_t copies = 0;
  const bool col = d->colOn.load(std::memory_order_relaxed);
  std::array<float, 16> cam{};
  int camState = -1;  // -1 no copy, 0 copy without camera, 1 camera
  int jitState = -1;
  float jit[2] = {0, 0};
  if (d->traceOn.load(std::memory_order_relaxed))
    for (uint32_t i = 0; i < n; ++i) traceLine(d, "S cb=%p\n", (void*)cbs[i]);
  for (uint32_t i = 0; i < n; ++i) {
    CbState* s = cbState(d, cbs[i]);
    if (!s) continue;
    if (d->camOn && s->copies) {
      camState = s->copyCamOk ? 1 : 0;
      if (s->copyCamOk) cam = s->copyCam;
      s->copyCamOk = false;
    }
    if (d->jitOn && s->copies) {
      jitState = s->copyJitOk ? 1 : 0;
      jit[0] = s->copyJit[0];
      jit[1] = s->copyJit[1];
      s->copyJitOk = false;
    }
    if (s->bnd.armed && !s->preAfter.empty()) {
      auto best = std::max_element(s->preAfter.begin(), s->preAfter.end(),
                                   [](auto& a, auto& b) { return a.second < b.second; });
      if (best->second >= 2) d->preUiImg.store(best->first, std::memory_order_relaxed);
    }
    if (s->preSnapSlot >= 0) {
      std::lock_guard lk(d->preM);
      ++d->preSubmitSeq;
      d->preSubmitSlot = s->preSnapSlot;
      d->preSubmitK = s->preSnapK;
      s->preSnapSlot = -1;
    }
    passes.insert(passes.end(), s->passes.begin(), s->passes.end());
    if (s->inPass && s->cur.draws) passes.push_back(s->cur);  // suspended rendering left open
    copies += s->copies;
    s->copies = 0;  // a reusable cb re-submitted re-executes its copies, but count once
    if (col) {
      mvs.insert(mvs.end(), s->mv.begin(), s->mv.end());
      s->mv.clear();
      colCopies.insert(colCopies.end(), s->colCopies.begin(), s->colCopies.end());
      s->colCopies.clear();
    }
  }
  if (col) {
    const VkImage main = d->mainDepth.load(std::memory_order_relaxed);
    std::lock_guard lk(d->fm);
    for (const PassRec& p : passes) {
      if (p.cols.empty() || !p.draws) continue;
      for (const ColAtt& a : p.cols) {
        MvUse& u = d->colFrame[a.img];
        ++u.attachWrites;
        if (main && p.depth == main) ++u.attachWritesWithDepth;
      }
      if (main && p.depth == main && p.draws > d->gbufFrame.draws) {
        d->gbufFrame.draws = p.draws;
        d->gbufFrame.atts = p.cols;
      }
    }
    for (const CbMv& m : mvs) d->colFrame[m.img].add(m.use);
    for (auto& [img, k] : colCopies) d->colCopiesFrame[img] += k;
  }
  if (!passes.empty()) {
    std::lock_guard lk(d->fm);
    for (const PassRec& p : passes) {
      if (!p.depth) continue;
      FrameStat& f = d->frame[p.depth];
      f.draws += p.draws;
      if (p.draws > f.maxPass) {
        f.maxPass = p.draws;
        f.maxArea = p.area;
        f.haveView = p.view.best(f.maxView);
        f.vpPos = p.vpPos;
        f.vpNeg = p.vpNeg;
      }
    }
  }
  if (camState >= 0) {
    std::lock_guard lk(d->fm);
    d->camFrameOk = camState == 1;
    if (camState == 1) d->camFrame = cam;
  }
  if (jitState >= 0) {
    std::lock_guard lk(d->fm);
    d->jitFrameOk = jitState == 1;
    d->jitFrame[0] = jitState == 1 ? jit[0] : 0.0f;
    d->jitFrame[1] = jitState == 1 ? jit[1] : 0.0f;
  }
  if (copies) d->copiesSubmitted.fetch_add(copies, std::memory_order_acq_rel);
}

VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo* si, VkFence fence) {
  Dev* d = dev(q);
  VkResult r = d->QueueSubmit(q, n, si, fence);
  if (r == VK_SUCCESS)
    for (uint32_t i = 0; i < n; ++i) submitted(d, si[i].commandBufferCount, si[i].pCommandBuffers);
  return r;
}

VkResult submit2(Dev* d, PFN_vkQueueSubmit2 fn, VkQueue q, uint32_t n, const VkSubmitInfo2* si, VkFence fence) {
  VkResult r = fn(q, n, si, fence);
  if (r != VK_SUCCESS) return r;
  thread_local std::vector<VkCommandBuffer> cbs;
  for (uint32_t i = 0; i < n; ++i) {
    cbs.clear();
    for (uint32_t j = 0; j < si[i].commandBufferInfoCount; ++j) cbs.push_back(si[i].pCommandBufferInfos[j].commandBuffer);
    submitted(d, uint32_t(cbs.size()), cbs.data());
  }
  return r;
}
VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit2(VkQueue q, uint32_t n, const VkSubmitInfo2* si, VkFence f) {
  Dev* d = dev(q);
  return submit2(d, d->QueueSubmit2, q, n, si, f);
}
VKAPI_ATTR VkResult VKAPI_CALL QueueSubmit2KHR(VkQueue q, uint32_t n, const VkSubmitInfo2* si, VkFence f) {
  Dev* d = dev(q);
  return submit2(d, d->QueueSubmit2KHR, q, n, si, f);
}

// ---------------------------------------------------------------- present side

// (pm held) Re-pick the main depth from last frame's stats; switch targets with hysteresis.
void pickTarget(Dev* d, const SwapInfo& sc, std::unordered_map<VkImage, FrameStat>& frame) {
  std::vector<DepthCandidate> cands;
  std::vector<VkImage> handles;
  std::vector<ImgInfo> infos;
  {
    std::shared_lock lk(d->m);
    for (auto& [img, st] : frame) {
      auto it = d->images.find(img);
      if (it == d->images.end()) continue;
      const ImgInfo& ii = it->second;
      DepthCandidate c;
      c.id = reinterpret_cast<uint64_t>(img);
      c.width = ii.extent.width;
      c.height = ii.extent.height;
      c.format = ii.format;
      c.samples = ii.samples;
      c.layers = ii.layers;
      c.is2D = ii.type == VK_IMAGE_TYPE_2D;
      c.draws = st.draws;
      cands.push_back(c);
      handles.push_back(img);
      infos.push_back(ii);
    }
  }
  const int i = pickMainDepth(cands, sc.extent.width, sc.extent.height);
  if (d->debug) {  // candidate summary every 2 s
    static thread_local Clock::time_point lastDbg{};
    const auto now = Clock::now();
    if (now - lastDbg > std::chrono::seconds(2)) {
      lastDbg = now;
      size_t nImg, nView;
      {
        std::shared_lock lk(d->m);
        nImg = d->images.size();
        nView = d->views.size();
      }
      std::string top;
      std::vector<size_t> ord(cands.size());
      for (size_t k = 0; k < ord.size(); ++k) ord[k] = k;
      std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return cands[a].draws > cands[b].draws; });
      for (size_t k = 0; k < ord.size() && k < 4; ++k) {
        const DepthCandidate& c = cands[ord[k]];
        char b[96];
        std::snprintf(b, sizeof b, " [%ux%u fmt %d x%u L%u %u draws]", c.width, c.height, int(c.format),
                      unsigned(c.samples), c.layers, c.draws);
        top += b;
      }
      if (i >= 0) {  // the biggest pass's renderArea and voted viewport (resolve area)
        const FrameStat& fs = frame[handles[size_t(i)]];
        char b[128];
        std::snprintf(b, sizeof b, "; biggest pass area %ux%u+%d+%d viewport %s%ux%u+%d+%d", fs.maxArea.extent.width,
                      fs.maxArea.extent.height, fs.maxArea.offset.x, fs.maxArea.offset.y, fs.haveView ? "" : "none ",
                      fs.maxView.extent.width, fs.maxView.extent.height, fs.maxView.offset.x, fs.maxView.offset.y);
        top += b;
      }
      refrakt::log(Level::Info, "injector debug: %zu depth images, %zu views, %zu drawn this frame, pick %d:%s",
                   nImg, nView, cands.size(), i, top.c_str());
    }
  }
  if (i < 0) {
    if (!d->warnedNoDepth && d->presents > 120) {
      refrakt::log(Level::Info, "injector: no plausible scene depth among %zu depth images drawn to (swapchain %ux%u)",
                   frame.size(), sc.extent.width, sc.extent.height);
      d->warnedNoDepth = true;
    }
    return;
  }
  VkImage img = handles[size_t(i)];
  d->chosenStat = frame[img];
  const ImgInfo& ii = infos[size_t(i)];
  const bool current = d->target && d->target->src == img && d->target->srcSerial == ii.serial;
  if (current) {
    d->pendingPick = VK_NULL_HANDLE;
    d->pendingCount = 0;
    std::lock_guard lk(d->chosenMtx);
    if (d->chosen.src != img) {  // re-publish (was cleared by a DestroyImage race)
      d->chosen.src = img;
      d->chosen.format = ii.format;
      d->chosen.extent = {ii.extent.width, ii.extent.height};
      d->chosen.copy = d->target->copy.image;
    }
    d->chosen.prevMaxPass = d->chosenStat.maxPass;
    d->mainDepth = img;
    return;
  }
  if (d->pendingPick != img) {
    d->pendingPick = img;
    d->pendingCount = 0;
  }
  if (d->target && ++d->pendingCount < 3) return;
  d->pendingPick = VK_NULL_HANDLE;
  d->pendingCount = 0;

  auto t = std::make_unique<Target>();
  t->gen = ++d->targetGen;
  t->src = img;
  t->srcSerial = ii.serial;
  t->format = ii.format;
  t->samples = ii.samples;
  t->extent = {ii.extent.width, ii.extent.height};
  const bool ok =
      makeImage(d, t->copy, ii.format, t->extent, ii.samples,
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_DEPTH_BIT) &&
      makeImage(d, t->raw, VK_FORMAT_R32_SFLOAT, t->extent, 1,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT) &&
      makeImage(d, t->inv, VK_FORMAT_R16_SFLOAT, t->extent, 1, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                VK_IMAGE_ASPECT_COLOR_BIT) &&
      (!d->camOn || makeImage(d, t->rawPrev, VK_FORMAT_R32_SFLOAT, t->extent, 1,
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT));
  if (!ok || (ii.samples > 1 && !d->resolveMS)) {
    refrakt::log(Level::Warn, "injector: cannot create depth copy images (%ux%u fmt %d x%u)", t->extent.width,
                 t->extent.height, ii.format, ii.samples);
    freeTarget(d, *t);
    return;
  }
  refrakt::log(Level::Info, "injector: main depth %ux%u fmt %d samples %u, %u draws (biggest pass %u, area %ux%u, "
               "viewport %s%dx%d+%d+%d), %zu candidates",
               t->extent.width, t->extent.height, ii.format, ii.samples, d->chosenStat.draws, d->chosenStat.maxPass,
               d->chosenStat.maxArea.extent.width, d->chosenStat.maxArea.extent.height,
               d->chosenStat.haveView ? "" : "none ", int(d->chosenStat.maxView.extent.width),
               int(d->chosenStat.maxView.extent.height), d->chosenStat.maxView.offset.x, d->chosenStat.maxView.offset.y,
               cands.size());
  {
    std::lock_guard lk(d->chosenMtx);
    d->chosen = Chosen();
    d->chosen.src = img;
    d->chosen.format = ii.format;
    d->chosen.extent = t->extent;
    d->chosen.copy = t->copy.image;
    d->chosen.prevMaxPass = d->chosenStat.maxPass;
    d->mainDepth = img;
  }
  if (d->target) d->retired.emplace_back(d->presents, std::move(d->target));
  d->target = std::move(t);
  d->lastCopies = d->copiesSubmitted.load();  // copies so far went to the old target
}

void readProbe(Dev* d, Slot& s) {
  invalidate(d, s.probe);
  const float* v = static_cast<const float*>(s.probe.map);
  thread_local std::vector<float> z;
  z.resize(kGridN);
  for (uint32_t i = 0; i < kGridN; ++i) z[i] = v[2 * i];
  const ZStats st = analyseZ(z.data(), z.size());
  if (d->debug) {
    float lo = 1e9f, hi = -1e9f;
    size_t n0 = 0, n1 = 0;
    for (float x : z) lo = std::min(lo, x), hi = std::max(hi, x), n0 += x <= 0.0f, n1 += x >= 1.0f;
    refrakt::log(Level::Info,
                 "injector probe: z %.5f..%.5f (%zu at 0, %zu at 1, z[1000] %.5f) flat %d far %d median %.5f scale %.2f",
                 lo, hi, n0, n1, z[1000], st.flat, st.farVote, st.median, d->scale);
  }
  const bool before = d->reversed, wasDecided = d->rz.decided();
  d->rz.add(st);
  if (d->rz.decided()) d->reversed = d->rz.reversed();
  if (!st.flat) {
    const float sc = disparityScale(z.data(), z.size(), d->reversed);
    d->scale = d->scale * 0.7f + sc * 0.3f;
  }
  if (d->rz.decided() && (!wasDecided || before != d->reversed))
    refrakt::log(Level::Info, "injector: depth convention %s (median z %.4f, far vote %d)",
                 d->reversed ? "reversed-Z" : "standard-Z", st.median, st.farVote);
}

void imgBarrier(const refrakt::DeviceDispatch& v, VkCommandBuffer cmd, VkImage img, VkImageLayout from,
                VkImageLayout to, VkPipelineStageFlags ss, VkAccessFlags sa, VkPipelineStageFlags ds,
                VkAccessFlags da) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcAccessMask = sa;
  b.dstAccessMask = da;
  b.oldLayout = from;
  b.newLayout = to;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = img;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  v.CmdPipelineBarrier(cmd, ss, ds, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void memBarrier(const refrakt::DeviceDispatch& v, VkCommandBuffer cmd, VkPipelineStageFlags ss, VkAccessFlags sa,
                VkPipelineStageFlags ds, VkAccessFlags da) {
  VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  m.srcAccessMask = sa;
  m.dstAccessMask = da;
  v.CmdPipelineBarrier(cmd, ss, ds, 0, 1, &m, 0, nullptr, 0, nullptr);
}

void recordProbe(Dev* d, VkCommandBuffer cmd, VkDescriptorSet set, Buffer& buf, VkImageView model,
                 VkImageLayout modelLayout) {
  const auto& v = d->vk();
  VkDescriptorBufferInfo bi{buf.buf, 0, VK_WHOLE_SIZE};
  const VkDescriptorImageInfo raw{d->sampler, d->target->raw.view, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo mod{d->sampler, model ? model : d->target->raw.view,
                                  model ? modelLayout : VK_IMAGE_LAYOUT_GENERAL};
  const auto CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writeSets(d, set, {raw, mod}, {CIS, CIS, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, &bi);
  memBarrier(v, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
  ProbePC pc{{int32_t(kGridW), int32_t(kGridH)}, model ? 1 : 0};
  v.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->probePipe);
  v.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->probePl, 0, 1, &set, 0, nullptr);
  v.CmdPushConstants(cmd, d->probePl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
  v.CmdDispatch(cmd, kGridW / 8, kGridH / 4, 1);
  memBarrier(v, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
             VK_ACCESS_HOST_READ_BIT);
}

// ---------------------------------------------------------------- "depth" provider override

static_assert(int(DepthPick::Engine) == refrakt::kDepthEngine && int(DepthPick::Model) == refrakt::kDepthModel &&
              int(DepthPick::Calibrated) == refrakt::kDepthModelCalibrated);
static_assert(kDepthHoldPresents < kRetireAfter, "held engine image must outlive the hold");

class EngineDepthProvider final : public refrakt::Provider {
 public:
  explicit EngineDepthProvider(std::unique_ptr<refrakt::Provider> model) : inner_(std::move(model)) {}
  std::string_view name() const override { return "depth"; }
  bool init(refrakt::FrameContext& ctx) override {
    if (inner_ && !inner_->init(ctx)) inner_.reset();
    return true;
  }
  void record(refrakt::FrameContext& ctx) override;
  // Engine depth always wins. The model (AI depth, [depth] enabled) is only a
  // labelled fallback: mapped to the engine scale when a hybrid fit exists, raw
  // only after engine depth has been missing for a while (inj_logic.h
  // depthFallbackPick). It never stands in for single missing frames: those
  // keep the last engine image (no per-frame flips between two depth scales).
  const refrakt::ImageRef* output() const override {
    switch (src_) {
      case refrakt::kDepthEngine:
      case refrakt::kDepthModelCalibrated: return &out_;
      case refrakt::kDepthModel: return inner_ ? inner_->output() : nullptr;
      default: return nullptr;
    }
  }
  // The model's confidence goes with model depth only (effects fade uncertain
  // AI edges); engine depth has none.
  const refrakt::ImageRef* output2() const override {
    return (src_ == refrakt::kDepthModel || src_ == refrakt::kDepthModelCalibrated) && inner_ ? inner_->output2()
                                                                                              : nullptr;
  }
  float scalar() const override { return float(src_); }  // refrakt::DepthSource

 private:
  bool applyCalib(Dev* d, refrakt::FrameContext& ctx);
  std::unique_ptr<refrakt::Provider> inner_;
  refrakt::ImageRef out_{};
  refrakt::DepthSource src_ = refrakt::kDepthNone, loggedSrc_ = refrakt::kDepthNone;
  uint64_t lastEnginePresent_ = 0;
  bool everEngine_ = false;
  bool engine_ = false, announced_ = false, calibrated_ = false, calibAnnounced_ = false;
};

// Engine depth missing: map the model output into the engine scale with the
// last good hybrid fit (inj_logic.h CalibMap). Records into ctx.cmd.
bool EngineDepthProvider::applyCalib(Dev* d, refrakt::FrameContext& ctx) {
  const refrakt::ImageRef* model = inner_ ? inner_->output() : nullptr;
  if (!model || !model->view || !model->image) return false;
  std::lock_guard lk(d->pm);
  if (!d->hybridApply || !d->gpuReady || !d->calibPipe) return false;
  const double age = std::chrono::duration<double>(Clock::now() - d->lastFitTime).count();
  const CalibMap cm = calibMap(d->lastFit, d->lastFitScale, age);
  if (!cm.ok) return false;
  const auto& v = d->vk();
  const VkExtent2D ext = model->extent;
  if (!d->calibOut.image || d->calibExt.width != ext.width || d->calibExt.height != ext.height) {
    if (d->calibOut.image) {
      v.DeviceWaitIdle(d->device);  // resize only
      freeImage(d, d->calibOut);
    }
    if (!makeImage(d, d->calibOut, VK_FORMAT_R16_SFLOAT, ext, 1,
                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT)) {
      freeImage(d, d->calibOut);
      d->calibPipe = VK_NULL_HANDLE;
      return false;
    }
    d->calibExt = ext;
    d->calibInit = false;
  }
  if (!d->calibInit) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = d->calibOut.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    v.CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                         nullptr, 0, nullptr, 1, &b);
    d->calibInit = true;
  }
  VkDescriptorSet set = d->calibSets[ctx.frameIndex % d->calibSets.size()];
  writeSets(d, set, {{d->sampler, model->view, model->layout}, {VK_NULL_HANDLE, d->calibOut.view, VK_IMAGE_LAYOUT_GENERAL}},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE}, nullptr);
  memBarrier(v, ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
             VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  CalibPC pc{{int32_t(ext.width), int32_t(ext.height)}, cm.k, cm.c};
  v.CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->calibPipe);
  v.CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->calibPl, 0, 1, &set, 0, nullptr);
  v.CmdPushConstants(ctx.cmd, d->calibPl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
  v.CmdDispatch(ctx.cmd, (ext.width + 7) / 8, (ext.height + 7) / 8, 1);
  memBarrier(v, ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
  out_ = {d->calibOut.image, d->calibOut.view, VK_FORMAT_R16_SFLOAT, ext, VK_IMAGE_LAYOUT_GENERAL};
  if (!calibAnnounced_) {
    refrakt::log(Level::Info, "depth provider: engine depth missing, model depth mapped to engine scale "
                 "(inv = %.3f * model %+.3f, fit r2 %.2f, %.0f s old)", cm.k, cm.c, d->lastFit.r2, age);
    calibAnnounced_ = true;
  }
  return true;
}

void EngineDepthProvider::record(refrakt::FrameContext& ctx) {
  Dev* d = ctx.device ? devByHandle(ctx.device) : nullptr;
  engine_ = false;
  bool hybrid = false, held = false;
  uint64_t presents = 0;
  if (d) {
    std::lock_guard lk(d->pm);
    presents = d->presents;
    if (d->target && d->target->resolved && d->presents - d->lastResolvePresent < 30) {
      engine_ = true;
      out_ = {d->target->inv.image, d->target->inv.view, VK_FORMAT_R16_SFLOAT, d->target->extent,
              VK_IMAGE_LAYOUT_GENERAL};
      hybrid = d->hybridLog;
      lastEnginePresent_ = d->presents;
      everEngine_ = true;
    } else if (everEngine_ && !d->gpuFailed && d->presents - lastEnginePresent_ < kDepthHoldPresents) {
      // A new main-depth target not resolved yet (re-pick) or a short gap: keep the
      // last engine image (retired targets live kRetireAfter presents) instead of
      // flipping to the model's depth scale for a frame or two.
      held = true;
    }
  }
  if (engine_ && !announced_) {
    refrakt::log(Level::Info, "depth provider: using engine depth (injector)%s",
                 inner_ ? "; AI depth only as a fallback while engine depth is missing" : "");
    announced_ = true;
  }
  if (inner_ && (!(engine_ || held) || hybrid)) inner_->record(ctx);
  const bool wasCalibrated = calibrated_;
  calibrated_ = !engine_ && !held && d && inner_ && applyCalib(d, ctx);
  if (wasCalibrated && !calibrated_) calibAnnounced_ = false;
  const uint64_t missing = everEngine_ ? presents - lastEnginePresent_ : presents;
  src_ = refrakt::DepthSource(int(depthFallbackPick(engine_ || held, calibrated_, inner_ && inner_->output(), missing)));
  if (src_ != loggedSrc_) {
    static const char* what[] = {"none", "AI model (fallback: no engine depth for a while)", "engine depth",
                                 "AI model mapped to the engine scale (fallback: engine depth missing)"};
    refrakt::log(src_ == refrakt::kDepthEngine ? Level::Info : Level::Warn, "depth provider: source %s",
                 what[int(src_)]);
    loggedSrc_ = src_;
  }
  if (!engine_ || !hybrid || !inner_) return;
  const refrakt::ImageRef* model = inner_->output();
  if (!model || !model->view) return;

  // Hybrid calibration: once per second, affine fit model = a * engine + b.
  std::lock_guard lk(d->pm);
  const auto now = Clock::now();
  if (now - d->lastHybrid < std::chrono::seconds(1) || !d->gpuReady || !d->target) return;
  d->lastHybrid = now;
  if (d->hybridRecorded) {  // recorded >= 1 s ago: long done on the GPU
    invalidate(d, d->hybrid);
    const float* v = static_cast<const float*>(d->hybrid.map);
    thread_local std::vector<float> x, y;
    x.resize(kGridN);
    y.resize(kGridN);
    for (uint32_t i = 0; i < kGridN; ++i) {
      const float z = v[2 * i];
      x[i] = d->reversed ? z : 1.0f - z;  // engine disparity (raw, affine in 1/depth)
      y[i] = v[2 * i + 1];
    }
    const AffineFit f = fitAffine(x.data(), y.data(), kGridN);
    if (f.ok) {
      const double t = std::chrono::duration<double>(now - d->t0).count();
      refrakt::log(Level::Info, "hybrid depth: model = %.4f * engine + %.4f (r2 %.3f, n %zu, %s)", f.a, f.b, f.r2,
                   f.n, d->reversed ? "reversed-Z" : "standard-Z");
      if (f.r2 >= kCalibMinR2) {  // kept for when engine depth goes missing
        d->lastFit = f;
        d->lastFitScale = d->scale;
        d->lastFitTime = now;
      }
      if (d->calibFile) {
        std::fprintf(d->calibFile,
                     "{\"t\":%.3f,\"present\":%llu,\"a\":%.6g,\"b\":%.6g,\"r2\":%.4f,\"n\":%zu,\"reversed_z\":%s}\n", t,
                     (unsigned long long)d->presents, f.a, f.b, f.r2, f.n, d->reversed ? "true" : "false");
        std::fflush(d->calibFile);
      }
    }
  }
  recordProbe(d, ctx.cmd, d->hybridSet, d->hybrid, model->view, model->layout);
  d->hybridRecorded = true;
}



// ---------------------------------------------------------------- "normals" / "material" providers (engine G-buffer)
// docs/contracts.md "G-buffer providers", docs/engine-profiles.md. The G-buffer pass attachments are
// copied at the end of the pass (the recorder's colour-target path, colPassEnded); here, once per
// frame: gbuf_fit (planar sample pairs engine normal / depth normal) -> gbuf_solve (rotation
// world -> view, Kabsch on inliers, temporal blend) -> gbuf_decode (normals, material, base colour).

struct GbufPC {
  uint32_t size[2];
  float tanHalf[2];
  uint32_t layoutId;
  uint32_t frame;
  float alpha;
  uint32_t nSamples;
};
static_assert(sizeof(GbufPC) <= 128);
constexpr uint32_t kGbufFitW = 128, kGbufFitH = 72, kGbufSamples = kGbufFitW * kGbufFitH;

// Which copied attachments are normal / material / base colour for the engine (by format and order;
// the attachment index alone is game / config specific). Returns false when the set is incomplete.
bool gbufPick(Dev* d, ColTarget*& a, ColTarget*& b, ColTarget*& c) {
  a = b = c = nullptr;
  std::vector<ColTarget*> ts;
  for (auto& t : d->colTargets)
    if (t && t->gbufIndex >= 0 && t->view) ts.push_back(t.get());
  std::sort(ts.begin(), ts.end(), [](ColTarget* x, ColTarget* y) { return x->gbufIndex < y->gbufIndex; });
  auto rgba8 = [](VkFormat f) {
    return f == VK_FORMAT_R8G8B8A8_UNORM || f == VK_FORMAT_B8G8R8A8_UNORM || f == VK_FORMAT_R8G8B8A8_SRGB ||
           f == VK_FORMAT_B8G8R8A8_SRGB;
  };
  if (d->gbufLayout == 0) {  // Unreal: GBufferA = A2B10G10R10, then GBufferB, GBufferC (8-bit RGBA)
    for (ColTarget* t : ts) {
      if (!a) {
        if (t->format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || t->format == VK_FORMAT_A2R10G10B10_UNORM_PACK32) a = t;
      } else if (!b && rgba8(t->format)) {
        b = t;
      } else if (b && !c && rgba8(t->format)) {
        c = t;
      }
    }
  } else if (d->gbufLayout == 1) {  // REDengine: docs/engine-profiles.md "REDengine G-buffer"
    for (ColTarget* t : ts) {
      if (t->gbufIndex == d->redNormalAtt) a = t;
      if (t->gbufIndex == d->redMaterialAtt) b = t;
      if (t->gbufIndex == d->redBaseAtt) c = t;
    }
  }
  return a && b && c && a->extent.width == b->extent.width && a->extent.width == c->extent.width &&
         a->extent.height == b->extent.height && a->extent.height == c->extent.height;
}

bool gbufSetup(Dev* d, VkExtent2D ext, VkCommandBuffer cmd) {
  Dev::GbufDec& g = d->gbd;
  const auto& v = d->vk();
  if (g.failed) return false;
  if (!g.decode) {
    const auto CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
               SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const VkDescriptorType types[9] = {CIS, CIS, CIS, CIS, SB, SB, SI, SI, SI};
    VkDescriptorSetLayoutBinding bd[9];
    for (uint32_t i = 0; i < 9; ++i) bd[i] = {i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = 9;
    ci.pBindings = bd;
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GbufPC)};
    VkPipelineLayoutCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pci.setLayoutCount = 1;
    pci.pSetLayouts = &g.dsl;
    pci.pushConstantRangeCount = 1;
    pci.pPushConstantRanges = &pr;
    const uint32_t n = uint32_t(g.sets.size());
    VkDescriptorPoolSize ps[3] = {{CIS, 4 * n}, {SB, 2 * n}, {SI, 3 * n}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = n;
    dpi.poolSizeCount = 3;
    dpi.pPoolSizes = ps;
    bool ok = v.CreateDescriptorSetLayout(d->device, &ci, nullptr, &g.dsl) == VK_SUCCESS &&
              v.CreatePipelineLayout(d->device, &pci, nullptr, &g.pl) == VK_SUCCESS &&
              v.CreateDescriptorPool(d->device, &dpi, nullptr, &g.pool) == VK_SUCCESS;
    if (ok) {
      std::array<VkDescriptorSetLayout, 8> l;
      l.fill(g.dsl);
      VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
      dai.descriptorPool = g.pool;
      dai.descriptorSetCount = n;
      dai.pSetLayouts = l.data();
      ok = v.AllocateDescriptorSets(d->device, &dai, g.sets.data()) == VK_SUCCESS;
    }
    ok = ok && makeBuffer(d, g.samples, VkDeviceSize(kGbufSamples) * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) &&
         makeBuffer(d, g.state, 64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    if (ok) {
      std::memset(g.state.map, 0, 64);
      g.fit = makePipe(d, gbuf_fit, g.pl);
      g.solve = makePipe(d, gbuf_solve, g.pl);
      g.decode = makePipe(d, gbuf_decode, g.pl);
    }
    if (!g.fit || !g.solve || !g.decode) {
      refrakt::log(Level::Warn, "G-buffer providers: pipeline setup failed; depth-derived normals stay in use");
      g.failed = true;
      return false;
    }
  }
  if (!g.normals.image || g.ext.width != ext.width || g.ext.height != ext.height) {
    if (g.normals.image) {
      v.DeviceWaitIdle(d->device);  // resize only
      freeImage(d, g.normals);
      freeImage(d, g.material);
      freeImage(d, g.base);
    }
    const VkImageUsageFlags u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!makeImage(d, g.normals, VK_FORMAT_R16G16B16A16_SFLOAT, ext, 1, u, VK_IMAGE_ASPECT_COLOR_BIT) ||
        !makeImage(d, g.material, VK_FORMAT_R8G8B8A8_UNORM, ext, 1, u, VK_IMAGE_ASPECT_COLOR_BIT) ||
        !makeImage(d, g.base, VK_FORMAT_R8G8B8A8_UNORM, ext, 1, u, VK_IMAGE_ASPECT_COLOR_BIT)) {
      freeImage(d, g.normals);
      freeImage(d, g.material);
      freeImage(d, g.base);
      refrakt::log(Level::Warn, "G-buffer providers: images failed; depth-derived normals stay in use");
      g.failed = true;
      return false;
    }
    g.ext = ext;
    for (VkImage im : {g.normals.image, g.material.image, g.base.image})
      imgBarrier(v, cmd, im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
  }
  return true;
}

// Runs the decode once per frame (both providers call it). True when this frame's outputs are valid.
bool gbufRun(Dev* d, refrakt::FrameContext& ctx) {
  Dev::GbufDec& g = d->gbd;
  std::lock_guard lk(d->pm);
  if (g.lastFrame == ctx.frameIndex + 1) return g.valid;
  g.lastFrame = ctx.frameIndex + 1;
  g.valid = false;
  ColTarget *a, *b, *c;
  // fresh G-buffer copies (this or the last few presents) and fresh engine depth
  if (d->gbufLayout < 0 || !d->target || !d->target->resolved || d->presents - d->lastResolvePresent > 2 ||
      d->presents - d->gbufCopiedAt > 2 || !gbufPick(d, a, b, c))
    return false;
  const VkExtent2D ext = a->extent;
  if (!gbufSetup(d, ext, ctx.cmd)) return false;
  const auto& v = d->vk();
  VkDescriptorSet set = g.sets[g.setIdx++ % g.sets.size()];
  VkDescriptorImageInfo ii[4] = {{d->sampler, d->target->inv.view, VK_IMAGE_LAYOUT_GENERAL},
                                 {d->sampler, a->view, VK_IMAGE_LAYOUT_GENERAL},
                                 {d->sampler, b->view, VK_IMAGE_LAYOUT_GENERAL},
                                 {d->sampler, c->view, VK_IMAGE_LAYOUT_GENERAL}};
  VkDescriptorBufferInfo bi[2] = {{g.samples.buf, 0, VK_WHOLE_SIZE}, {g.state.buf, 0, VK_WHOLE_SIZE}};
  VkDescriptorImageInfo oi[3] = {{VK_NULL_HANDLE, g.normals.view, VK_IMAGE_LAYOUT_GENERAL},
                                 {VK_NULL_HANDLE, g.material.view, VK_IMAGE_LAYOUT_GENERAL},
                                 {VK_NULL_HANDLE, g.base.view, VK_IMAGE_LAYOUT_GENERAL}};
  VkWriteDescriptorSet w[9];
  for (uint32_t i = 0; i < 9; ++i) {
    w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w[i].dstSet = set;
    w[i].dstBinding = i;
    w[i].descriptorCount = 1;
    if (i < 4) {
      w[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      w[i].pImageInfo = &ii[i];
    } else if (i < 6) {
      w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      w[i].pBufferInfo = &bi[i - 4];
    } else {
      w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      w[i].pImageInfo = &oi[i - 6];
    }
  }
  v.UpdateDescriptorSets(d->device, 9, w, 0, nullptr);
  GbufPC pc{};
  pc.size[0] = ext.width;
  pc.size[1] = ext.height;
  const float ty = std::tan(d->gbufFov * 0.5f * 3.14159265f / 180.f);
  pc.tanHalf[0] = ty * float(ext.width) / float(std::max(ext.height, 1u));
  pc.tanHalf[1] = ty;
  pc.layoutId = uint32_t(d->gbufLayout);
  pc.frame = uint32_t(ctx.frameIndex);
  pc.alpha = d->gbufAlpha;
  pc.nSamples = kGbufSamples;
  VkCommandBuffer cmd = ctx.cmd;
  // the copies were made in the game's command buffers (transfer); the depth by our resolve (compute)
  memBarrier(v, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  v.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.pl, 0, 1, &set, 0, nullptr);
  v.CmdPushConstants(cmd, g.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
  if (d->gbufLayout == 0 || d->gbufLayout == 1) {  // world-space normals: fit the view rotation
    v.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.fit);
    v.CmdDispatch(cmd, kGbufFitW / 8, kGbufFitH / 8, 1);
    memBarrier(v, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    v.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.solve);
    v.CmdDispatch(cmd, 1, 1, 1);
    memBarrier(v, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
  }
  v.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.decode);
  v.CmdDispatch(cmd, (ext.width + 7) / 8, (ext.height + 7) / 8, 1);
  memBarrier(v, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
  // the rotation state lives in host-visible memory: log it now and then (a frame or two old)
  const auto now = Clock::now();
  if (now - g.lastLog > std::chrono::seconds(g.announced ? 10 : 2)) {
    g.lastLog = now;
    invalidate(d, g.state);
    invalidate(d, g.samples);
    uint32_t why[6] = {};  // fit samples: used, sky, not planar, degenerate, no engine normal, other
    for (uint32_t i = 0; i < kGbufSamples; ++i) {
      const float* fs = static_cast<const float*>(g.samples.map) + i * 8;
      why[fs[3] > 0.f ? 0 : std::min(5, std::max(1, int(fs[7] + 0.5f)))]++;
    }
    refrakt::log(Level::Info, "G-buffer fit samples: used %u, sky %u, not planar %u, degenerate %u, no normal %u",
                 why[0], why[1], why[2], why[3], why[4]);
    const float* s = static_cast<const float*>(g.state.map);
    refrakt::log(Level::Info,
                 "G-buffer providers: %s layout, %ux%u, view rotation %s (inliers %.0f of %.0f samples, mean %.1f deg)"
                 " R rows (%.2f %.2f %.2f) (%.2f %.2f %.2f) (%.2f %.2f %.2f)",
                 d->gbufLayout == 0 ? "Unreal" : "REDengine", ext.width, ext.height, s[12] > 0.5f ? "fitted" : "not yet",
                 s[13], s[15], s[14], s[0], s[1], s[2], s[4], s[5], s[6], s[8], s[9], s[10]);
    g.announced = true;
  }
  g.valid = true;
  return true;
}

class EngineGbufProvider final : public refrakt::Provider {
 public:
  explicit EngineGbufProvider(bool normals) : normals_(normals) {}
  std::string_view name() const override { return normals_ ? "normals" : "material"; }
  bool init(refrakt::FrameContext&) override { return true; }
  void record(refrakt::FrameContext& ctx) override {
    Dev* d = ctx.device ? devByHandle(ctx.device) : nullptr;
    ok_ = d && d->gbufLayout >= 0 && gbufRun(d, ctx);
    if (!ok_) return;
    const Dev::GbufDec& g = d->gbd;
    out_ = normals_ ? refrakt::ImageRef{g.normals.image, g.normals.view, VK_FORMAT_R16G16B16A16_SFLOAT, g.ext,
                                        VK_IMAGE_LAYOUT_GENERAL}
                    : refrakt::ImageRef{g.material.image, g.material.view, VK_FORMAT_R8G8B8A8_UNORM, g.ext,
                                        VK_IMAGE_LAYOUT_GENERAL};
    out2_ = refrakt::ImageRef{g.base.image, g.base.view, VK_FORMAT_R8G8B8A8_UNORM, g.ext, VK_IMAGE_LAYOUT_GENERAL};
  }
  const refrakt::ImageRef* output() const override { return ok_ ? &out_ : nullptr; }
  // material: base colour (linear rgb, a = valid)
  const refrakt::ImageRef* output2() const override { return ok_ && !normals_ ? &out2_ : nullptr; }
  float scalar() const override { return ok_ ? 2.f : 0.f; }  // 2 = engine G-buffer (contracts.md)

 private:
  bool normals_;
  bool ok_ = false;
  refrakt::ImageRef out_{}, out2_{};
};

// ---------------------------------------------------------------- "motion" provider override (engine-reproject)

struct EngineMotionPC {
  float M[16];
  float rCur[4];
  float qPrev[4];
  uint32_t sizes[2];  // out w | h << 16, z w | h << 16
  float tol;
  uint32_t flags;
  float mvOffset[2];  // engine_jitter: (jc - jp) in output px, added to every vector
};
static_assert(sizeof(EngineMotionPC) <= 128);

struct EngineMotionSettings {
  int mode = 1;          // 0 never (backend compute / nvof set), 1 auto (camera found), 2 engine-reproject asked
  bool fallback = true;  // optical flow provider on dynamic pixels
  float tol = 0.02f;
  bool debug = false;
};

const EngineMotionSettings& engineMotionSettings() {
  static const EngineMotionSettings s = [] {
    EngineMotionSettings r;
    std::optional<refrakt::Config> cfg = refrakt::loadConfigFile(refrakt::defaultConfigPath());
    auto get = [&](const char* env, const char* key) -> std::string {
      if (const char* e = std::getenv(env); e && *e) return e;
      if (cfg)
        if (auto v = cfg->get("provider.motion", key)) return *v;
      return {};
    };
    const std::string b = get("REFRAKT_MOTION_BACKEND", "backend");
    r.mode = b == "engine-reproject" ? 2 : (b.empty() || b == "auto") ? 1 : 0;
    const std::string fb = get("REFRAKT_MOTION_ENGINE_FALLBACK", "engine_fallback");
    r.fallback = !(fb == "0" || fb == "off" || fb == "none" || fb == "false");
    const std::string t = get("REFRAKT_MOTION_ENGINE_TOL", "engine_tolerance");
    double tol = 0;
    if (!t.empty()) {
      refrakt::parseDouble(t.c_str(), &tol);
      r.tol = std::clamp(float(tol), 0.001f, 1.0f);
    }
    const char* dbg = std::getenv("REFRAKT_MOTION_ENGINE_DEBUG");
    r.debug = dbg && *dbg && std::strcmp(dbg, "0") != 0;
    return r;
  }();
  return s;
}

// Pipeline + images, created on first use (pm held).
bool engineMotionSetup(Dev* d, VkExtent2D ext, VkCommandBuffer cmd) {
  const auto& v = d->vk();
  if (d->engFailed) return false;
  if (!d->engPipe) {
    const auto CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    VkDescriptorSetLayoutBinding b[6];
    const VkDescriptorType types[6] = {CIS, CIS, CIS, CIS, SI, SI};
    for (uint32_t i = 0; i < 6; ++i) b[i] = {i, types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ci.bindingCount = 6;
    ci.pBindings = b;
    VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(EngineMotionPC)};
    VkPipelineLayoutCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pci.setLayoutCount = 1;
    pci.pSetLayouts = &d->engDsl;
    pci.pushConstantRangeCount = 1;
    pci.pPushConstantRanges = &pr;
    const uint32_t n = uint32_t(d->engSets.size());
    VkDescriptorPoolSize ps[2] = {{CIS, 4 * n}, {SI, 2 * n}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = n;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = ps;
    bool ok = v.CreateDescriptorSetLayout(d->device, &ci, nullptr, &d->engDsl) == VK_SUCCESS &&
              v.CreatePipelineLayout(d->device, &pci, nullptr, &d->engPl) == VK_SUCCESS &&
              v.CreateDescriptorPool(d->device, &dpi, nullptr, &d->engPool) == VK_SUCCESS;
    if (ok) {
      std::array<VkDescriptorSetLayout, 8> l;
      l.fill(d->engDsl);
      VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
      dai.descriptorPool = d->engPool;
      dai.descriptorSetCount = n;
      dai.pSetLayouts = l.data();
      ok = v.AllocateDescriptorSets(d->device, &dai, d->engSets.data()) == VK_SUCCESS;
    }
    if (ok) d->engPipe = makePipe(d, engine_motion, d->engPl);
    if (ok && d->dd->props.limits.timestampComputeAndGraphics) {  // GPU time of the pass (logged with the camera stats)
      VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qi.queryCount = uint32_t(2 * d->engQUsed.size());
      if (v.CreateQueryPool(d->device, &qi, nullptr, &d->engQ) != VK_SUCCESS) d->engQ = VK_NULL_HANDLE;
      d->tsPeriod = d->dd->props.limits.timestampPeriod;
    }
    if (!d->engPipe) {
      refrakt::log(Level::Warn, "motion: engine-reproject pipeline setup failed; optical flow only");
      d->engFailed = true;
      return false;
    }
  }
  if (!d->engMotion.image || d->engExt.width != ext.width || d->engExt.height != ext.height) {
    if (d->engMotion.image) {
      v.DeviceWaitIdle(d->device);  // resize only
      freeImage(d, d->engMotion);
      freeImage(d, d->engConf);
    }
    const VkImageUsageFlags u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!makeImage(d, d->engMotion, VK_FORMAT_R16G16_SFLOAT, ext, 1, u, VK_IMAGE_ASPECT_COLOR_BIT) ||
        !makeImage(d, d->engConf, VK_FORMAT_R16_SFLOAT, ext, 1, u, VK_IMAGE_ASPECT_COLOR_BIT)) {
      freeImage(d, d->engMotion);
      freeImage(d, d->engConf);
      refrakt::log(Level::Warn, "motion: engine-reproject images failed; optical flow only");
      d->engFailed = true;
      return false;
    }
    d->engExt = ext;
    for (VkImage im : {d->engMotion.image, d->engConf.image})
      imgBarrier(v, cmd, im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
  }
  return true;
}

class EngineMotionProvider final : public refrakt::Provider {
 public:
  explicit EngineMotionProvider(std::unique_ptr<refrakt::Provider> flow) : inner_(std::move(flow)) {}
  std::string_view name() const override { return "motion"; }
  bool init(refrakt::FrameContext& ctx) override {
    if (inner_ && !inner_->init(ctx)) inner_.reset();
    return true;
  }
  void record(refrakt::FrameContext& ctx) override;
  const refrakt::ImageRef* output() const override {
    if (engine_) return &out_;
    return inner_ && flowOn_ ? inner_->output() : nullptr;
  }
  const refrakt::ImageRef* output2() const override {
    if (engine_) return &out2_;
    return inner_ && flowOn_ ? inner_->output2() : nullptr;
  }
  float scalar() const override {  // MotionSource
    if (engine_) return float(refrakt::kMotionEngine);
    return inner_ && flowOn_ ? inner_->scalar() : 0.0f;
  }

 private:
  std::unique_ptr<refrakt::Provider> inner_;
  std::unique_ptr<refrakt::ConfigWatcher> cfg_;
  bool flowOn_ = true, flowChecked_ = false;
  refrakt::ImageRef out_{}, out2_{};
  bool engine_ = false;
  int announced_ = -1;  // last logged state
  uint64_t frames_ = 0, engineFrames_ = 0;
  Clock::time_point lastLog_{};
};

void EngineMotionProvider::record(refrakt::FrameContext& ctx) {
  const EngineMotionSettings& st = engineMotionSettings();
  Dev* d = ctx.device ? devByHandle(ctx.device) : nullptr;
  const bool want = st.mode > 0 && d && d->camOn && d->engToggle.load(std::memory_order_relaxed);
  ReprojPC rp{};
  VkImageView zv = VK_NULL_HANDLE, zpv = VK_NULL_HANDLE;
  VkExtent2D zext{};
  bool ready = false;
  float jc[2] = {0, 0}, jp[2] = {0, 0};
  if (want) {
    std::lock_guard lk(d->pm);
    const Target* t = d->target.get();
    ready = t && t->resolved && d->lastResolvePresent == d->presents && t->camCurOk && t->camPrevOk &&
            t->rawPrev.view && d->gpuReady && !d->engFailed &&
            makeReproj(toD(t->camCur), toD(t->camPrev), rp);
    if (ready) {
      zv = t->raw.view;
      zpv = t->rawPrev.view;
      zext = t->extent;
      jc[0] = t->jitCur[0];
      jc[1] = t->jitCur[1];
      jp[0] = t->jitPrev[0];
      jp[1] = t->jitPrev[1];
      if (jc[0] != 0 || jc[1] != 0 || jp[0] != 0 || jp[1] != 0) applyJitter(rp, jc, jp, zext.width, zext.height);
    }
  }
  // [motion] enabled (panel "estimated motion", post-mode switch) gates only the
  // optical flow inside; engine motion is not an estimate and stays on.
  if (!cfg_) cfg_ = std::make_unique<refrakt::ConfigWatcher>();
  if (cfg_->poll() || !flowChecked_) {
    bool on = true;
    if (auto v = cfg_->current().get("motion", "enabled")) refrakt::parseBool(*v, &on);
    flowOn_ = on;
    flowChecked_ = true;
  }
  const bool fallback = st.fallback && inner_ && flowOn_;
  if (inner_ && flowOn_ && (!ready || fallback)) inner_->record(ctx);
  ++frames_;
  engine_ = false;
  if (ready) {
    std::lock_guard lk(d->pm);
    const auto& v = d->vk();
    const VkExtent2D ext = ctx.color.extent;
    if (engineMotionSetup(d, ext, ctx.cmd)) {
      const refrakt::ImageRef* fm = fallback ? inner_->output() : nullptr;
      const refrakt::ImageRef* fc = fallback ? inner_->output2() : nullptr;
      const bool fbOk = fm && fm->view && fc && fc->view && fm->extent.width == ext.width &&
                        fm->extent.height == ext.height;
      VkDescriptorSet set = d->engSets[ctx.frameIndex % d->engSets.size()];
      const VkDescriptorImageInfo ii[6] = {
          {d->sampler, zv, VK_IMAGE_LAYOUT_GENERAL},
          {d->sampler, zpv, VK_IMAGE_LAYOUT_GENERAL},
          {d->sampler, fbOk ? fm->view : zv, fbOk ? fm->layout : VK_IMAGE_LAYOUT_GENERAL},
          {d->sampler, fbOk ? fc->view : zv, fbOk ? fc->layout : VK_IMAGE_LAYOUT_GENERAL},
          {VK_NULL_HANDLE, d->engMotion.view, VK_IMAGE_LAYOUT_GENERAL},
          {VK_NULL_HANDLE, d->engConf.view, VK_IMAGE_LAYOUT_GENERAL}};
      VkWriteDescriptorSet w[6]{};
      for (uint32_t i = 0; i < 6; ++i) {
        w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[i].dstSet = set;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[i].pImageInfo = &ii[i];
      }
      v.UpdateDescriptorSets(d->device, 6, w, 0, nullptr);
      EngineMotionPC pc{};
      std::memcpy(pc.M, rp.M, sizeof pc.M);
      std::memcpy(pc.rCur, rp.rCur, sizeof pc.rCur);
      std::memcpy(pc.qPrev, rp.qPrev, sizeof pc.qPrev);
      pc.sizes[0] = ext.width | (ext.height << 16);
      pc.sizes[1] = zext.width | (zext.height << 16);
      pc.mvOffset[0] = (jc[0] - jp[0]) * float(ext.width) / float(std::max(zext.width, 1u));
      pc.mvOffset[1] = (jc[1] - jp[1]) * float(ext.height) / float(std::max(zext.height, 1u));
      pc.tol = st.tol;
      pc.flags = (fbOk ? 1u : 0u) | (st.debug ? 2u : 0u);
      memBarrier(v, ctx.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      const uint32_t qi = uint32_t(ctx.frameIndex % d->engQUsed.size());
      if (d->engQ && d->engQUsed[qi]) {  // 8 frames old: long done
        uint64_t ts[2] = {};
        if (v.GetQueryPoolResults(d->device, d->engQ, 2 * qi, 2, sizeof ts, ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && ts[1] > ts[0] &&
            d->engGpuMs.size() < 100000)
          d->engGpuMs.push_back(float(double(ts[1] - ts[0]) * d->tsPeriod * 1e-6));
        d->engQUsed[qi] = 0;
      }
      if (d->engQ) {
        v.CmdResetQueryPool(ctx.cmd, d->engQ, 2 * qi, 2);
        v.CmdWriteTimestamp(ctx.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, d->engQ, 2 * qi);  // after earlier work
      }
      v.CmdBindPipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->engPipe);
      v.CmdBindDescriptorSets(ctx.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->engPl, 0, 1, &set, 0, nullptr);
      v.CmdPushConstants(ctx.cmd, d->engPl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
      v.CmdDispatch(ctx.cmd, (ext.width + 7) / 8, (ext.height + 7) / 8, 1);
      if (d->engQ) {
        v.CmdWriteTimestamp(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, d->engQ, 2 * qi + 1);
        d->engQUsed[qi] = 1;
      }
      memBarrier(v, ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                 VK_ACCESS_SHADER_READ_BIT);
      out_ = {d->engMotion.image, d->engMotion.view, VK_FORMAT_R16G16_SFLOAT, ext, VK_IMAGE_LAYOUT_GENERAL};
      out2_ = {d->engConf.image, d->engConf.view, VK_FORMAT_R16_SFLOAT, ext, VK_IMAGE_LAYOUT_GENERAL};
      engine_ = true;
      ++engineFrames_;
    }
  }
  const int state = engine_ ? 1 : 0;
  const auto now = Clock::now();
  if (want && state != announced_ && (state == 1 || frames_ > 120) && now - lastLog_ > std::chrono::seconds(5)) {
    lastLog_ = now;
    if (engine_)
      refrakt::log(Level::Info, "motion: engine-reproject (engine depth + camera from vertex constants)%s",
                   fallback ? ", optical flow on dynamic pixels" : ", no fallback on dynamic pixels");
    else
      refrakt::log(Level::Info, "motion: engine camera not available (%llu/%llu frames had it); %s",
                   (unsigned long long)engineFrames_, (unsigned long long)frames_,
                   inner_ ? "optical flow provider" : "no motion");
    announced_ = state;
  }
}

// ---------------------------------------------------------------- colour targets (present side, pm held)

void freeColTarget(Dev* d, ColTarget& t) {
  Owned o{t.copy, t.mem, t.view};
  freeImage(d, o);
  t.copy = VK_NULL_HANDLE;
  t.mem = VK_NULL_HANDLE;
  t.view = VK_NULL_HANDLE;
}

void colFail(Dev* d, const char* what) {
  refrakt::log(Level::Warn, "recorder: %s; motion-vector / G-buffer recording off", what);
  d->colOn = false;
  std::lock_guard lk(d->chosenMtx);
  d->colChosen.clear();
}

// Re-score MV candidates and the G-buffer pass from last frame's evidence;
// create / retire copy images and publish the chosen set to the recording threads.
void updateColTargets(Dev* d, const SwapInfo& sc, std::unordered_map<VkImage, MvUse>& frame, GbufPass& gb) {
  const uint32_t dw = d->target ? d->target->extent.width : 0, dh = d->target ? d->target->extent.height : 0;
  struct Want {
    VkImage img;
    ImgInfo ii;
    int mvRank = -1, gbufIndex = -1;
    double score = 0;
    std::string reasons;
  };
  std::vector<Want> want;
  std::vector<MvCandidate> cands;
  std::vector<std::pair<VkImage, ImgInfo>> handles;
  {
    std::shared_lock lk(d->m);
    if (d->mvOn) {
      for (auto& [img, use] : frame) {
        auto it = d->colImages.find(img);
        if (it == d->colImages.end() || !it->second.xfer || mvFormatPrior(it->second.format) < 0) continue;
        MvCandidate c;
        c.id = it->second.serial;
        c.width = it->second.extent.width;
        c.height = it->second.extent.height;
        c.format = it->second.format;
        c.samples = it->second.samples;
        c.use = use;
        cands.push_back(c);
        handles.push_back({img, it->second});
      }
    }
    if (d->gbufOn && gb.draws) {
      std::vector<std::pair<VkImage, uint32_t>> sig;
      for (const ColAtt& a : gb.atts) {
        auto it = d->colImages.find(a.img);
        if (it == d->colImages.end() || !it->second.xfer) continue;
        if (dw && (it->second.extent.width != dw || it->second.extent.height != dh)) continue;
        if (sig.size() < 8) sig.push_back({a.img, a.index});
      }
      if (sig == d->gbufSig) {
        d->gbufPendingCount = 0;
        d->gbufPassDraws = gb.draws;
      } else if (sig == d->gbufPending) {
        if (++d->gbufPendingCount >= 3 || d->gbufSig.empty()) {
          d->gbufSig = sig;
          d->gbufPassDraws = gb.draws;
          d->gbufPendingCount = 0;
          std::string s;
          for (auto& [img, idx] : sig) {
            const ImgInfo& ii = d->colImages.find(img)->second;  // sig holds tracked images only
            char b[64];
            std::snprintf(b, sizeof b, " [att %u: %ux%u fmt %d]", idx, ii.extent.width, ii.extent.height,
                          int(ii.format));
            s += b;
          }
          refrakt::log(Level::Info, "recorder: G-buffer pass with %u draws, %zu targets:%s", gb.draws, sig.size(),
                       s.c_str());
        }
      } else {
        d->gbufPending = sig;
        d->gbufPendingCount = 1;
      }
      for (auto& [img, idx] : d->gbufSig) {
        auto it = d->colImages.find(img);
        if (it == d->colImages.end()) continue;
        char b[96];
        std::snprintf(b, sizeof b, "geometry-pass att %u (%u draws)", idx, d->gbufPassDraws);
        want.push_back({img, it->second, -1, int(idx), 0, b});
      }
    }
  }
  if (d->mvOn) {
    const std::vector<MvTracker::Pick> before = d->mvTracker.picks();
    const auto& picks = d->mvTracker.update(cands, dw, dh, sc.extent.width, sc.extent.height);
    for (size_t r = 0; r < picks.size(); ++r) {
      for (size_t k = 0; k < cands.size(); ++k) {
        if (cands[k].id != picks[r].id) continue;
        auto w = std::find_if(want.begin(), want.end(), [&](const Want& x) { return x.img == handles[k].first; });
        if (w == want.end()) {
          want.push_back({handles[k].first, handles[k].second, int(r), -1, picks[r].score, picks[r].reasons});
        } else {
          w->mvRank = int(r);
          w->score = picks[r].score;
          w->reasons = picks[r].reasons + "," + w->reasons;
        }
      }
    }
    bool changed = before.size() != picks.size();
    for (size_t i = 0; !changed && i < picks.size(); ++i) changed = before[i].id != picks[i].id;
    if (changed) {
      std::string s;
      for (size_t r = 0; r < picks.size(); ++r)
        for (size_t k = 0; k < cands.size(); ++k)
          if (cands[k].id == picks[r].id) {
            char b[512];
            std::snprintf(b, sizeof b, " [#%zu id %llu %ux%u fmt %d score %.1f: %s]", r,
                          (unsigned long long)picks[r].id, cands[k].width, cands[k].height, int(cands[k].format),
                          picks[r].score, picks[r].reasons.c_str());
            s += b;
          }
      refrakt::log(Level::Info, "recorder: motion-vector candidates (%zu seen, depth %ux%u):%s", cands.size(), dw, dh,
                   picks.empty() ? " none" : s.c_str());
    }
    if (d->debug) {
      static thread_local Clock::time_point lastDbg{};
      const auto now = Clock::now();
      if (now - lastDbg > std::chrono::seconds(2)) {
        lastDbg = now;
        std::string s;
        for (size_t k = 0; k < cands.size() && k < 12; ++k) {
          const MvScore sc2 = scoreMv(cands[k], dw, dh, sc.extent.width, sc.extent.height);
          const MvUse& u = cands[k].use;
          char b[384];
          std::snprintf(b, sizeof b, " [id %llu %ux%u fmt %d aw %u awd %u sw %u r %u rd %u -> %s %.1f %s]",
                        (unsigned long long)cands[k].id, cands[k].width, cands[k].height, int(cands[k].format),
                        u.attachWrites, u.attachWritesWithDepth, u.shaderWrites, u.reads, u.readsWithDepth,
                        sc2.ok ? "ok" : "no", sc2.score, sc2.reasons.c_str());
          s += b;
        }
        refrakt::log(Level::Info, "recorder debug: %zu MV candidates:%s", cands.size(), s.c_str());
      }
    }
  }

  // reconcile our copy images with `want`
  bool changed = false;
  std::vector<std::unique_ptr<ColTarget>> next;
  for (const Want& w : want) {
    std::unique_ptr<ColTarget> t;
    for (auto& cur : d->colTargets)
      if (cur && cur->src == w.img && cur->serial == w.ii.serial) t = std::move(cur);
    if (!t) {
      t = std::make_unique<ColTarget>();
      t->src = w.img;
      t->serial = w.ii.serial;
      t->format = w.ii.format;
      t->extent = {w.ii.extent.width, w.ii.extent.height};
      Owned o;
      if (!makeImage(d, o, t->format, t->extent, 1,
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                     VK_IMAGE_ASPECT_COLOR_BIT)) {
        freeImage(d, o);
        colFail(d, "cannot create a target copy image");
        return;
      }
      t->copy = o.image;
      t->mem = o.mem;
      t->view = o.view;
      changed = true;
    }
    if (t->mvRank != w.mvRank || t->gbufIndex != w.gbufIndex) changed = true;
    t->mvRank = w.mvRank;
    t->gbufIndex = w.gbufIndex;
    t->score = w.score;
    t->reasons = w.reasons;
    next.push_back(std::move(t));
  }
  for (auto& cur : d->colTargets)
    if (cur) {
      d->colRetired.emplace_back(d->presents, std::move(cur));
      changed = true;
    }
  d->colTargets = std::move(next);
  std::lock_guard lk(d->chosenMtx);
  d->gbufMinDraws = d->gbufPassDraws / 2;
  if (!changed && d->colChosen.size() == d->colTargets.size()) return;
  d->colChosen.clear();
  for (auto& t : d->colTargets)
    d->colChosen.push_back({t->src, t->format, t->extent, t->copy, t->mvRank >= 0, t->gbufIndex >= 0});
}

// REFRAKT_RECORD_TRIGGER: file exists and its first byte is not '0' (checked every >= 20 ms).
bool triggerActive(Dev* d, Clock::time_point now) {
  if (d->trigger.empty()) return true;
  if (now - d->lastTrig < std::chrono::milliseconds(20)) return d->trigOn;
  d->lastTrig = now;
  long n = -1;
  char c = 0;
  if (FILE* f = std::fopen(d->trigger.c_str(), "rb")) {
    n = long(std::fread(&c, 1, 1, f));
    std::fclose(f);
  }
  const bool on = triggerOn(&c, n);
  if (on && !d->trigOn) {
    ++d->clip;
    refrakt::log(Level::Info, "recorder: trigger on, clip %d", d->clip);
  } else if (!on && d->trigOn) {
    refrakt::log(Level::Info, "recorder: trigger off (clip %d, %d frames so far, %llu dropped)", d->clip, d->recCount,
                 (unsigned long long)d->gate.dropped);
  }
  d->trigOn = on;
  return on;
}

// A free staging slot of at least `need` bytes (created / grown on demand), or -1.
int takeSlot(Dev* d, VkDeviceSize need) {
  const auto& v = d->vk();
  for (uint32_t i = 0; i < d->ringSize; ++i) {
    RecSlot& s = *d->ring[i];
    if (s.busy) continue;
    if (!s.cmd) {
      VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      ai.commandPool = d->pool;
      ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      ai.commandBufferCount = 1;
      VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
      if (v.AllocateCommandBuffers(d->device, &ai, &s.cmd) != VK_SUCCESS ||
          (d->dd->setLoaderData && d->dd->setLoaderData(d->device, s.cmd) != VK_SUCCESS) ||
          v.CreateFence(d->device, &fci, nullptr, &s.fence) != VK_SUCCESS)
        return -2;
    }
    if (s.buf.size < need) {
      freeBuffer(d, s.buf);
      if (!makeBuffer(d, s.buf, need, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) return -2;
    }
    return int(i);
  }
  return -1;
}

uint32_t freeSlots(Dev* d) {
  uint32_t n = 0;
  for (auto& s : d->ring)
    if (!s->busy) ++n;
  return n;
}

// ---------------------------------------------------------------- present

const VkPresentInfoKHR* present(Dev* d, VkQueue queue, uint32_t family, const VkPresentInfoKHR* info) {
  std::lock_guard lk(d->pm);
  ++d->presents;
  const auto now = Clock::now();
  // retire old targets
  while (!d->retired.empty() && d->presents - d->retired.front().first > kRetireAfter) {
    freeTarget(d, *d->retired.front().second);
    d->retired.pop_front();
  }
  while (!d->colRetired.empty() && d->presents - d->colRetired.front().first > kRetireAfter) {
    freeColTarget(d, *d->colRetired.front().second);
    d->colRetired.pop_front();
  }
  std::unordered_map<VkImage, FrameStat> frame;
  std::unordered_map<VkImage, MvUse> colFrame;
  GbufPass gbufFrame;
  {
    std::lock_guard f(d->fm);
    frame.swap(d->frame);
    if (d->colOn.load(std::memory_order_relaxed)) {
      colFrame.swap(d->colFrame);
      std::swap(gbufFrame, d->gbufFrame);
      d->colCopiesNow.clear();
      d->colCopiesNow.swap(d->colCopiesFrame);
    }
  }
  if (!info->swapchainCount) return info;
  SwapInfo sc;
  VkImage scImage = VK_NULL_HANDLE;
  {
    std::shared_lock l(d->m);
    auto it = d->swapchains.find(info->pSwapchains[0]);
    if (it == d->swapchains.end()) return info;
    sc = it->second;
  }
  if (info->pImageIndices[0] < sc.images.size()) scImage = sc.images[info->pImageIndices[0]];
  if (family >= d->dd->families.size() || !(d->dd->families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) return info;
  if (!setupGpu(d, family)) return info;

  pickTarget(d, sc, frame);
  if (d->colOn.load(std::memory_order_relaxed)) {
    try {
      updateColTargets(d, sc, colFrame, gbufFrame);
    } catch (...) {
      colFail(d, "exception while choosing targets");
    }
    for (auto& t : d->colTargets)  // G-buffer providers: copies of this frame exist
      if (t && t->gbufIndex >= 0)
        if (auto it = d->colCopiesNow.find(t->copy); it != d->colCopiesNow.end() && it->second) d->gbufCopiedAt = d->presents;
  }
  if (!d->target) {
    d->gate.broken();
    return info;
  }
  const uint64_t copies = d->copiesSubmitted.load(std::memory_order_acquire);
  if (copies == d->lastCopies) {  // no new depth this frame
    d->gate.broken();
    return info;
  }
  const uint64_t depthCopies = copies - d->lastCopies;
  d->lastCopies = copies;
  std::array<float, 16> frameCam{};
  bool frameCamOk = false;
  float frameJit[2] = {0, 0};
  if (d->jitOn) {
    std::lock_guard lk(d->fm);
    if (d->jitFrameOk) {
      frameJit[0] = d->jitFrame[0];
      frameJit[1] = d->jitFrame[1];
    }
    d->jitFrameOk = false;
  }
  if (d->camOn) {
    {
      std::lock_guard lk(d->fm);
      frameCamOk = d->camFrameOk;
      frameCam = d->camFrame;
      d->camFrameOk = false;
    }
    // A jitter the game / a mod puts into its own projection (jitter_logic.h): watched on every
    // frame with a camera; while detected, the camera handed to engine-reproject is unjittered
    // and the game's offset becomes this frame's jitter (FrameContext::jitter for DLSS / accumulate).
    {
      double off[2] = {0, 0};
      float offPx[2] = {0, 0};
      const bool offOk = frameCamOk && projOffCentreNdc(frameCam, off);
      if (offOk) {
        VkExtent2D ze{};
        {
          std::lock_guard lk(d->chosenMtx);
          ze = d->chosen.extent;
        }
        offCentreToPx(off, double(std::max(ze.width, 1u)), double(std::max(ze.height, 1u)), offPx);
      }
      d->gameJit.feed(offOk, offPx[0], offPx[1]);
      const bool gj = d->gameJit.detected();
      if (d->debug && d->presents % 60 == 0)
        refrakt::log(Level::Info, "engine camera: projection off-centre %s (%.4f, %.4f) px, game jitter %s",
                     offOk ? "" : "(no camera)", offPx[0], offPx[1], gj ? "detected" : "no");
      if (gj != d->gameJitOn.exchange(gj))
        refrakt::log(Level::Info, gj ? "injector: the game jitters its projection itself (%u positions, now %.3f, %.3f px):"
                                       " no refrakt jitter; its jitter is passed to temporal effects"
                                     : "injector: the game's own projection jitter stopped (%u, %.3f, %.3f)",
                     d->gameJit.phases(), offPx[0], offPx[1]);
      if (gj && offOk) {
        frameCam = stripOffCentre(frameCam, off);
        frameJit[0] += offPx[0];  // + a refrakt jitter still in flight from before the detection
        frameJit[1] += offPx[1];
      }
    }
    if (d->presents % 15 == 0) {
      static const char* engToggleFile = std::getenv("REFRAKT_ENGINE_MOTION_TOGGLE");
      if (engToggleFile && *engToggleFile) {
        char c = '1';
        if (FILE* f = std::fopen(engToggleFile, "rb")) {
          if (std::fread(&c, 1, 1, f) != 1) c = '1';
          std::fclose(f);
        }
        if (d->engToggle.exchange(c != '0') != (c != '0'))
          refrakt::log(Level::Info, "injector: engine-reproject motion %s (toggle file)", c != '0' ? "on" : "off");
      }
    }
    if (d->jitOn) {
      const JitterSettings& js = jitterSettings();
      if (!js.toggleFile.empty() && d->presents % 15 == 0) {
        char c = '1';
        if (FILE* f = std::fopen(js.toggleFile.c_str(), "rb")) {
          if (std::fread(&c, 1, 1, f) != 1) c = '1';
          std::fclose(f);
        }
        if (d->jitToggle != (c != '0'))
          refrakt::log(Level::Info, "injector: engine_jitter %s (toggle file)", c != '0' ? "on" : "off");
        d->jitToggle = c != '0';
      }
      // jitter only while the camera is found (engine-reproject can remove it), a temporal effect
      // wants it (auto) and the game does not jitter itself (jitter_logic.h jitterGate)
      JitterGateIn g;
      g.mode = js.mode;
      g.temporalConsumer = d->temporalChain.load(std::memory_order_relaxed);
      g.gameJitter = d->gameJitOn.load(std::memory_order_relaxed);
      g.cameraFound = frameCamOk;
      g.toggle = d->jitToggle;
      const char* why = nullptr;
      const bool act = jitterGate(g, &why);
      // the camera drops out for single frames: log only reasons that are not "waiting"
      if (why != d->jitWhyLogged && (act || std::strncmp(why, "waiting", 7) != 0)) {
        refrakt::log(Level::Info, "injector: engine jitter %s", why);
        d->jitWhyLogged = why;
      }
      if (!act && d->jitActive.load(std::memory_order_relaxed)) {
        std::lock_guard lk(d->chosenMtx);
        d->jitLastOk = false;  // later depth copies are unjittered again
      }
      d->jitActive.store(act, std::memory_order_relaxed);
      d->jitPhase.fetch_add(1, std::memory_order_relaxed);
    }
    {
      // phases handed to temporal effects: the game's own sequence while it jitters, else ours
      // (DLAA / native-res accumulate: scale 1 -> 8; engine_jitter_phases overrides)
      const JitterSettings& js = jitterSettings();
      const bool gj = d->gameJitOn.load(std::memory_order_relaxed);
      const uint32_t ph = gj ? std::max(d->gameJit.phases(), 2u) : js.phasesSet ? js.phases : jitterPhasesForScale(1.0);
      d->jitPhasesNow.store(ph, std::memory_order_relaxed);
      if (d->presents % 30 == 0) {
        char b[192];
        if (gj) std::snprintf(b, sizeof b, "game (its own projection jitter, ~%u positions; refrakt injects none)", ph);
        else if (d->jitActive.load(std::memory_order_relaxed))
          std::snprintf(b, sizeof b, "refrakt (viewport shift, Halton 2,3, %u phases)", ph);
        else
          std::snprintf(b, sizeof b, "none%s%s", d->jitOn && d->jitWhyLogged ? ": refrakt jitter " : "",
                        d->jitOn && d->jitWhyLogged ? d->jitWhyLogged : "");
        std::lock_guard lk(d->jitStatusM);
        d->jitStatus = b;
      }
    }
    d->camFramesN.fetch_add(1, std::memory_order_relaxed);
    if (frameCamOk) d->camFoundN.fetch_add(1, std::memory_order_relaxed);
    d->camCpuUs.push_back(float(d->camNs.exchange(0, std::memory_order_relaxed)) * 1e-3f);
    if (now - d->camLastLog > std::chrono::seconds(d->debug ? 2 : 10)) {
      const uint64_t fr = d->camFramesN.exchange(0), fo = d->camFoundN.exchange(0);
      const uint64_t sc = d->camScansN.exchange(0), hi = d->camHitsN.exchange(0), ma = d->camMatsN.exchange(0);
      size_t nb = 0, nm = 0, nva = 0;
      {
        std::shared_lock lk(d->camM);
        nb = d->camBufs.size(), nm = d->camMems.size(), nva = d->camVa.size();
      }
      auto pct = [](std::vector<float>& v, double q) -> float {
        if (v.empty()) return 0.0f;
        const size_t k = std::min(v.size() - 1, size_t(q * double(v.size() - 1) + 0.5));
        std::nth_element(v.begin(), v.begin() + ptrdiff_t(k), v.end());
        return v[k];
      };
      const float c50 = pct(d->camCpuUs, 0.5), c99 = pct(d->camCpuUs, 0.99);
      const float g50 = pct(d->engGpuMs, 0.5), g99 = pct(d->engGpuMs, 0.99);
      const size_t ng = d->engGpuMs.size();
      d->camCpuUs.clear();
      d->engGpuMs.clear();
      if (d->jitOn)
        refrakt::log(Level::Info,
                     "engine jitter: %s, %u phases, jittered draws %llu of %llu eligible (no depth-test state %llu), "
                     "this frame (%.3f, %.3f) px",
                     d->jitActive.load() ? "active" : "inactive", d->jitPhasesNow.load(),
                     (unsigned long long)d->jitDrawsN.exchange(0), (unsigned long long)d->jitEligibleN.exchange(0),
                     (unsigned long long)d->jitNoDepthStateN.exchange(0), frameJit[0], frameJit[1]);
      refrakt::log(Level::Info,
                   "engine camera: found in %llu/%llu frames (scans %llu, constant reads %llu, matrices %llu, staged reads %llu; "
                   "%zu buffers, %zu mapped, %zu addresses; search CPU/frame median %.1f us p99 %.1f us; "
                   "engine_motion GPU median %.3f ms p99 %.3f ms over %zu frames at %ux%u)%s",
                   (unsigned long long)fo, (unsigned long long)fr, (unsigned long long)sc, (unsigned long long)hi,
                   (unsigned long long)ma, (unsigned long long)d->camStagedN.exchange(0), nb, nm, nva, c50, c99, g50, g99, ng, d->engExt.width, d->engExt.height,
                   frameCamOk ? "" : "; none this frame");
      if (frameCamOk && d->debug) {
        const float* m = frameCam.data();
        refrakt::log(Level::Info, "engine camera: r0 %.4f %.4f %.4f %.2f | r1 %.4f %.4f %.4f %.2f | "
                     "r2 %.6f %.6f %.6f %.4f | r3 %.4f %.4f %.4f %.2f",
                     m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13], m[14],
                     m[15]);
      }
      d->camLastLog = now;
    }
  }

  const auto& v = d->vk();
  Slot& s = d->slots[d->slotIdx];
  if (s.submitted) {
    VkResult r = v.WaitForFences(d->device, 1, &s.fence, VK_TRUE, 50'000'000ull);
    if (r != VK_SUCCESS) {  // GPU behind: skip this frame's resolve
      d->gate.broken();
      return info;
    }
    s.submitted = false;
    if (s.probeRecorded) {
      readProbe(d, s);
      s.probeRecorded = false;
    }
  }
  v.ResetFences(d->device, 1, &s.fence);
  d->slotIdx = (d->slotIdx + 1) % kSlots;
  Target& t = *d->target;

  if (s.setGen != t.gen) {
    const VkDescriptorImageInfo src{d->sampler, t.copy.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo raw{VK_NULL_HANDLE, t.raw.view, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo inv{VK_NULL_HANDLE, t.inv.view, VK_IMAGE_LAYOUT_GENERAL};
    writeSets(d, s.resolveSet, {src, raw, inv},
              {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
              nullptr);
    s.setGen = t.gen;
  }

  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  v.ResetCommandBuffer(s.cmd, 0);
  v.BeginCommandBuffer(s.cmd, &bi);
  const VkPipelineStageFlags CS = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ALL = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  if (!t.outInit) {
    for (VkImage im : {t.raw.image, t.inv.image})
      imgBarrier(v, s.cmd, im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, ALL, 0, CS,
                 VK_ACCESS_SHADER_WRITE_BIT);
    t.outInit = true;
  }
  if (d->camOn && t.rawPrev.image) {
    // last frame's raw z -> rawPrev (engine-reproject motion compares against it)
    if (!t.rawPrevInit) {
      imgBarrier(v, s.cmd, t.rawPrev.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, ALL, 0,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
      t.rawPrevInit = true;
    }
    const bool consecutive = t.resolves > 0 && d->presents - t.camPresent == 1;
    if (t.resolves > 0) {
      memBarrier(v, s.cmd, ALL, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
      VkImageCopy r{};
      r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      r.dstSubresource = r.srcSubresource;
      r.extent = {t.extent.width, t.extent.height, 1};
      v.CmdCopyImage(s.cmd, t.raw.image, VK_IMAGE_LAYOUT_GENERAL, t.rawPrev.image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    }
    t.camPrev = t.camCur;
    t.camPrevOk = t.camCurOk && consecutive;
    t.camCur = frameCam;
    t.camCurOk = frameCamOk;
    t.jitPrev[0] = t.jitCur[0];
    t.jitPrev[1] = t.jitCur[1];
    t.jitCur[0] = frameJit[0];
    t.jitCur[1] = frameJit[1];
    t.camPresent = d->presents;
    ++t.resolves;
  }
  // the game's copy (transfer, earlier submission) and last frame's readers of raw/inv
  memBarrier(v, s.cmd, ALL, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT, CS,
             VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  // the draws' viewport (render scale / TSR view rect in a padded target), else the renderArea
  // (REFRAKT_INJ_AREA=render: the renderArea only, the pre-2026-12-13 behaviour, for A/B checks)
  static const bool areaRender = [] {
    const char* e = std::getenv("REFRAKT_INJ_AREA");
    return e && std::strcmp(e, "render") == 0;
  }();
  const VkRect2D area = resolveArea(d->chosenStat.maxArea, d->chosenStat.haveView && !areaRender,
                                    d->chosenStat.maxView, t.extent);
  ResolvePC pc{};
  pc.outSize[0] = int32_t(t.extent.width);
  pc.outSize[1] = int32_t(t.extent.height);
  pc.areaOffset[0] = area.offset.x;
  pc.areaOffset[1] = area.offset.y;
  pc.areaSize[0] = int32_t(area.extent.width);
  pc.areaSize[1] = int32_t(area.extent.height);
  pc.samples = int32_t(t.samples);
  pc.reversed = d->reversed ? 1 : 0;
  pc.scale = d->scale;
  const bool flip = depthFlipY(d->flipMode, d->zink, d->chosenStat.vpPos, d->chosenStat.vpNeg);
  pc.flipY = flip ? 1 : 0;
  t.invScale = pc.scale;
  t.invReversed = pc.reversed != 0;
  t.invFlipped = flip;
  if (!d->flipLogged || flip != d->flipLast) {
    if (d->zink || d->flipMode >= 0)
      refrakt::log(Level::Info, "injector: main depth %s (%s; main pass draws with viewport height +%u / -%u)",
                   flip ? "is bottom-up, flipped" : "is upright", d->zink ? "OpenGL on Zink" : "REFRAKT_INJ_FLIP_Y",
                   d->chosenStat.vpPos, d->chosenStat.vpNeg);
    d->flipLogged = true;
    d->flipLast = flip;
  }
  v.CmdBindPipeline(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, t.samples > 1 ? d->resolveMS : d->resolveSS);
  v.CmdBindDescriptorSets(s.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->resolvePl, 0, 1, &s.resolveSet, 0, nullptr);
  v.CmdPushConstants(s.cmd, d->resolvePl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
  v.CmdDispatch(s.cmd, (t.extent.width + 7) / 8, (t.extent.height + 7) / 8, 1);
  if (now - d->lastProbe > std::chrono::milliseconds(500)) {
    recordProbe(d, s.cmd, s.probeSet, s.probe, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL);
    s.probeRecorded = true;
    d->lastProbe = now;
  }
  memBarrier(v, s.cmd, CS, VK_ACCESS_SHADER_WRITE_BIT, ALL, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
  v.EndCommandBuffer(s.cmd);

  // recorder: presented colour of this frame + raw z (+ MV / G-buffer targets)
  bool rec = false;
  RecJob job;
  RecSlot* rs = nullptr;
  if (!d->recRoot.empty() && scImage && !(sc.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true))
      refrakt::log(Level::Warn, "recorder: swapchain has no TRANSFER_SRC usage (0x%x); nothing recorded", sc.usage);
  }
  const bool recOk = !d->recRoot.empty() && scImage && (sc.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
                     colorBytes(sc.format) && d->recCount < d->recMax && (d->rz.decided() || d->debug) &&
                     triggerActive(d, now);
  if (!recOk) d->gate.broken();
  const bool due = d->recEvery <= 0 || now - d->lastRec >= std::chrono::duration<double>(d->recEvery);
  if (recOk && d->gate.decide(due, freeSlots(d))) {
    // parts: colour, depth, then every target copied this frame
    auto align = [](VkDeviceSize x) { return (x + 255) & ~VkDeviceSize(255); };
    const VkDeviceSize cs = VkDeviceSize(sc.extent.width) * sc.extent.height * colorBytes(sc.format);
    const VkDeviceSize ds = VkDeviceSize(t.extent.width) * t.extent.height * 4;
    job.parts.push_back({"color", 0, cs});
    job.parts.push_back({"depth", align(cs), ds});
    VkDeviceSize need = align(cs) + ds;
    // HUD-free frame: the validated pre-UI snapshot of this present (same format as the swapchain)
    VkImage preImg = VK_NULL_HANDLE;
    int preK = -1;
    if (d->preOn) {
      std::lock_guard lk(d->preM);
      if (d->preFrame.use && d->preFrame.slot >= 0 && d->preFmt == sc.format &&
          d->preExt.width == sc.extent.width && d->preExt.height == sc.extent.height) {
        preImg = d->preTargets[d->preFrame.slot];
        preK = d->preFrame.k;
      }
    }
    uint32_t prePart = 0;
    if (preImg) {
      need = align(need);
      job.parts.push_back({"preui", need, cs});
      prePart = uint32_t(job.parts.size() - 1);
      need += cs;
    }
    std::vector<std::pair<const ColTarget*, uint32_t>> tgts;  // target, part index
    for (auto& ct : d->colTargets) {
      auto it = d->colCopiesNow.find(ct->copy);
      const uint32_t tb = rawTexelBytes(ct->format);
      if (it == d->colCopiesNow.end() || !it->second || !tb) continue;  // not copied this frame: never stale data
      char tag[16];
      if (ct->mvRank >= 0) std::snprintf(tag, sizeof tag, "mv%d", ct->mvRank);
      else std::snprintf(tag, sizeof tag, "gbuf%d", ct->gbufIndex);
      const VkDeviceSize sz = VkDeviceSize(ct->extent.width) * ct->extent.height * tb;
      need = align(need);
      job.parts.push_back({tag, need, sz});
      tgts.push_back({ct.get(), uint32_t(job.parts.size() - 1)});
      need += sz;
      RecTarget rt;
      rt.file = recordFileName(d->recCount, tag);
      rt.w = ct->extent.width;
      rt.h = ct->extent.height;
      rt.format = int(ct->format);
      rt.score = ct->score;
      rt.reasons = ct->reasons;
      rt.id = ct->serial;
      rt.copies = it->second;
      if (ct->mvRank >= 0) {
        rt.kind = "mv";
        rt.index = ct->mvRank;
        job.meta.targets.push_back(rt);
      }
      if (ct->gbufIndex >= 0) {
        rt.kind = "gbuf";
        rt.index = ct->gbufIndex;
        job.meta.targets.push_back(rt);
      }
    }
    const int si0 = takeSlot(d, need);
    if (si0 == -2) {
      refrakt::log(Level::Warn, "recorder: staging allocation failed (%llu B); recorder off",
                   (unsigned long long)need);
      d->recRoot.clear();
    } else if (si0 < 0) {
      ++d->gate.dropped;
      d->gate.broken();
    }
    if (si0 >= 0 && ensureSession(d, sc)) {
      rec = true;
      job.slot = uint32_t(si0);
      rs = d->ring[job.slot].get();
      RecordMeta& m = job.meta;
      m.frame = d->recCount++;
      m.t = std::chrono::duration<double>(now - d->t0).count();
      m.present = d->presents;
      m.clip = d->clip;
      m.dropped = d->gate.dropped;
      m.depthCopies = depthCopies;
      m.colorspace = int(sc.colorSpace);
      m.cw = sc.extent.width;
      m.ch = sc.extent.height;
      m.colorFormat = int(sc.format);
      m.dw = t.extent.width;
      m.dh = t.extent.height;
      m.srcDepthFormat = int(t.format);
      m.samples = t.samples;
      m.renderW = area.extent.width;
      m.renderH = area.extent.height;
      m.draws = d->chosenStat.draws;
      m.reversedGuess = d->reversed ? 1 : 0;
      m.preUiK = preImg ? preK : -1;
      if (frameCamOk) {
        m.hasViewProj = true;
        std::memcpy(m.viewProj, frameCam.data(), sizeof m.viewProj);
      }
      d->lastRec = now;

      v.ResetCommandBuffer(rs->cmd, 0);
      v.BeginCommandBuffer(rs->cmd, &bi);
      // the game's target copies (earlier submissions) -> our reads
      memBarrier(v, rs->cmd, ALL, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_ACCESS_TRANSFER_READ_BIT);
      imgBarrier(v, rs->cmd, scImage, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ALL,
                 VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
      VkBufferImageCopy r{};
      r.bufferOffset = job.parts[0].off;
      r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      r.imageExtent = {sc.extent.width, sc.extent.height, 1};
      v.CmdCopyImageToBuffer(rs->cmd, scImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rs->buf.buf, 1, &r);
      r.bufferOffset = job.parts[1].off;
      r.imageExtent = {t.extent.width, t.extent.height, 1};
      v.CmdCopyImageToBuffer(rs->cmd, t.raw.image, VK_IMAGE_LAYOUT_GENERAL, rs->buf.buf, 1, &r);
      if (preImg) {
        r.bufferOffset = job.parts[prePart].off;
        r.imageExtent = {sc.extent.width, sc.extent.height, 1};
        v.CmdCopyImageToBuffer(rs->cmd, preImg, VK_IMAGE_LAYOUT_GENERAL, rs->buf.buf, 1, &r);
      }
      for (auto& [ct, pi] : tgts) {
        r.bufferOffset = job.parts[pi].off;
        r.imageExtent = {ct->extent.width, ct->extent.height, 1};
        v.CmdCopyImageToBuffer(rs->cmd, ct->copy, VK_IMAGE_LAYOUT_GENERAL, rs->buf.buf, 1, &r);
      }
      imgBarrier(v, rs->cmd, scImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT, ALL, VK_ACCESS_MEMORY_READ_BIT);
      memBarrier(v, rs->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                 VK_ACCESS_HOST_READ_BIT);
      v.EndCommandBuffer(rs->cmd);
    }
  }
  if (d->gate.dropped != d->droppedLogged && now - d->lastDropLog > std::chrono::seconds(5)) {
    refrakt::log(Level::Info, "recorder: %llu frames dropped so far (writer behind; ring %u, burst %u)",
                 (unsigned long long)d->gate.dropped, d->ringSize, d->gate.burst);
    d->droppedLogged = d->gate.dropped;
    d->lastDropLog = now;
  }

  thread_local std::vector<VkPipelineStageFlags> stages;
  stages.assign(info->waitSemaphoreCount, ALL);
  VkSubmitInfo si[2]{};
  si[0] = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si[0].waitSemaphoreCount = info->waitSemaphoreCount;
  si[0].pWaitSemaphores = info->pWaitSemaphores;
  si[0].pWaitDstStageMask = stages.data();
  si[0].commandBufferCount = 1;
  si[0].pCommandBuffers = &s.cmd;
  if (rec) {
    si[1] = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si[1].commandBufferCount = 1;
    si[1].pCommandBuffers = &rs->cmd;
    si[1].signalSemaphoreCount = 1;
    si[1].pSignalSemaphores = &s.sem;
  } else {
    si[0].signalSemaphoreCount = 1;
    si[0].pSignalSemaphores = &s.sem;
  }
  if (v.QueueSubmit(queue, 1, &si[0], rec ? VK_NULL_HANDLE : s.fence) != VK_SUCCESS) {
    refrakt::log(Level::Error, "injector: resolve submit failed; engine depth disabled");
    d->gpuFailed = true;
    d->target.reset();  // leaked on purpose: the device is in trouble
    return info;
  }
  if (rec) {
    v.ResetFences(d->device, 1, &rs->fence);
    // the slot fence covers both: signal it with the second submit
    VkSubmitInfo tail{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    if (v.QueueSubmit(queue, 1, &si[1], s.fence) != VK_SUCCESS ||
        v.QueueSubmit(queue, 1, &tail, rs->fence) != VK_SUCCESS) {
      refrakt::log(Level::Error, "injector: recorder submit failed; recorder off");
      d->recRoot.clear();
      // si[1] may not have run: the present must not wait on a semaphore nobody signals
      s.submitted = false;
      // the app's semaphores were consumed by the first submit: present without waits
      // (the queue orders it after that submit anyway)
      thread_local VkPresentInfoKHR bare;
      bare = *info;
      bare.waitSemaphoreCount = 0;
      bare.pWaitSemaphores = nullptr;
      return &bare;
    }
    rs->busy = true;
    {
      std::lock_guard w(d->wm);
      d->jobs.push_back(job);
    }
    d->wcv.notify_one();
  }
  s.submitted = true;
  t.resolved = true;
  d->lastResolvePresent = d->presents;

  thread_local VkPresentInfoKHR out;
  out = *info;
  out.waitSemaphoreCount = 1;
  out.pWaitSemaphores = &s.sem;
  return &out;
}

}  // namespace

// ---------------------------------------------------------------- public

// Engine profile: engine from names (REFRAKT_ENGINE overrides), built-in + user rules,
// shader dump / replacement dirs, the draw trace.
// Which engine (process / app / engine names, REFRAKT_ENGINE): needed by the pre-UI profile and the
// G-buffer providers (the latter also with REFRAKT_PREUI=0).
void engineDetect(Dev* d) {
  std::string cmd0;
  if (FILE* f = std::fopen("/proc/self/cmdline", "rb")) {
    char buf[1024] = {};
    const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
    std::fclose(f);
    cmd0.assign(buf, strnlen(buf, n));
  }
  const InstanceData* inst = d->dd->inst;
  eng::EngineHints h;
  h.process = procName();
  h.appName = inst ? std::string_view(inst->appName) : std::string_view();
  h.engineName = inst ? std::string_view(inst->engineName) : std::string_view();
  h.exePath = cmd0;
  d->engine = eng::detectEngine(h);
  const char* forced = std::getenv("REFRAKT_ENGINE");
  if (forced && *forced) d->engine = eng::engineFromName(forced);  // "none" -> Unknown
}

void engineProfileInit(Dev* d) {
  engineDetect(d);
  const char* forced = std::getenv("REFRAKT_ENGINE");
  const InstanceData* inst = d->dd->inst;
  d->rules = eng::builtinRules();
  std::string rulesPath;
  if (const char* e = std::getenv("REFRAKT_ENGINE_RULES"); e && *e) rulesPath = e;
  else rulesPath = (std::filesystem::path(refrakt::defaultConfigPath()).parent_path() / "engine_rules.txt").string();
  if (FILE* f = std::fopen(rulesPath.c_str(), "rb")) {
    std::string text;
    char buf[4096];
    for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) text.append(buf, n);
    std::fclose(f);
    int bad = 0;
    std::vector<eng::ShaderRule> user = eng::parseRules(text, &bad);
    refrakt::log(bad ? Level::Warn : Level::Info, "engine profile: %zu user rules from %s (%d bad lines skipped)",
                 user.size(), rulesPath.c_str(), bad);
    d->rules.insert(d->rules.end(), user.begin(), user.end());
  }
  d->uiRule = std::any_of(d->rules.begin(), d->rules.end(), [&](const eng::ShaderRule& r) {
    return eng::has(r.role, eng::Role::UiStart) && r.engine == d->engine && d->engine != eng::Engine::Unknown;
  });
  d->postAfterSmall = d->engine == eng::Engine::Source;
  if (const char* e = std::getenv("REFRAKT_PREUI_POST_RULE"); e && (*e == '0' || *e == '1')) d->postAfterSmall = *e == '1';
  if (const char* e = std::getenv("REFRAKT_PREUI_HARD"); e && *e == '1') d->preHardMask = true;
  d->blitEnd = d->engine == eng::Engine::Source || d->engine == eng::Engine::Unreal;
  if (d->postAfterSmall || d->uiRule) d->preTrack.setGoodMax(PreUiTracker::kGoodMaxProfile);
  // UE: the first Slate draw into the backbuffer is the game viewport composite (it copies the
  // tonemapped scene in), so the snapshot goes right after it: k 1, never later
  // Large translucent UMG overlays (Palworld's frost vignette: 77 % of pixels) are UI too; with a
  // recognised UI start and the hard mask they stay the game's own pixels, so only near-full-screen
  // menus (97-99 %) are rejected.
  if (d->engine == eng::Engine::Unreal && d->uiRule) {
    d->preTrack.setMaxK(1);
    d->preTrack.setMinK(1);
    d->preTrack.setGoodMax(0.9);
  }
  if (const double m = envNum("REFRAKT_PREUI_MAX_K", -1.0); m >= 0.0) d->preTrack.setMaxK(int(m));
  if (const double m = envNum("REFRAKT_PREUI_MIN_K", -1.0); m >= 0.0) d->preTrack.setMinK(int(m));
  if (const double g = envNum("REFRAKT_PREUI_GOOD_MAX", -1.0); g > 0.0 && g < 1.0) d->preTrack.setGoodMax(g);
  if (const char* e = std::getenv("REFRAKT_PREUI_BLIT_END"); e && (*e == '0' || *e == '1')) d->blitEnd = *e == '1';
  if (const char* e = std::getenv("REFRAKT_SHADER_DUMP"); e && *e) {
    d->shaderDump = e;
    std::error_code ec;
    std::filesystem::create_directories(d->shaderDump, ec);
  }
  if (const char* e = std::getenv("REFRAKT_SHADER_REPLACE"); e && *e) d->shaderReplace = e;
  if (const char* e = std::getenv("REFRAKT_ENGINE_TRACE"); e && *e) {
    // "%p" -> process id: launchers / helper processes (EpicWebHelper, Steam overlay) load the layer too
    std::string path = e;
    if (auto at = path.find("%p"); at != std::string::npos) path.replace(at, 2, std::to_string(::getpid()));
    d->trace = std::fopen(path.c_str(), "a");  // append: a second process must not truncate the first's
    d->traceAt = uint64_t(std::max(0.0, envNum("REFRAKT_ENGINE_TRACE_AT", 600.0)));
    d->traceFrames = uint64_t(std::clamp(envNum("REFRAKT_ENGINE_TRACE_FRAMES", 2.0), 1.0, 64.0));
    d->traceEvery = uint64_t(std::max(0.0, envNum("REFRAKT_ENGINE_TRACE_EVERY", 0.0)));
  }
  size_t mine = 0;
  for (const eng::ShaderRule& r : d->rules) mine += r.engine == d->engine || r.engine == eng::Engine::Unknown;
  refrakt::log(Level::Info, "engine profile: %s%s (process '%s', app '%s', engine '%s'); %zu rules apply%s%s%s",
               eng::engineName(d->engine), forced && *forced ? " (REFRAKT_ENGINE)" : "", procName(),
               inst ? inst->appName.c_str() : "", inst ? inst->engineName.c_str() : "", mine,
               d->shaderDump.empty() ? "" : ", dumping shaders", d->shaderReplace.empty() ? "" : ", shader replacement on",
               d->trace ? ", draw trace on" : "");
  if (d->postAfterSmall)
    refrakt::log(Level::Info, "engine profile: post composite = first UI-image draw after downscaled (bloom) draws");
}

void onDeviceCreated(DeviceData* dd) {
  auto d = std::make_unique<Dev>();
  d->dd = dd;
  d->device = dd->device;
#define INJ_LOAD(n) d->n = reinterpret_cast<PFN_vk##n>(dd->gdpa(dd->device, "vk" #n));
  INJ_FUNCS(INJ_LOAD)
  CAM_FUNCS(INJ_LOAD)
  JIT_FUNCS(INJ_LOAD)
  PRE_FUNCS(INJ_LOAD)
#undef INJ_LOAD
  d->preOn = preUiEnv() && d->CmdBeginRendering && d->CmdEndRendering && d->CreateGraphicsPipelines &&
             d->CmdBindPipeline && d->CmdSetDepthTestEnable;
  if (d->preOn) refrakt::log(Level::Info, "injector: pre-UI colour grab on (effects under the HUD; REFRAKT_PREUI=0 off)");
  d->preForceK = int(envNum("REFRAKT_PREUI_K", -1.0));
  if (d->preOn) engineProfileInit(d.get());
  else engineDetect(d.get());
  d->camOn = camEnabled();
  d->zink = dd->inst && isZinkEngine(dd->inst->engineName.c_str());
  if (const char* e = std::getenv("REFRAKT_INJ_FLIP_Y"); e && (*e == '0' || *e == '1')) d->flipMode = *e - '0';
  if (d->zink) refrakt::log(Level::Info, "injector: OpenGL on Zink (depth of GL framebuffer objects is flipped upright)");
  if (const char* f = std::getenv("REFRAKT_CAMERA_DUMP"); f && *f && d->camOn) d->camDump = std::fopen(f, "wb");
  if (d->camOn) refrakt::log(Level::Info, "injector: engine camera search on (vertex constants of the main depth pass)");
  d->jitOn = jitterEnabled() && d->CmdSetViewport;
  if (d->jitOn)
    refrakt::log(Level::Info, "injector: engine_jitter %s: the game's 3D view gets a sub-pixel viewport jitter%s, "
                 "removed by engine-reproject; never over a jitter the game has itself; single player only",
                 jitterSettings().mode == JitterMode::On ? "on" : "auto",
                 jitterSettings().mode == JitterMode::On ? "" : " while a temporal effect (dlss_dlaa, accumulate) runs");
  if (const char* r = std::getenv("REFRAKT_RECORD"); r && *r) {
    d->recRoot = r;
    d->recEvery = std::max(0.0, envNum("REFRAKT_RECORD_EVERY", 2.0));  // 0 = every frame
    d->recMax = int(envNum("REFRAKT_RECORD_MAX", 100000));
    d->gate.burst = uint32_t(std::clamp(envNum("REFRAKT_RECORD_BURST", d->recEvery <= 0 ? 2.0 : 1.0), 1.0, 16.0));
    d->ringSize = uint32_t(std::clamp(envNum("REFRAKT_RECORD_RING", 2.0 * d->gate.burst), double(d->gate.burst), 32.0));
    d->ringSize = std::max(d->ringSize, 2u);
    for (uint32_t i = 0; i < d->ringSize; ++i) d->ring.push_back(std::make_unique<RecSlot>());  // never reallocated (writer thread)
    if (const char* t = std::getenv("REFRAKT_RECORD_TRIGGER"); t && *t) d->trigger = t;
    auto flag = [](const char* n) {
      const char* e = std::getenv(n);
      return e && *e && std::strcmp(e, "0") != 0;
    };
    d->mvOn = flag("REFRAKT_RECORD_MV");
    d->gbufOn = flag("REFRAKT_RECORD_GBUFFER");
    d->colOn = d->mvOn || d->gbufOn;
    d->mvTracker = MvTracker(size_t(std::clamp(envNum("REFRAKT_RECORD_MV_TOP", 3.0), 1.0, 8.0)));
  }
  // G-buffer providers: Unreal (layout verified in Palworld); REDengine once its layout is known
  // (docs/engine-profiles.md). They need the G-buffer copies of the recorder's colour-target path.
  {
    const char* e = std::getenv("REFRAKT_GBUFFER");
    const bool forceOff = e && *e == '0', forceOn = e && *e == '1';
    int lay = d->engine == eng::Engine::Unreal ? 0 : d->engine == eng::Engine::RedEngine ? 1 : -1;
    if (lay == 1) {
      d->redNormalAtt = int(envNum("REFRAKT_GBUFFER_RED_N", double(kRedNormalAtt)));
      d->redMaterialAtt = int(envNum("REFRAKT_GBUFFER_RED_M", double(kRedMaterialAtt)));
      d->redBaseAtt = int(envNum("REFRAKT_GBUFFER_RED_C", double(kRedBaseAtt)));
      if (d->redNormalAtt < 0 && !forceOn) lay = -1;  // layout not identified yet
    }
    if (forceOff || (lay < 0 && !forceOn)) lay = -1;
    if (forceOn && lay < 0) lay = 0;
    d->gbufLayout = lay;
    d->gbufFov = float(std::clamp(envNum("REFRAKT_GBUFFER_FOV", 70.0), 20.0, 140.0));
    d->gbufAlpha = float(std::clamp(envNum("REFRAKT_GBUFFER_ALPHA", 0.75), 0.05, 1.0));
    if (lay >= 0) {
      d->gbufOn = true;
      d->colOn = true;
      refrakt::log(Level::Info, "injector: G-buffer providers on (%s layout; normals + material for SSR / AO / GI; "
                   "REFRAKT_GBUFFER=0 off)", lay == 0 ? "Unreal" : "REDengine");
    }
  }
  if (const char* g = std::getenv("REFRAKT_INJ_DEBUG")) d->debug = std::strcmp(g, "0") != 0;
  if (const char* x = std::getenv("REFRAKT_INJ_COPY_EXTEND")) d->copyExtend = std::strcmp(x, "0") != 0;
  if (const char* h = std::getenv("REFRAKT_HYBRID_LOG")) d->hybridLog = std::strcmp(h, "0") != 0;
  if (const char* h = std::getenv("REFRAKT_HYBRID_APPLY")) d->hybridApply = std::strcmp(h, "0") != 0;
  if (!d->recRoot.empty()) d->writer = std::thread(writerLoop, d.get());
  refrakt::log(Level::Info, "injector: depth capture on%s%s", d->recRoot.empty() ? "" : ", recording to ",
               d->recRoot.c_str());
  {
    std::lock_guard lk(g_devMtx);
    g_devs[dispatchKey(dd->device)] = std::move(d);
    g_devGen.fetch_add(1, std::memory_order_acq_rel);
  }
  std::call_once(g_providerOnce, [] {
    // Replaces the model-only "depth" factory process-wide; the model provider
    // lives on inside as the fallback (and calibration partner).
    refrakt::ProviderFactory model = refrakt::providerFactory("depth");
    refrakt::registerProvider("depth", [model] {
      return std::make_unique<EngineDepthProvider>(model ? model() : nullptr);
    });
    refrakt::setEngineBacked("depth", true);
    // engine-reproject motion: the optical flow provider lives on inside (dynamic pixels, and
    // whenever the camera is not found)
    if (camEnabled() && engineMotionSettings().mode > 0) {
      refrakt::ProviderFactory flow = refrakt::providerFactory("motion");
      refrakt::registerProvider("motion", [flow] {
        return std::make_unique<EngineMotionProvider>(flow ? flow() : nullptr);
      });
      refrakt::setEngineBacked("motion", true);
    }
    // engine G-buffer normals / material (absent for engines without a known layout: output() null)
    refrakt::registerProvider("normals", [] { return std::make_unique<EngineGbufProvider>(true); });
    refrakt::registerProvider("material", [] { return std::make_unique<EngineGbufProvider>(false); });
  });
}

void onDeviceDestroyed(DeviceData* dd) {
  std::unique_ptr<Dev> d;
  {
    std::lock_guard lk(g_devMtx);
    auto it = g_devs.find(dispatchKey(dd->device));
    if (it == g_devs.end()) return;
    d = std::move(it->second);
    g_devs.erase(it);
    g_devGen.fetch_add(1, std::memory_order_acq_rel);
  }
  d->stop = true;
  d->wcv.notify_all();
  if (d->writer.joinable()) d->writer.join();
  if (d->framesFile) std::fclose(d->framesFile);
  if (d->calibFile) std::fclose(d->calibFile);
  if (d->camDump) std::fclose(d->camDump);
  if (d->trace) std::fclose(d->trace);
  const auto& v = d->vk();
  if (d->target) freeTarget(d.get(), *d->target);
  freeImage(d.get(), d->engMotion);
  freeImage(d.get(), d->engConf);
  if (d->engPipe) v.DestroyPipeline(d->device, d->engPipe, nullptr);
  if (d->engQ) v.DestroyQueryPool(d->device, d->engQ, nullptr);
  if (d->engPl) v.DestroyPipelineLayout(d->device, d->engPl, nullptr);
  if (d->engPool) v.DestroyDescriptorPool(d->device, d->engPool, nullptr);
  if (d->engDsl) v.DestroyDescriptorSetLayout(d->device, d->engDsl, nullptr);
  for (auto& [p, t] : d->retired) freeTarget(d.get(), *t);
  for (Slot& s : d->slots) {
    if (s.fence) v.DestroyFence(d->device, s.fence, nullptr);
    if (s.sem) v.DestroySemaphore(d->device, s.sem, nullptr);
    freeBuffer(d.get(), s.probe);
  }
  freeBuffer(d.get(), d->hybrid);
  freeImage(d.get(), d->calibOut);
  for (auto& s : d->ring) {
    freeBuffer(d.get(), s->buf);
    if (s->fence) v.DestroyFence(d->device, s->fence, nullptr);
  }
  {
    Dev::GbufDec& g = d->gbd;
    freeImage(d.get(), g.normals);
    freeImage(d.get(), g.material);
    freeImage(d.get(), g.base);
    freeBuffer(d.get(), g.samples);
    freeBuffer(d.get(), g.state);
    for (VkPipeline p : {g.fit, g.solve, g.decode})
      if (p) v.DestroyPipeline(d->device, p, nullptr);
    if (g.pl) v.DestroyPipelineLayout(d->device, g.pl, nullptr);
    if (g.pool) v.DestroyDescriptorPool(d->device, g.pool, nullptr);
    if (g.dsl) v.DestroyDescriptorSetLayout(d->device, g.dsl, nullptr);
  }
  for (auto& t : d->colTargets) freeColTarget(d.get(), *t);
  for (auto& [p, t] : d->colRetired) freeColTarget(d.get(), *t);
  if (d->pool) v.DestroyCommandPool(d->device, d->pool, nullptr);
  if (d->descPool) v.DestroyDescriptorPool(d->device, d->descPool, nullptr);
  for (VkPipeline p : {d->resolveSS, d->resolveMS, d->probePipe, d->calibPipe})
    if (p) v.DestroyPipeline(d->device, p, nullptr);
  for (VkPipelineLayout l : {d->resolvePl, d->probePl, d->calibPl})
    if (l) v.DestroyPipelineLayout(d->device, l, nullptr);
  for (VkDescriptorSetLayout l : {d->resolveDsl, d->probeDsl, d->calibDsl})
    if (l) v.DestroyDescriptorSetLayout(d->device, l, nullptr);
  if (d->sampler) v.DestroySampler(d->device, d->sampler, nullptr);
}

PFN_vkVoidFunction deviceHook(const char* name) {
  // Barriers are hot: hooked only when colour targets (MV / G-buffer) are recorded.
  static const bool colEnv = [] {
    auto flag = [](const char* n) {
      const char* e = std::getenv(n);
      return e && *e && std::strcmp(e, "0") != 0;
    };
    const char* r = std::getenv("REFRAKT_RECORD");
    return r && *r && (flag("REFRAKT_RECORD_MV") || flag("REFRAKT_RECORD_GBUFFER"));
  }();
  if (!colEnv && std::strncmp(name, "vkCmdPipelineBarrier", 20) == 0) return nullptr;
#define INJ_HOOK(n) \
  if (std::strcmp(name, "vk" #n) == 0) return reinterpret_cast<PFN_vkVoidFunction>(&n);
  INJ_FUNCS(INJ_HOOK)
  if (camEnabled()) {
    CAM_FUNCS(INJ_HOOK)
  }
  if (jitterEnabled() || preUiEnv()) {
    JIT_FUNCS(INJ_HOOK)
  } else {
    VP_FUNCS(INJ_HOOK)
  }
  if (preUiEnv()) {
    PRE_FUNCS(INJ_HOOK)
  }
#undef INJ_HOOK
  return nullptr;
}

void onSwapchainCreated(DeviceData* dd, const VkSwapchainCreateInfoKHR* ci, VkSwapchainKHR sc) {
  Dev* d = devByHandle(dd->device);
  if (!d) return;
  SwapInfo s;
  s.format = ci->imageFormat;
  s.colorSpace = ci->imageColorSpace;
  s.extent = ci->imageExtent;
  // The usage swapchain.cpp really created it with: when the augmented request
  // failed it retried with the app's own usage, which may lack TRANSFER_SRC (the
  // recorder then skips the colour copy instead of copying an invalid source).
  s.usage = swapchainUsage(dd, sc);
  if (!s.usage) s.usage = ci->imageUsage;
  uint32_t n = 0;
  if (dd->vk.GetSwapchainImagesKHR(dd->device, sc, &n, nullptr) == VK_SUCCESS) {
    s.images.resize(n);
    dd->vk.GetSwapchainImagesKHR(dd->device, sc, &n, s.images.data());
    s.images.resize(n);
  }
  std::unique_lock lk(d->m);
  if (d->preOn && (s.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
    for (VkImage im : s.images) {
      ImgInfo ii;
      ii.format = s.format;
      ii.extent = {s.extent.width, s.extent.height, 1};
      d->preImages[im] = ii;
    }
  for (VkImage im : s.images) d->swapImgs[im] = 1;
  d->swapchains[sc] = std::move(s);
}

void onSwapchainDestroyed(DeviceData* dd, VkSwapchainKHR sc) {
  Dev* d = devByHandle(dd->device);
  if (!d) return;
  {
    // a recorder copy may still read one of its images
    std::lock_guard lk(d->pm);
    for (Slot& s : d->slots)
      if (s.submitted) dd->vk.WaitForFences(dd->device, 1, &s.fence, VK_TRUE, 1'000'000'000ull);
  }
  std::unique_lock lk(d->m);
  if (auto it = d->swapchains.find(sc); it != d->swapchains.end())
    for (VkImage im : it->second.images) {
      d->preImages.erase(im);
      d->swapImgs.erase(im);
      VkImage cur = im;
      d->preUiImg.compare_exchange_strong(cur, VK_NULL_HANDLE);
    }
  d->swapchains.erase(sc);
}

bool frameJitter(DeviceData* dd, float out[2], uint32_t& phases) {
  out[0] = out[1] = 0.0f;
  phases = 0;
  Dev* d = devByHandle(dd->device);
  if (!d || !d->camOn) return false;
  std::lock_guard lk(d->pm);
  const Target* t = d->target.get();
  if (!t) return false;
  out[0] = t->jitCur[0];
  out[1] = t->jitCur[1];
  if (out[0] == 0.0f && out[1] == 0.0f) return false;
  phases = d->jitPhasesNow.load(std::memory_order_relaxed);
  return true;
}

void setTemporalChain(DeviceData* dd, bool on) {
  if (Dev* d = devByHandle(dd->device)) d->temporalChain.store(on, std::memory_order_relaxed);
}

std::string jitterStatus(DeviceData* dd) {
  Dev* d = devByHandle(dd->device);
  if (!d || !d->camOn) return {};
  std::lock_guard lk(d->jitStatusM);
  return d->jitStatus;
}

// Camera uniforms for effects (docs/contracts.md "Camera uniforms"): the camera stamped on
// this present's engine depth, with the decode of the "depth" provider's values.
bool frameCamera(DeviceData* dd, refrakt::CameraInfo& out) {
  out = {};
  Dev* d = devByHandle(dd->device);
  if (!d || !d->camOn) return false;
  std::lock_guard lk(d->pm);
  const Target* t = d->target.get();
  // only the camera of the depth resolved for this very present (the provider then uses it)
  if (!t || !t->resolved || d->lastResolvePresent != d->presents || !t->camCurOk) return false;
  out.valid = true;
  out.viewProj = t->camCur;
  out.prevValid = t->camPrevOk;
  out.prevViewProj = t->camPrev;
  // the camera scan only knows D3D9 Source constants so far
  out.engine = d->engine == eng::Engine::Source || isSourceEngineProcess(procName()) ? refrakt::CameraEngine::Source
                                                                                     : refrakt::CameraEngine::Unknown;
  refrakt::engineWorldFrame(out.engine, out.worldUp, out.unitsPerMeter);
  if (t->invScale > 0.0f && !t->invFlipped) {
    out.depthValid = true;
    out.depthScale = t->invReversed ? 1.0f / t->invScale : -1.0f / t->invScale;
    out.depthBias = t->invReversed ? 0.0f : 1.0f;
  }
  return true;
}

// Pre-UI grab, once per present: which snapshot (if any) belongs to this frame,
// boundary + target slot for the frames recorded next.
void preOnPresent(Dev* d) {
  std::lock_guard lk(d->preM);
  if (d->preSubmitSeq != d->preConsumedSeq) {
    d->preConsumedSeq = d->preSubmitSeq;
    d->preFrame = {d->preSubmitSlot, d->preSubmitK, d->preTrack.use() && d->preSubmitK == d->preTrack.target(),
                   d->postAfterSmall || d->uiRule || d->preHardMask};
  } else {
    d->preFrame = {};
    d->preTrack.miss();
  }
  d->preK.store(d->preTargets[0] ? (d->preForceK >= 0 ? d->preForceK : d->preTrack.target()) : -1,
                std::memory_order_relaxed);
  d->preSlotRec.fetch_add(1, std::memory_order_relaxed);
  if (d->trace) {  // REFRAKT_ENGINE_TRACE window: presents [at, at + frames), repeated every traceEvery
    const uint64_t p = d->prePresents;
    const uint64_t rel = p >= d->traceAt ? (d->traceEvery ? (p - d->traceAt) % d->traceEvery : p - d->traceAt) : ~0ull;
    const bool on = rel < d->traceFrames;
    if (on || d->traceOn.load(std::memory_order_relaxed))
      traceLine(d, "PRESENT %llu k=%d locked=%d engine=%s\n", (unsigned long long)p, d->preTrack.target(),
                int(d->preTrack.locked()), eng::engineName(d->engine));
    const bool was = d->traceOn.exchange(on, std::memory_order_relaxed);
    if (was && !on) {  // window done: flush (games are usually killed, not closed)
      std::lock_guard tl(d->traceM);
      std::fflush(d->trace);
    }
  }
  ++d->prePresents;
  d->presentSerial.fetch_add(1, std::memory_order_relaxed);
  if (!d->blitEnd) d->frameEpoch.fetch_add(1, std::memory_order_relaxed);
  const auto now = Clock::now();
  if (d->debug && now - d->preLastLog > std::chrono::seconds(2)) {
    d->preLastLog = now;
    refrakt::log(Level::Info, "pre-UI: k=%d locked=%d good=%d bad=%d snaps(splits)=%llu no-split=%llu frame slot=%d use=%d"
                 " | engine %s: %llu role shaders, draws post %llu ui %llu",
                 d->preTrack.target(), d->preTrack.locked(), d->preTrack.good(), d->preTrack.bad(),
                 (unsigned long long)d->preSplitsN.load(), (unsigned long long)d->preNoSplitN.load(), d->preFrame.slot,
                 d->preFrame.use, eng::engineName(d->engine), (unsigned long long)d->roleModsN.load(),
                 (unsigned long long)d->postDrawsN.load(), (unsigned long long)d->uiDrawsN.load());
  }
}

bool preUiEnabled(DeviceData* dd) {
  Dev* d = devByHandle(dd->device);
  return d && d->preOn;
}

void preUiSetTargets(DeviceData* dd, VkFormat format, VkExtent2D extent, const VkImage* imgs) {
  Dev* d = devByHandle(dd->device);
  if (!d) return;
  std::lock_guard lk(d->preM);
  d->preFmt = format;
  d->preExt = extent;
  for (uint32_t i = 0; i < kPreRing; ++i) d->preTargets[i] = imgs ? imgs[i] : VK_NULL_HANDLE;
  d->preK.store(imgs ? d->preTrack.target() : -1, std::memory_order_relaxed);
  if (!imgs) d->preFrame = {};
}

PreUiFrame preUiFrame(DeviceData* dd) {
  Dev* d = devByHandle(dd->device);
  if (!d || !d->preOn) return {};
  std::lock_guard lk(d->preM);
  return d->preFrame;
}

void preUiFeedback(DeviceData* dd, int k, double diffFrac) {
  Dev* d = devByHandle(dd->device);
  if (!d) return;
  std::lock_guard lk(d->preM);
  const bool was = d->preTrack.locked();
  const int k0 = d->preTrack.target();
  if (d->preForceK >= 0) {
    if (d->debug) refrakt::log(Level::Info, "pre-UI: forced boundary %d: HUD share %.2f %%", k, 100.0 * diffFrac);
    return;
  }
  d->preTrack.feed(k, diffFrac);
  d->preK.store(d->preTargets[0] ? d->preTrack.target() : -1, std::memory_order_relaxed);
  if (was != d->preTrack.locked() || k0 != d->preTrack.target())
    refrakt::log(Level::Info, "pre-UI: %s, boundary %d (last HUD share %.1f %%)",
                 d->preTrack.locked() ? "locked: effects run under the HUD" : "searching", d->preTrack.target(),
                 100.0 * diffFrac);
}

std::string preUiStatus(DeviceData* dd) {
  Dev* d = devByHandle(dd->device);
  if (!d || !d->preOn) return {};
  std::lock_guard lk(d->preM);
  char b[128];
  std::snprintf(b, sizeof b, "pre-UI grab: %s (boundary %d)",
                d->preTrack.locked() ? "on, effects under the HUD" : (d->preTrack.target() < 0 ? "not found" : "searching"),
                d->preTrack.target());
  return b;
}

const VkPresentInfoKHR* onPresent(DeviceData* dd, VkQueue queue, const VkPresentInfoKHR* info) {
  if (dd->lost) return info;
  Dev* d = devByHandle(dd->device);
  if (d && d->preOn) preOnPresent(d);
  if (!d || d->gpuFailed) return info;
  uint32_t family = UINT32_MAX;
  {
    std::lock_guard lk(dd->mtx);
    auto it = dd->queueFamily.find(queue);
    if (it != dd->queueFamily.end()) family = it->second;
  }
  if (family == UINT32_MAX) return info;
  try {
    return present(d, queue, family, info);
  } catch (...) {
    refrakt::log(Level::Error, "injector: exception at present; engine depth disabled");
    d->gpuFailed = true;
    return info;
  }
}

}  // namespace refrakt::layer::inj
