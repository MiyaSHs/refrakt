// SPDX-License-Identifier: MIT-0
// Swapchain tracking and the vkQueuePresentKHR processing path.
//
// Per present of image i (compute path, used for gamescope's A2B10G10R10 swapchain):
//   wait fence[i] (submitted >= imageCount presents ago, normally already signalled)
//   cmd[i]: swap(i) PRESENT_SRC->GENERAL, copy_in: swap(i) -> color(RGBA16F) + input[parity]
//           core Chain::recordFrame(ctx{color, colorPrev = input[!parity], source = input[parity]})  (providers,
//           effects, barriers, GPU timestamps)
//           copy_out: color -> swap(i), swap(i) GENERAL->PRESENT_SRC
//   submit: wait app semaphores, signal done[i], fence[i]
//   latency hooks, then present down the chain waiting on done[i].
// Everything is allocated at swapchain setup; nothing per frame. Any failure
// passes the original present through untouched (fail-open).
#include "debug_dump.h"
#include "hdr.h"
#include "injector.h"
#include "layer.h"
#include "input_feed.h"

#include <refrakt/fault.h>
#include <refrakt/log.h>

#include <cstdlib>

#ifdef REFRAKT_HAVE_LATENCY
#include <refrakt/latency/device_ext.h>
#endif
#ifdef REFRAKT_HAVE_MOTION
#include <refrakt/motion/motion_layer.h>
#endif

#include "copy_in_noformat.h"
#include "copy_in_rgb10a2.h"
#include "copy_in_rgba16f.h"
#include "copy_in_rgba8.h"
#include "copy_out_noformat.h"
#include "copy_out_rgb10a2.h"
#include "copy_out_rgba16f.h"
#include "copy_out_rgba8.h"
#include "hud_split.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <span>

namespace refrakt::layer {

namespace {

constexpr VkFormat kWorkFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr uint64_t kFenceTimeoutNs = 100'000'000ull;  // 100 ms, then skip processing

struct OwnedImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
};

struct Frame {
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  // Compute path: copy-in recorded separately so the frame can be submitted in two
  // parts (same-frame NVOF, motion_layer.h). Submitted right before `cmd`.
  VkCommandBuffer pre = VK_NULL_HANDLE;
  bool usePre = false;  // set by record()
  VkFence fence = VK_NULL_HANDLE;
  VkSemaphore done = VK_NULL_HANDLE;
  bool submitted = false;
  uint64_t serial = 0;                 // frameIndex of the last submission (in-flight bound)
  VkSemaphore link = VK_NULL_HANDLE;   // orders the next swapchain's submit of the same present
  VkImageView swapView = VK_NULL_HANDLE;
  VkDescriptorSet inSet[2] = {};  // per history parity
  VkDescriptorSet outSet = VK_NULL_HANDLE;
  int preK = -1;  // injector pre-UI grab: boundary of the snapshot split in this submission (-1 none)
};

std::span<const uint32_t> copyInSpirv(CopyPath p) {
  switch (p) {
    case CopyPath::ComputeRGBA8: return copy_in_rgba8;
    case CopyPath::ComputeRGB10A2: return copy_in_rgb10a2;
    case CopyPath::ComputeRGBA16F: return copy_in_rgba16f;
    case CopyPath::ComputeNoFormat: return copy_in_noformat;
    default: return {};
  }
}
std::span<const uint32_t> copyOutSpirv(CopyPath p) {
  switch (p) {
    case CopyPath::ComputeRGBA8: return copy_out_rgba8;
    case CopyPath::ComputeRGB10A2: return copy_out_rgb10a2;
    case CopyPath::ComputeRGBA16F: return copy_out_rgba16f;
    case CopyPath::ComputeNoFormat: return copy_out_noformat;
    default: return {};
  }
}

bool isCompute(CopyPath p) { return p != CopyPath::None && p != CopyPath::CoreDirect; }

#ifdef REFRAKT_HAVE_LATENCY
latency::Mode toLatencyMode(refrakt::LowLatency l, double fps) {
  const latency::Mode m = latencyModeOf(l);
  // fps_limit without a low_latency mode still means "limit".
  if (m == latency::Mode::Off && fps > 0) return latency::Mode::Limiter;
  return m;
}

// NVIDIA Smooth Motion (driver frame generation, fixed 2x) is on for this process.
bool smoothMotion() {
  static const bool on = [] {
    const char* e = std::getenv("NVPRESENT_ENABLE_SMOOTH_MOTION");
    return e && e[0] == '1';
  }();
  return on;
}

// REFRAKT_LL_NV_MARKERS=0 turns the Reflex markers off (bench).
bool nvMarkers() {
  static const bool on = [] {
    const char* e = std::getenv("REFRAKT_LL_NV_MARKERS");
    return !(e && e[0] == '0');
  }();
  return on;
}

// The app's VkPresentIdKHR for its first swapchain, 0 if none.
uint64_t presentIdOf(const VkPresentInfoKHR* info) {
  for (auto* p = static_cast<const VkBaseInStructure*>(info->pNext); p; p = p->pNext)
    if (p->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR) {
      auto* pid = reinterpret_cast<const VkPresentIdKHR*>(p);
      return pid->swapchainCount && pid->pPresentIds ? pid->pPresentIds[0] : 0;
    }
  return 0;
}

// Bench/debug knobs (env, read once): REFRAKT_LL_GATE_DEPTH=1..3 (default 1).
uint32_t gateDepth() {
  static const uint32_t d = [] {
    const char* e = std::getenv("REFRAKT_LL_GATE_DEPTH");
    const int v = e ? std::atoi(e) : 1;
    return uint32_t(v < 1 ? 1 : v > 3 ? 3 : v);
  }();
  return d;
}
#endif

}  // namespace

struct SwapchainState {
  DeviceData* dd = nullptr;
  VkSwapchainKHR sc = VK_NULL_HANDLE;
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkFormat viewFormat = VK_FORMAT_UNDEFINED;  // storage view format (UNORM alias for sRGB)
  bool srgbMutable = false;                   // sRGB swapchain created MUTABLE_FORMAT by us/app
  uint32_t inFlight = 2;                      // framesInFlightFor(image count)
  VkExtent2D extent{};
  VkImageUsageFlags usage = 0;
  VkFormatFeatureFlags formatFeatures = 0;
  bool nvLatencySwapchain = false;  // created with VkSwapchainLatencyCreateInfoNV
  HdrInfo hdr;                      // colour space -> working space (hdr.h)
  uint32_t apiVersion = 0;          // FrameContext::apiVersion (app instance vs device)
  std::vector<VkImage> images;
  std::vector<Frame> frames;

  std::mutex mtx;
  bool ready = false;
  bool failed = false;  // permanent passthrough for this swapchain
  uint32_t family = UINT32_MAX;
  CopyPath path = CopyPath::None;

  VkCommandPool cmdPool = VK_NULL_HANDLE;
  OwnedImage color, input[2];
  bool imagesInitialised = false;
  uint32_t parity = 0;
  bool historyValid = false;
  VkDescriptorSetLayout inDsl = VK_NULL_HANDLE, outDsl = VK_NULL_HANDLE;
  VkPipelineLayout inPl = VK_NULL_HANDLE, outPl = VK_NULL_HANDLE;
  VkPipeline inPipe = VK_NULL_HANDLE, outPipe = VK_NULL_HANDLE;
  VkDescriptorPool descPool = VK_NULL_HANDLE;

  // Injector pre-UI grab (inj::preUi*): snapshot targets in the swapchain format the
  // injector copies the pre-UI image into, the snapshot in working space, the final
  // frame, the per-pixel HUD alpha, the split/composite pipeline and a host-visible
  // counter per frame (HUD share -> inj::preUiFeedback).
  struct PreUi {
    struct Push {  // hud_split.comp push constants
      uint32_t mode, use, slot;
      float eps;
      uint32_t lutBase, it, lutOn, hard;  // hard: mode 1 composites with a hard UI mask
    };
    static constexpr uint32_t kAccUints = 2 * 3 * 256 * 2, kLutUints = kAccUints + 3 * 256;
    uint32_t lutBase = 0;
    bool on = false;
    OwnedImage snap[inj::kPreRing], pre, fin, alpha;
    VkDescriptorSet snapIn[inj::kPreRing] = {};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set[2] = {};
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint32_t* map = nullptr;
  } pre;
  uint32_t dumpIdx = 0;  // frame being recorded (recordDump)

  std::unique_ptr<refrakt::ResourcePool> rpool;
  std::unique_ptr<refrakt::ProviderSet> providers;
  std::unique_ptr<refrakt::Chain> chain;
  refrakt::StatsWriter stats;
  refrakt::Stats statsData;
  std::unique_ptr<DebugDump> dump;  // REFRAKT_DUMP (debug_dump.h)

  uint64_t cfgGen = 0;
  uint32_t latencyEpoch = 0;  // DeviceData::latencyEpoch at the last applyConfig
  refrakt::Config cfg;
  std::chrono::steady_clock::time_point lastStats{};
  uint64_t frameIndex = 0;
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now(), tLast = t0;
#ifdef REFRAKT_HAVE_LATENCY
  latency::Plan plan;
  double limiterTarget = -1;
#endif

  const refrakt::DeviceDispatch& vk() const { return dd->vk; }
  VkDevice dev() const { return dd->device; }

  void waitAll() {
    for (auto& f : frames)
      if (f.submitted && f.fence) {
        vk().WaitForFences(dev(), 1, &f.fence, VK_TRUE, 1'000'000'000ull);
        f.submitted = false;
      }
  }

  // Bounds frames in flight: every submission older than `inFlight` frames
  // must be complete before frame `frameIndex` is recorded (descriptor rings
  // in core/effects/providers are sized from FrameContext::framesInFlight).
  // Normally a no-op (the per-image fence was already waited). VK_TIMEOUT or
  // an error is returned as-is.
  VkResult retireOld() {
    for (auto& f : frames) {
      if (!f.submitted || !mustRetire(f.serial, frameIndex, inFlight)) continue;
      VkResult r = vk().WaitForFences(dev(), 1, &f.fence, VK_TRUE, kFenceTimeoutNs);
      if (r != VK_SUCCESS) return r;
      vk().ResetFences(dev(), 1, &f.fence);
      f.submitted = false;
    }
    return VK_SUCCESS;
  }

  void destroyImage(OwnedImage& im) {
    if (im.view) vk().DestroyImageView(dev(), im.view, nullptr);
    if (im.image) vk().DestroyImage(dev(), im.image, nullptr);
    if (im.memory) vk().FreeMemory(dev(), im.memory, nullptr);
    im = {};
  }

  // Destroys everything created by setup(); swapchain-level info stays.
  void teardown() {
    waitAll();
    chain.reset();
    providers.reset();
    rpool.reset();
    dump.reset();
    for (auto& f : frames) {
      if (f.fence) vk().DestroyFence(dev(), f.fence, nullptr);
      if (f.done) vk().DestroySemaphore(dev(), f.done, nullptr);
      if (f.link) vk().DestroySemaphore(dev(), f.link, nullptr);
      if (f.swapView) vk().DestroyImageView(dev(), f.swapView, nullptr);
      f = {};
    }
    if (cmdPool) vk().DestroyCommandPool(dev(), cmdPool, nullptr);  // frees cmd buffers
    if (descPool) vk().DestroyDescriptorPool(dev(), descPool, nullptr);
    if (inPipe) vk().DestroyPipeline(dev(), inPipe, nullptr);
    if (outPipe) vk().DestroyPipeline(dev(), outPipe, nullptr);
    if (inPl) vk().DestroyPipelineLayout(dev(), inPl, nullptr);
    if (outPl) vk().DestroyPipelineLayout(dev(), outPl, nullptr);
    if (inDsl) vk().DestroyDescriptorSetLayout(dev(), inDsl, nullptr);
    if (outDsl) vk().DestroyDescriptorSetLayout(dev(), outDsl, nullptr);
    cmdPool = VK_NULL_HANDLE;
    descPool = VK_NULL_HANDLE;
    inPipe = outPipe = VK_NULL_HANDLE;
    inPl = outPl = VK_NULL_HANDLE;
    inDsl = outDsl = VK_NULL_HANDLE;
    destroyImage(color);
    destroyImage(input[0]);
    destroyImage(input[1]);
    if (pre.on) inj::preUiSetTargets(dd, VK_FORMAT_UNDEFINED, {}, nullptr);
    for (auto& im : pre.snap) destroyImage(im);
    destroyImage(pre.pre);
    destroyImage(pre.fin);
    destroyImage(pre.alpha);
    if (pre.pool) vk().DestroyDescriptorPool(dev(), pre.pool, nullptr);
    if (pre.pipe) vk().DestroyPipeline(dev(), pre.pipe, nullptr);
    if (pre.pl) vk().DestroyPipelineLayout(dev(), pre.pl, nullptr);
    if (pre.dsl) vk().DestroyDescriptorSetLayout(dev(), pre.dsl, nullptr);
    if (pre.buf) vk().DestroyBuffer(dev(), pre.buf, nullptr);
    if (pre.mem) vk().FreeMemory(dev(), pre.mem, nullptr);
    pre = PreUi{};
    imagesInitialised = false;
    historyValid = false;
    ready = false;
  }

  bool createWorkImage(OwnedImage& im) {
    return createImage(im, kWorkFormat, kWorkFormat,
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                       0);
  }

  uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp{};
    vk().GetPhysicalDeviceMemoryProperties(dd->phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
      if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    return UINT32_MAX;
  }

  bool createImage(OwnedImage& im, VkFormat fmt, VkFormat viewFmt, VkImageUsageFlags usage, VkImageCreateFlags flags) {
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.flags = flags;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {extent.width, extent.height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vk().CreateImage(dev(), &ici, nullptr, &im.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vk().GetImageMemoryRequirements(dev(), im.image, &req);
    VkPhysicalDeviceMemoryProperties mp{};
    vk().GetPhysicalDeviceMemoryProperties(dd->phys, &mp);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
      if ((req.memoryTypeBits & (1u << i)) &&
          (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
        type = i;
        break;
      }
    if (type == UINT32_MAX) return false;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    if (vk().AllocateMemory(dev(), &mai, nullptr, &im.memory) != VK_SUCCESS) return false;
    if (vk().BindImageMemory(dev(), im.image, im.memory, 0) != VK_SUCCESS) return false;
    VkImageViewUsageCreateInfo usageInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    usageInfo.usage = usage & (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);  // sRGB views: no storage
    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.pNext = &usageInfo;
    vci.image = im.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = viewFmt;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return vk().CreateImageView(dev(), &vci, nullptr, &im.view) == VK_SUCCESS;
  }

  VkPipeline makePipeline(std::span<const uint32_t> spirv, VkPipelineLayout pl, bool clamp) {
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smi.codeSize = spirv.size_bytes();
    smi.pCode = spirv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vk().CreateShaderModule(dev(), &smi, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
    struct {
      VkBool32 clamp;
      int32_t transfer;  // hdr_transfer.glsl kTransfer
    } sd{clamp ? VK_TRUE : VK_FALSE, static_cast<int32_t>(hdr.transfer)};
    VkSpecializationMapEntry me[2] = {{0, 0, sizeof(VkBool32)}, {1, sizeof(VkBool32), sizeof(int32_t)}};
    VkSpecializationInfo spec{2, me, sizeof(sd), &sd};
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.stage.pSpecializationInfo = &spec;
    cpi.layout = pl;
    VkPipeline p = VK_NULL_HANDLE;
    VkPipelineCache cache = dd->shaders ? dd->shaders->vkCache() : VK_NULL_HANDLE;
    if (vk().CreateComputePipelines(dev(), cache, 1, &cpi, nullptr, &p) != VK_SUCCESS) p = VK_NULL_HANDLE;
    vk().DestroyShaderModule(dev(), mod, nullptr);
    return p;
  }

  bool makeDsl(uint32_t bindings, VkDescriptorSetLayout* dsl, VkPipelineLayout* pl) {
    VkDescriptorSetLayoutBinding b[3]{};
    for (uint32_t i = 0; i < bindings; ++i)
      b[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dci.bindingCount = bindings;
    dci.pBindings = b;
    if (vk().CreateDescriptorSetLayout(dev(), &dci, nullptr, dsl) != VK_SUCCESS) return false;
    VkPipelineLayoutCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pci.setLayoutCount = 1;
    pci.pSetLayouts = dsl;
    return vk().CreatePipelineLayout(dev(), &pci, nullptr, pl) == VK_SUCCESS;
  }

  bool setupCompute() {
    if (!makeDsl(3, &inDsl, &inPl) || !makeDsl(2, &outDsl, &outPl)) return false;
    const bool clamp = format != VK_FORMAT_R16G16B16A16_SFLOAT;
    inPipe = makePipeline(copyInSpirv(path), inPl, clamp);
    outPipe = makePipeline(copyOutSpirv(path), outPl, clamp);
    if (!inPipe || !outPipe) return false;
    if (!createWorkImage(color) || !createWorkImage(input[0]) || !createWorkImage(input[1])) return false;

    const uint32_t n = static_cast<uint32_t>(images.size());
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, n * (2 * 3 + 2)};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = n * 3;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &ps;
    if (vk().CreateDescriptorPool(dev(), &dpi, nullptr, &descPool) != VK_SUCCESS) return false;

    for (uint32_t i = 0; i < n; ++i) {
      Frame& f = frames[i];
      VkImageViewUsageCreateInfo usageInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
      usageInfo.usage = VK_IMAGE_USAGE_STORAGE_BIT;
      VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
      vci.pNext = &usageInfo;  // swapchain may carry usages the format can't view with
      vci.image = images[i];
      vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
      vci.format = viewFormat;
      vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      if (vk().CreateImageView(dev(), &vci, nullptr, &f.swapView) != VK_SUCCESS) return false;

      VkDescriptorSetLayout l[3] = {inDsl, inDsl, outDsl};
      VkDescriptorSet sets[3];
      VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
      ai.descriptorPool = descPool;
      ai.descriptorSetCount = 3;
      ai.pSetLayouts = l;
      if (vk().AllocateDescriptorSets(dev(), &ai, sets) != VK_SUCCESS) return false;
      f.inSet[0] = sets[0];
      f.inSet[1] = sets[1];
      f.outSet = sets[2];

      VkDescriptorImageInfo ii[8];
      auto info = [](VkImageView v) {
        return VkDescriptorImageInfo{VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL};
      };
      ii[0] = info(f.swapView); ii[1] = info(color.view); ii[2] = info(input[0].view);
      ii[3] = info(f.swapView); ii[4] = info(color.view); ii[5] = info(input[1].view);
      ii[6] = info(color.view); ii[7] = info(f.swapView);
      VkWriteDescriptorSet w[8];
      const VkDescriptorSet dst[8] = {sets[0], sets[0], sets[0], sets[1], sets[1], sets[1], sets[2], sets[2]};
      const uint32_t bind[8] = {0, 1, 2, 0, 1, 2, 0, 1};
      for (int k = 0; k < 8; ++k) {
        w[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w[k].dstSet = dst[k];
        w[k].dstBinding = bind[k];
        w[k].descriptorCount = 1;
        w[k].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w[k].pImageInfo = &ii[k];
      }
      vk().UpdateDescriptorSets(dev(), 8, w, 0, nullptr);
    }
    if (dd->mode == Mode::Injector && inj::preUiEnabled(dd) && !setupPreUi()) {
      refrakt::log(Level::Warn, "pre-UI grab: setup failed; HUD handled by the hud_mask only");
      pre.on = false;
    }
    return true;
  }

  // Injector pre-UI grab resources (see PreUi). Failure only disables the grab.
  bool setupPreUi() {
    const VkImageCreateFlags mut = viewFormat != format ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
    for (auto& im : pre.snap)
      if (!createImage(im, format, viewFormat, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, mut))
        return false;
    if (!createWorkImage(pre.pre) || !createWorkImage(pre.fin) || !createWorkImage(pre.alpha)) return false;
    VkDescriptorSetLayoutBinding b[6]{};
    for (uint32_t i = 0; i < 6; ++i)
      b[i] = {i, i == 5 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
              VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dci.bindingCount = 6;
    dci.pBindings = b;
    if (vk().CreateDescriptorSetLayout(dev(), &dci, nullptr, &pre.dsl) != VK_SUCCESS) return false;
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PreUi::Push)};
    VkPipelineLayoutCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pci.setLayoutCount = 1;
    pci.pSetLayouts = &pre.dsl;
    pci.pushConstantRangeCount = 1;
    pci.pPushConstantRanges = &pcr;
    if (vk().CreatePipelineLayout(dev(), &pci, nullptr, &pre.pl) != VK_SUCCESS) return false;
    pre.pipe = makePipeline(hud_split, pre.pl, false);
    if (!pre.pipe) return false;
    // counters: 16 bytes per swapchain image, host visible
    // + tone fit: acc[2][3][256][2] + lut[3][256] uints (hud_split.comp)
    pre.lutBase = 4 * uint32_t(images.size());
    const VkDeviceSize bytes = 4 * (VkDeviceSize(pre.lutBase) + PreUi::kLutUints);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (vk().CreateBuffer(dev(), &bci, nullptr, &pre.buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    vk().GetBufferMemoryRequirements(dev(), pre.buf, &req);
    const uint32_t mt = memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == UINT32_MAX) return false;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (vk().AllocateMemory(dev(), &mai, nullptr, &pre.mem) != VK_SUCCESS) return false;
    if (vk().BindBufferMemory(dev(), pre.buf, pre.mem, 0) != VK_SUCCESS) return false;
    void* m = nullptr;
    if (vk().MapMemory(dev(), pre.mem, 0, VK_WHOLE_SIZE, 0, &m) != VK_SUCCESS) return false;
    pre.map = static_cast<uint32_t*>(m);
    VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3 * inj::kPreRing + 2 * 5},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = inj::kPreRing + 2;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = ps;
    if (vk().CreateDescriptorPool(dev(), &dpi, nullptr, &pre.pool) != VK_SUCCESS) return false;
    VkDescriptorSetLayout l[inj::kPreRing + 2];
    for (uint32_t i = 0; i < inj::kPreRing; ++i) l[i] = inDsl;
    l[inj::kPreRing] = l[inj::kPreRing + 1] = pre.dsl;
    VkDescriptorSet sets[inj::kPreRing + 2];
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pre.pool;
    ai.descriptorSetCount = inj::kPreRing + 2;
    ai.pSetLayouts = l;
    if (vk().AllocateDescriptorSets(dev(), &ai, sets) != VK_SUCCESS) return false;
    std::vector<VkDescriptorImageInfo> ii;
    std::vector<VkWriteDescriptorSet> w;
    ii.reserve(64);
    auto img = [&](VkDescriptorSet set, uint32_t bind, VkImageView v) {
      ii.push_back({VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL});
      VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      x.dstSet = set;
      x.dstBinding = bind;
      x.descriptorCount = 1;
      x.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      x.pImageInfo = &ii.back();
      w.push_back(x);
    };
    for (uint32_t i = 0; i < inj::kPreRing; ++i) {
      pre.snapIn[i] = sets[i];
      img(sets[i], 0, pre.snap[i].view);
      img(sets[i], 1, color.view);
      img(sets[i], 2, pre.pre.view);
    }
    VkDescriptorBufferInfo bi{pre.buf, 0, VK_WHOLE_SIZE};
    for (uint32_t par = 0; par < 2; ++par) {
      VkDescriptorSet st = sets[inj::kPreRing + par];
      pre.set[par] = st;
      img(st, 0, input[par].view);
      img(st, 1, pre.pre.view);
      img(st, 2, pre.fin.view);
      img(st, 3, pre.alpha.view);
      img(st, 4, color.view);
      VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      x.dstSet = st;
      x.dstBinding = 5;
      x.descriptorCount = 1;
      x.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      x.pBufferInfo = &bi;
      w.push_back(x);
    }
    vk().UpdateDescriptorSets(dev(), static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
    VkImage t[inj::kPreRing];
    for (uint32_t i = 0; i < inj::kPreRing; ++i) t[i] = pre.snap[i].image;
    pre.on = true;
    inj::preUiSetTargets(dd, format, extent, t);
    refrakt::log(Level::Info, "pre-UI grab: %u snapshot targets fmt=%d %ux%u", inj::kPreRing, format, extent.width,
                 extent.height);
    return true;
  }

  // Lazy setup on the first present that needs processing (queue family known).
  bool setup(uint32_t queueFamily) {
    if (ready && family == queueFamily) return true;
    if (ready) teardown();  // present queue family changed (rare)
    family = queueFamily;
    const VkQueueFlags qflags = family < dd->families.size() ? dd->families[family].queueFlags : 0;
    CopyPathInput in;
    in.format = viewFormat;
    in.srgbViaUnormView = srgbMutable;
    in.usage = usage;
    in.formatFeatures = formatFeatures;
    in.storageWithoutFormat = dd->storageWithoutFormat;
    in.queueFlags = qflags;
    if (const char* e = std::getenv("REFRAKT_COPY_PATH")) in.preferCoreDirect = std::string_view(e) == "core-direct";
    path = chooseCopyPath(in);
    refrakt::log(Level::Info, "swapchain %ux%u fmt=%d usage=0x%x queue family %u flags=0x%x: copy path %s",
                 extent.width, extent.height, format, usage, family, qflags, copyPathName(path));
    if (path == CopyPath::None) return false;

    {
      std::lock_guard lk(dd->mtx);
      if (!dd->shaders) dd->shaders = std::make_unique<refrakt::ShaderCache>(dd->device, dd->phys, &dd->vk);
    }

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpi.queueFamilyIndex = family;
    if (vk().CreateCommandPool(dev(), &cpi, nullptr, &cmdPool) != VK_SUCCESS) return false;
    frames.assign(images.size(), Frame{});
    for (auto& f : frames) {
      VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      ai.commandPool = cmdPool;
      ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      ai.commandBufferCount = 1;
      if (vk().AllocateCommandBuffers(dev(), &ai, &f.cmd) != VK_SUCCESS) return false;
      if (vk().AllocateCommandBuffers(dev(), &ai, &f.pre) != VK_SUCCESS) return false;
      // Command buffers we create must get the loader's dispatch pointer.
      if (dd->setLoaderData && dd->setLoaderData(dev(), f.cmd) != VK_SUCCESS) return false;
      if (dd->setLoaderData && dd->setLoaderData(dev(), f.pre) != VK_SUCCESS) return false;
      VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
      if (vk().CreateFence(dev(), &fci, nullptr, &f.fence) != VK_SUCCESS) return false;
      VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
      if (vk().CreateSemaphore(dev(), &sci, nullptr, &f.done) != VK_SUCCESS) return false;
      if (vk().CreateSemaphore(dev(), &sci, nullptr, &f.link) != VK_SUCCESS) return false;
    }
    if (isCompute(path) && !setupCompute()) return false;
    if (isCompute(path)) dump = DebugDump::fromEnv(dd->device, dd->phys, &dd->vk);

    rpool = std::make_unique<refrakt::ResourcePool>(dd->device, dd->phys, &dd->vk);
    providers = std::make_unique<refrakt::ProviderSet>();
    chain = std::make_unique<refrakt::Chain>();
    chain->configure(cfg);
    chain->resize(extent);
    ready = true;
    return true;
  }

  static void imageBarrier(const refrakt::DeviceDispatch& vk, VkCommandBuffer cmd, VkImage img,
                           VkImageLayout from, VkImageLayout to, VkPipelineStageFlags srcStage,
                           VkAccessFlags srcAccess, VkPipelineStageFlags dstStage, VkAccessFlags dstAccess) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vk.CmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
  }

  static void memoryBarrier(const refrakt::DeviceDispatch& vk, VkCommandBuffer cmd,
                            VkPipelineStageFlags src, VkAccessFlags srcA, VkPipelineStageFlags dst,
                            VkAccessFlags dstA) {
    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    m.srcAccessMask = srcA;
    m.dstAccessMask = dstA;
    vk.CmdPipelineBarrier(cmd, src, dst, 0, 1, &m, 0, nullptr, 0, nullptr);
  }

  // Records the frame for image `idx`. Returns false if nothing should be submitted.
  // splitOk: the caller can submit f.pre (+ provider prologues) and f.cmd as two
  // separate submits (same-frame NVOF, see motion_layer.h).
  bool record(uint32_t idx, bool splitOk) {
    Frame& f = frames[idx];
    bool preUse = false, preHard = false;
    const auto& v = vk();
    if (v.ResetCommandBuffer(f.cmd, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (v.BeginCommandBuffer(f.cmd, &bi) != VK_SUCCESS) return false;
    f.usePre = isCompute(path);
    if (f.usePre) {
      if (v.ResetCommandBuffer(f.pre, 0) != VK_SUCCESS) return false;
      if (v.BeginCommandBuffer(f.pre, &bi) != VK_SUCCESS) return false;
    }
#ifdef REFRAKT_HAVE_MOTION
    refrakt::motion::beginFrame(dev(), f.usePre && splitOk);
#else
    (void)splitOk;
#endif

    const auto now = std::chrono::steady_clock::now();
    refrakt::FrameContext ctx;
    ctx.device = dev();
    ctx.phys = dd->phys;
    ctx.vk = &dd->vk;
    ctx.cmd = f.cmd;
    ctx.queueFamily = family;
    ctx.graphicsQueue = family < dd->families.size() && (dd->families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT);
    ctx.frameIndex = frameIndex;
    ctx.timeSeconds = std::chrono::duration<double>(now - t0).count();
    ctx.deltaSeconds = frameIndex ? std::chrono::duration<double>(now - tLast).count() : 0.0;
    ctx.providers = providers.get();
    ctx.pool = rpool.get();
    ctx.shaders = dd->shaders.get();
    ctx.framesInFlight = inFlight;
    ctx.apiVersion = apiVersion;
    refrakt::CameraInfo camera;
    if (dd->mode == Mode::Injector) {
      inj::frameJitter(dd, ctx.jitter, ctx.jitterPhases);
      if (inj::frameCamera(dd, camera)) ctx.camera = &camera;
      // engine_jitter = auto: jitter only for jitter-aware temporal effects (taa is not: it shimmers more)
      if (chain && frameIndex % 30 == 0) {
        bool temporal = false;
        for (const std::string& n : chain->activeNames()) temporal |= n == "dlss_dlaa" || n == "accumulate";
        inj::setTemporalChain(dd, temporal);
      }
    }
    rpool->beginFrame(frameIndex);
    feedFxInput(frameIndex, extent);  // .fx mouse/key uniforms (input_feed.cpp)

    bool ok;
    bool initPending = false;
    if (isCompute(path)) {
      const VkPipelineStageFlags ALL = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      const VkPipelineStageFlags CS = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      const VkAccessFlags RW = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
      // copy_in goes into f.pre (submitted first; barriers order it before f.cmd).
      VkCommandBuffer pc = f.pre;
      imageBarrier(v, pc, images[idx], VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_GENERAL, ALL,
                   VK_ACCESS_MEMORY_WRITE_BIT, CS, VK_ACCESS_SHADER_READ_BIT);
      if (!imagesInitialised) {
        for (VkImage im : {color.image, input[0].image, input[1].image})
          imageBarrier(v, pc, im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, ALL, 0, CS,
                       VK_ACCESS_SHADER_WRITE_BIT);
        if (pre.on) {
          for (VkImage im : {pre.snap[0].image, pre.snap[1].image, pre.snap[2].image, pre.pre.image, pre.fin.image,
                             pre.alpha.image})
            imageBarrier(v, pc, im, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, ALL, 0, CS,
                         VK_ACCESS_SHADER_WRITE_BIT);
          VkClearColorValue zero{};
          VkImageSubresourceRange rr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
          memoryBarrier(v, pc, CS, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT);
          v.CmdClearColorImage(pc, pre.alpha.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rr);
          memoryBarrier(v, pc, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, CS,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
        initPending = true;  // only counts once this command buffer is submitted
      } else {
        // WAR/WAW against last frame's readers/writers of color + input[parity].
        memoryBarrier(v, pc, ALL, RW, CS, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
      }
      const uint32_t gx = (extent.width + 7) / 8, gy = (extent.height + 7) / 8;
      v.CmdBindPipeline(pc, VK_PIPELINE_BIND_POINT_COMPUTE, inPipe);
      v.CmdBindDescriptorSets(pc, VK_PIPELINE_BIND_POINT_COMPUTE, inPl, 0, 1, &f.inSet[parity], 0, nullptr);
      v.CmdDispatch(pc, gx, gy, 1);
      // Injector pre-UI grab: S (snapshot) -> color + pre.pre, split F / S / alpha.
      f.preK = -1;
      preUse = false;
      if (pre.on && imagesInitialised) {
        const inj::PreUiFrame pf = inj::preUiFrame(dd);
        if (pf.slot >= 0 && pf.slot < int(inj::kPreRing)) {
          preUse = pf.use;
          preHard = pf.hard;
          f.preK = pf.k;
          v.CmdFillBuffer(pc, pre.buf, 16 * idx, 16, 0);
          memoryBarrier(v, pc, CS | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                        CS, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
          v.CmdBindDescriptorSets(pc, VK_PIPELINE_BIND_POINT_COMPUTE, inPl, 0, 1, &pre.snapIn[pf.slot], 0, nullptr);
          v.CmdDispatch(pc, gx, gy, 1);
          memoryBarrier(v, pc, CS, VK_ACCESS_SHADER_WRITE_BIT, CS, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
          v.CmdBindPipeline(pc, VK_PIPELINE_BIND_POINT_COMPUTE, pre.pipe);
          v.CmdBindDescriptorSets(pc, VK_PIPELINE_BIND_POINT_COMPUTE, pre.pl, 0, 1, &pre.set[parity], 0, nullptr);
          // global tone fit S -> F (two passes), then the split on S' = LUT(S)
          v.CmdFillBuffer(pc, pre.buf, 4 * VkDeviceSize(pre.lutBase), 4 * PreUi::kAccUints, 0);
          memoryBarrier(v, pc, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, CS,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
          const uint32_t sx = (extent.width / 3 + 7) / 8, sy = (extent.height / 3 + 7) / 8;
          for (uint32_t it = 0; it < 2; ++it) {
            PreUi::Push acc{2u, 0u, idx, 0.0f, pre.lutBase, it, it, 0u};
            v.CmdPushConstants(pc, pre.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(acc), &acc);
            v.CmdDispatch(pc, sx, sy, 1);
            memoryBarrier(v, pc, CS, VK_ACCESS_SHADER_WRITE_BIT, CS, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            PreUi::Push fin{3u, 0u, idx, 0.0f, pre.lutBase, it, 0u, 0u};
            v.CmdPushConstants(pc, pre.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fin), &fin);
            v.CmdDispatch(pc, 12, 1, 1);
            memoryBarrier(v, pc, CS, VK_ACCESS_SHADER_WRITE_BIT, CS, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
          }
          PreUi::Push spc{0u, preUse ? 1u : 0u, idx, 2.5f / 255.0f, pre.lutBase, 0u, 1u, 0u};
          v.CmdPushConstants(pc, pre.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
          v.CmdDispatch(pc, gx, gy, 1);
        }
      }
      memoryBarrier(v, pc, CS, VK_ACCESS_SHADER_WRITE_BIT, ALL, RW);
      if (v.EndCommandBuffer(pc) != VK_SUCCESS) {
        v.EndCommandBuffer(f.cmd);
        return false;
      }
      // Main part: everything after copy_in (also when submitted in the same batch).
      memoryBarrier(v, f.cmd, ALL, VK_ACCESS_MEMORY_WRITE_BIT, ALL, RW);

      ctx.color = {color.image, color.view, kWorkFormat, extent, VK_IMAGE_LAYOUT_GENERAL};
      ctx.workingSpace = hdr.space;
      const OwnedImage& prev = input[otherParity(parity)];
      if (historyValid) ctx.colorPrev = {prev.image, prev.view, kWorkFormat, extent, VK_IMAGE_LAYOUT_GENERAL};
      // copy_in already wrote the unmodified frame: the chain works in place, no copies.
      ctx.source = {input[parity].image, input[parity].view, kWorkFormat, extent, VK_IMAGE_LAYOUT_GENERAL};
      providers->clearImages();
      ok = chain->recordFrame(ctx);

      memoryBarrier(v, f.cmd, ALL, VK_ACCESS_MEMORY_WRITE_BIT, CS, VK_ACCESS_SHADER_READ_BIT);
      if (ok && preUse) {  // HUD back over the effects: F + (1 - a) * (fx(S) - S)
        PreUi::Push spc{1u, 1u, idx, 0.0f, pre.lutBase, 0u, 0u, preHard ? 1u : 0u};
        v.CmdBindPipeline(f.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pre.pipe);
        v.CmdBindDescriptorSets(f.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pre.pl, 0, 1, &pre.set[parity], 0, nullptr);
        v.CmdPushConstants(f.cmd, pre.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        v.CmdDispatch(f.cmd, gx, gy, 1);
        memoryBarrier(v, f.cmd, CS, VK_ACCESS_SHADER_WRITE_BIT, CS, VK_ACCESS_SHADER_READ_BIT);
      }
      dumpIdx = idx;
      if (ok && dump && dump->due(frameIndex)) recordDump(f.cmd, ctx);
      v.CmdBindPipeline(f.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, outPipe);
      v.CmdBindDescriptorSets(f.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, outPl, 0, 1, &f.outSet, 0, nullptr);
      v.CmdDispatch(f.cmd, gx, gy, 1);
      imageBarrier(v, f.cmd, images[idx], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, CS,
                   VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0);
    } else {  // CoreDirect: core blits from/to the swapchain image itself
      ctx.color = {images[idx], VK_NULL_HANDLE, format, extent, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR};
      ctx.workingSpace = hdr.space;  // core PQ-decodes HDR10 itself (hdr_pass.cpp)
      ctx.colorEncoding = coreDirectEncoding(hdr);
      providers->clearImages();
      ok = chain->recordFrame(ctx);
    }
    if (v.EndCommandBuffer(f.cmd) != VK_SUCCESS || !ok) {
      if (dump) dump->cancel();
      return false;
    }
    if (initPending) imagesInitialised = true;
    if (isCompute(path)) {
      parity = otherParity(parity);
      historyValid = true;
    }
    tLast = now;
    ++frameIndex;
    return true;
  }

  // REFRAKT_DUMP: source, previous input, chain output and every live provider image.
  void recordDump(VkCommandBuffer cmd, const refrakt::FrameContext& ctx) {
    std::vector<DebugDump::Item> items;
    auto sampled = [](refrakt::ImageRef r) {
      r.layout = VK_IMAGE_LAYOUT_GENERAL;
      return r;
    };
    items.push_back({"source", sampled(ctx.source)});
    if (ctx.colorPrev.image) items.push_back({"prev", sampled(ctx.colorPrev)});
    items.push_back({"processed", sampled(ctx.color)});
    if (pre.on && frames[dumpIdx].preK >= 0) {  // injector pre-UI grab: final frame F and HUD alpha
      items.push_back({"preui_final", {pre.fin.image, pre.fin.view, kWorkFormat, extent, VK_IMAGE_LAYOUT_GENERAL}});
      items.push_back({"preui_pre", {pre.pre.image, pre.pre.view, kWorkFormat, extent, VK_IMAGE_LAYOUT_GENERAL}});
      items.push_back({"preui_alpha", {pre.alpha.image, pre.alpha.view, kWorkFormat, extent, VK_IMAGE_LAYOUT_GENERAL}});
    }
    for (const std::string& n : providers->live())
      for (const std::string& name : {n, n + ".2"})
        if (const refrakt::ImageRef* r = providers->image(name)) items.push_back({name, *r});
    // REFRAKT_DUMP_ITEMS=source,processed,motion: only these (smaller, faster temporal bursts)
    if (const char* only = std::getenv("REFRAKT_DUMP_ITEMS"); only && *only) {
      const std::string list = std::string(",") + only + ",";
      std::erase_if(items, [&](const DebugDump::Item& it) { return list.find("," + it.name + ",") == std::string::npos; });
    }
    dump->record(cmd, items);
  }

  void applyConfig(const refrakt::Config& c, uint64_t gen) {
    cfg = c;
    cfgGen = gen;
    latencyEpoch = dd->latencyEpoch.load();
    if (chain) chain->configure(cfg);
#ifdef REFRAKT_HAVE_LATENCY
    const bool nvOk = dd->nv.available() && nvLatencySwapchain && !dd->nvFailed;
    latency::Context lctx;
    lctx.injector = dd->mode == Mode::Injector;
    lctx.appOwnsNvLatency = dd->appNvLowLatency2;
    plan = latency::makePlan(toLatencyMode(cfg.lowLatency, cfg.fpsLimit), cfg.fpsLimit, nvOk, lctx);
    if (plan.useGate && (dd->gateFailed || !dd->gate.ready())) plan.useGate = false;
    if (plan.useNvSleep && plan.nvMinIntervalUs && smoothMotion()) {
      // With Smooth Motion the driver's minimum interval halves the rate again
      // (a 30 fps cap gave 15 fps) and NV sleep next to a CPU cap adds jitter
      // (frametime p99 45 vs 33 ms, docs/latency-results.md): CPU cap + gate only.
      plan.useLimiter = true;
      plan.limiterFps = cfg.fpsLimit;
      plan.useNvSleep = false;
      plan.nvMinIntervalUs = 0;
      plan.effective = latency::Mode::Limiter;
    }
    if (nvOk) {
      std::lock_guard lk(dd->latencyMtx);
      if (plan.useNvSleep) {
        latency::NvSleepMode m;
        m.minimumIntervalUs = plan.nvMinIntervalUs;
        dd->nv.setMode(sc, m);
      } else {
        dd->nv.disable(sc);
      }
    }
    refrakt::log(Level::Info, "latency plan: %s (config %s) limiter=%d(%.1f fps) nv_sleep=%d gate=%d after_present=%d%s",
                 std::string(latency::modeName(plan.effective)).c_str(),
                 std::string(latency::modeName(latencyModeOf(cfg.lowLatency))).c_str(), plan.useLimiter,
                 plan.limiterFps, plan.useNvSleep, plan.useGate, plan.afterPresent,
                 dd->appNvLowLatency2 ? " (app uses VK_NV_low_latency2 itself)" : "");
#endif
  }

  void writeStats() {
    // Only gather (allocating) diagnostics when a write is due (<= 1 Hz).
    const auto now = std::chrono::steady_clock::now();
    if (now - lastStats < std::chrono::seconds(1)) return;
    lastStats = now;
    statsData.enabled = chain && chain->enabled();
    statsData.mode = modeName(dd->mode);
    statsData.profile = activeProfilePath();
    statsData.width = extent.width;
    statsData.height = extent.height;
    statsData.gpuPasses.clear();
    statsData.gpuTotalMs = 0;
    if (chain) {
      for (auto& [name, ms] : chain->timer().results()) {
        if (name == "total") statsData.gpuTotalMs = ms;
        else statsData.gpuPasses.emplace_back(name, ms);
      }
      statsData.chain = chain->activeNames();
      statsData.warnings = chain->statusWarnings();
      statsData.governorJson = chain->governorJson();
      statsData.fpsTargetJson = chain->fpsTargetJson();
    }
    // Real sources for the panel / `refrakt status` (engine depth / engine motion
    // in injector mode, the model / optical flow otherwise).
    statsData.depthSource.clear();
    statsData.motionSource.clear();
    if (providers) {
      const refrakt::Provider* dp = providers->get("depth");
      const refrakt::Provider* mp = providers->get("motion");
      if (dp) statsData.depthSource = refrakt::depthSourceName(refrakt::depthSourceOf(dp));
      if (mp) statsData.motionSource = refrakt::motionSourceName(refrakt::motionSourceOf(mp), mp->output() != nullptr);
    }
    statsData.jitterSource = dd->mode == Mode::Injector ? inj::jitterStatus(dd) : std::string();
    if (failed) statsData.warnings.push_back("layer: processing disabled for this swapchain (fail-open)");
    stats.maybeWrite(statsData, now);
  }
};

// ---------------------------------------------------------------------------

VkResult createSwapchain(DeviceData* dd, const VkSwapchainCreateInfoKHR* ci,
                         const VkAllocationCallbacks* alloc, VkSwapchainKHR* out) {
  VkSwapchainCreateInfoKHR mod = *ci;
  VkFormatFeatureFlags feats = 0;
  // sRGB: create MUTABLE_FORMAT (+ format list {srgb, unorm}) so the layer can
  // read/write the raw sRGB-encoded bits through a UNORM storage view.
  VkFormat viewFormat = ci->imageFormat;
  bool srgbMutable = false;
  VkImageFormatListCreateInfo fmtList{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
  VkFormat listFormats[2] = {ci->imageFormat, srgbToUnorm(ci->imageFormat)};
  if (!dd->lost && isSrgbFormat(ci->imageFormat) && listFormats[1] != VK_FORMAT_UNDEFINED) {
    const VkImageFormatListCreateInfo* appList = nullptr;
    for (auto* p = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); p; p = p->pNext)
      if (p->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO)
        appList = reinterpret_cast<const VkImageFormatListCreateInfo*>(p);
    const bool appMutable = (ci->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) != 0;
    bool listHasUnorm = false;
    if (appList)
      for (uint32_t i = 0; i < appList->viewFormatCount; ++i)
        listHasUnorm |= appList->pViewFormats[i] == listFormats[1];
    if (appMutable && (!appList || listHasUnorm)) {
      srgbMutable = true;  // the app already did it
    } else if (dd->swapchainMutableFormat && !appList) {
      fmtList.viewFormatCount = 2;
      fmtList.pViewFormats = listFormats;
      fmtList.pNext = mod.pNext;
      mod.pNext = &fmtList;
      mod.flags |= VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
      srgbMutable = true;
    }
    if (srgbMutable) viewFormat = listFormats[1];
  }
  if (!dd->lost) {
    VkFormatProperties fp{};
    dd->inst->GetPhysicalDeviceFormatProperties(dd->phys, viewFormat, &fp);
    feats = fp.optimalTilingFeatures;
    if (srgbMutable) {
      // Transfer features of the real format; storage of the UNORM view.
      VkFormatProperties sp{};
      dd->inst->GetPhysicalDeviceFormatProperties(dd->phys, ci->imageFormat, &sp);
      feats = (sp.optimalTilingFeatures & ~VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) |
              (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
    }
    VkSurfaceCapabilitiesKHR caps{};
    if (dd->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR &&
        dd->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR(dd->phys, ci->surface, &caps) == VK_SUCCESS)
      mod.imageUsage = augmentSwapchainUsage(ci->imageUsage, caps.supportedUsageFlags, feats);
  }
  const VkSwapchainCreateInfoKHR* pci = &mod;
  bool nvLat = false;
#ifdef REFRAKT_HAVE_LATENCY
  latency::SwapchainCreatePatch sp;
  if (dd->nvLowLatency2 && dd->nv.available()) {
    pci = sp.apply(mod);
    nvLat = true;
  }
#endif
  VkResult r = dd->CreateSwapchainKHR(dd->device, pci, alloc, out);
  if (r != VK_SUCCESS && (pci != ci)) {
    refrakt::log(Level::Warn, "vkCreateSwapchainKHR with extra usage/latency failed (%d); retrying unmodified", r);
    mod = *ci;
    nvLat = false;
    // Only an app-made MUTABLE_FORMAT swapchain keeps the UNORM view.
    if (!(ci->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR)) {
      srgbMutable = false;
      viewFormat = ci->imageFormat;
    }
    r = dd->CreateSwapchainKHR(dd->device, ci, alloc, out);
  }
  if (r != VK_SUCCESS) return r;

  try {
    auto st = std::make_shared<SwapchainState>();
    st->dd = dd;
    st->sc = *out;
    st->format = mod.imageFormat;
    st->viewFormat = viewFormat;
    st->srgbMutable = srgbMutable;
    st->extent = mod.imageExtent;
    st->usage = mod.imageUsage;
    st->formatFeatures = feats;
    st->nvLatencySwapchain = nvLat;
    if (dd->inst && dd->vk.GetPhysicalDeviceProperties) {
      VkPhysicalDeviceProperties pp{};
      dd->vk.GetPhysicalDeviceProperties(dd->phys, &pp);
      st->apiVersion = std::min(dd->inst->apiVersion, pp.apiVersion);
    }
    VkColorSpaceKHR cs = mod.imageColorSpace;
    if (dd->inst && dd->inst->belowGamescopeWsi && hdrCapableFormat(mod.imageFormat)) {
      // gamescope's WSI layer above us forced SRGB_NONLINEAR (layer_order.h).
      cs = assumedColorSpace(std::getenv("REFRAKT_HDR_COLORSPACE"), mod.imageFormat, cs);
      if (cs == mod.imageColorSpace)
        refrakt::log(Level::Warn, "swapchain fmt %d below gamescope WSI: colour space unknown, treated as SDR "
                     "(REFRAKT_HDR_COLORSPACE=hdr10|scrgb to override)", mod.imageFormat);
    }
    st->hdr = classifySwapchain(mod.imageFormat, cs);
    if (st->hdr.space != refrakt::WorkingSpace::DisplaySdr || st->hdr.unsupportedHdr)
      refrakt::log(Level::Info, "swapchain colour space %d fmt %d: %s", cs,
                   mod.imageFormat, st->hdr.name);
    uint32_t n = 0;
    if (dd->vk.GetSwapchainImagesKHR(dd->device, *out, &n, nullptr) == VK_SUCCESS) {
      st->images.resize(n);
      dd->vk.GetSwapchainImagesKHR(dd->device, *out, &n, st->images.data());
      st->images.resize(n);
    }
    st->inFlight = framesInFlightFor(n);
    uint64_t gen = 0;
    refrakt::Config cfg = pollConfig(&gen);
    st->applyConfig(cfg, gen);
    refrakt::log(Level::Info,
                 "swapchain created %ux%u fmt=%d cs=%d [%s] (view %d%s) present=%d images=%u in-flight=%u usage 0x%x->0x%x",
                 mod.imageExtent.width, mod.imageExtent.height, mod.imageFormat, mod.imageColorSpace, st->hdr.name, viewFormat,
                 srgbMutable ? ", sRGB via UNORM" : "", mod.presentMode, n, st->inFlight, ci->imageUsage,
                 mod.imageUsage);
    std::lock_guard lk(dd->mtx);
    dd->swapchains[*out] = std::move(st);
  } catch (...) {
    refrakt::log(Level::Error, "swapchain state creation failed; passthrough");
  }
  return VK_SUCCESS;
}

void destroySwapchain(DeviceData* dd, VkSwapchainKHR sc, const VkAllocationCallbacks* alloc) {
  std::shared_ptr<SwapchainState> st;
  {
    std::lock_guard lk(dd->mtx);
    auto it = dd->swapchains.find(sc);
    if (it != dd->swapchains.end()) {
      st = std::move(it->second);
      dd->swapchains.erase(it);
    }
  }
  if (st) {
    std::lock_guard lk(st->mtx);
    st->teardown();
  }
#ifdef REFRAKT_HAVE_LATENCY
  {
    std::lock_guard lk(dd->latencyMtx);
    dd->nv.forgetSwapchain(sc);
  }
#endif
  dd->DestroySwapchainKHR(dd->device, sc, alloc);
}

VkImageUsageFlags swapchainUsage(DeviceData* dd, VkSwapchainKHR sc) {
  std::lock_guard lk(dd->mtx);
  auto it = dd->swapchains.find(sc);
  return it != dd->swapchains.end() && it->second ? it->second->usage : 0;
}

void destroyAllSwapchainState(DeviceData* dd) {
  std::unordered_map<VkSwapchainKHR, std::shared_ptr<SwapchainState>> all;
  {
    std::lock_guard lk(dd->mtx);
    all.swap(dd->swapchains);
  }
  for (auto& [sc, st] : all) {
    std::lock_guard lk(st->mtx);
    st->failed = true;  // a present thread still holding a reference must not set it up again
    st->teardown();
  }
}

void releaseLostDevice(DeviceData* dd, VkQueue queue) {
  if (!dd->lost || dd->released.exchange(true)) return;
  if (refrakt::faultKeepResources()) {
    refrakt::log(Level::Warn, "device lost: REFRAKT_FAULT_KEEP=1, resources kept (old behaviour)");
    return;
  }
  refrakt::log(Level::Warn,
               "device lost or fatal Vulkan error: releasing refrakt's resources on this device (effects, "
               "providers, depth daemon link, optical flow); the app keeps running unprocessed");
  // Our last submits on this queue must be finished before their semaphores and
  // images go (returns at once when the device is really lost). The app's present
  // call we are in gives us the queue (external synchronisation).
  if (queue && dd->vk.QueueWaitIdle) dd->vk.QueueWaitIdle(queue);
  // Swapchain states: chain (effects), providers (depth client: the socket to
  // refraktd closes, so it frees its CUDA import of our exported memory; motion:
  // NVOF sessions + timeline semaphores), resource pool, frames, pipelines. Fence
  // waits in teardown are bounded (1 s each) and return at once on a lost device.
  destroyAllSwapchainState(dd);
  if (dd->mode != Mode::Injector) {
    // The injector keeps its own state until vkDestroyDevice (it may still use
    // the cache from its hooks); post mode has no other user.
    dd->shaders.reset();
#ifdef REFRAKT_HAVE_MOTION
    refrakt::motion::onDeviceDestroyed(dd->device);  // device-level OF state (map entry)
#endif
  }
  refrakt::log(Level::Info, "device resources released; refrakt stays passthrough on this device");
}

namespace {
VkResult queuePresentImpl(DeviceData* dd, VkQueue queue, const VkPresentInfoKHR* info);
}

#ifdef REFRAKT_HAVE_LATENCY
namespace {
// Runs the latency plan once. Fail-open: an NV sleep error or timeout, or a
// gate error or timeout, switches that mechanism off for the device (the
// plan is rebuilt on the next present; NV falls back to the gate).
void pace(DeviceData* dd, VkQueue queue, const latency::Plan& plan, VkSwapchainKHR sc) {
  std::lock_guard lk(dd->latencyMtx);
  if (plan.useLimiter) dd->limiter.waitBeforePresent();
  if (plan.useNvSleep && !dd->nvFailed) {
    const uint64_t timeouts = dd->nv.timeouts();
    const VkResult r = dd->nv.sleep(sc);
    if (dd->nv.timeouts() != timeouts)
      refrakt::log(Level::Warn, "low latency: VK_NV_low_latency2 sleep timed out (%llu so far)",
                   (unsigned long long)dd->nv.timeouts());
    if (r != VK_SUCCESS || dd->nv.timeouts() >= 3) {
      refrakt::log(Level::Warn, "low latency: VK_NV_low_latency2 sleep %s (%d); not used any more on this device",
                   r != VK_SUCCESS ? "failed" : "timed out 3 times", r);
      dd->nvFailed = true;
      ++dd->latencyEpoch;  // re-plan on the next present (falls back to the gate)
    }
  }
  if (plan.useGate && !dd->gateFailed && !dd->gate.afterPresent(queue, gateDepth(), 500'000'000ull)) {
    refrakt::log(Level::Warn, "low latency: queue gate failed or waited > 500 ms; not used any more on this device");
    dd->gateFailed = true;
    ++dd->latencyEpoch;
  }
}
}  // namespace
#endif

VkResult queuePresent(DeviceData* dd, VkQueue queue, const VkPresentInfoKHR* info) {
  const VkResult r = queuePresentImpl(dd, queue, info);
  // Device loss / fatal error seen in this present (or earlier): orderly release,
  // after the present, with no swapchain lock held.
  if (dd->lost && !dd->released.load(std::memory_order_acquire)) releaseLostDevice(dd, queue);
  return r;
}

namespace {
VkResult queuePresentImpl(DeviceData* dd, VkQueue queue, const VkPresentInfoKHR* info) {
  if (dd->lost || info->swapchainCount == 0) return dd->QueuePresentKHR(queue, info);

  uint32_t family = UINT32_MAX;
  {
    std::lock_guard lk(dd->mtx);
    auto it = dd->queueFamily.find(queue);
    if (it != dd->queueFamily.end()) family = it->second;
  }
  if (family == UINT32_MAX) return dd->QueuePresentKHR(queue, info);

  // Reused across presents: no per-frame heap allocation after warm-up.
  struct Job {
    SwapchainState* st;
    Frame* f;
  };
  thread_local std::vector<VkSemaphore> waits;
  thread_local std::vector<VkPipelineStageFlags> stages;
  thread_local std::vector<std::shared_ptr<SwapchainState>> held;
  thread_local std::vector<std::unique_lock<std::mutex>> locks;
  thread_local std::vector<Job> jobs;
  thread_local std::vector<VkSemaphore> sWait, sSignal;
  thread_local std::vector<VkPipelineStageFlags> sStages;
  thread_local std::vector<uint64_t> sWaitVals, sSignalVals;
  waits.clear();
  held.clear();
  locks.clear();
  jobs.clear();

  // Cheap: stat() at most once per second, config copied only when it changed.
  const uint64_t gen = pollConfigGeneration();

  // Pass 1: per swapchain, wait for its slot and record (locks held until submit).
  SwapchainState* first = nullptr;
  for (uint32_t s = 0; s < info->swapchainCount && !dd->lost; ++s) {
    std::shared_ptr<SwapchainState> st;
    {
      std::lock_guard lk(dd->mtx);
      auto it = dd->swapchains.find(info->pSwapchains[s]);
      if (it != dd->swapchains.end()) st = it->second;
    }
    if (!st) continue;
    held.push_back(st);
    std::unique_lock lk(st->mtx);
    if (dd->lost) break;  // released meanwhile by another present thread
    if (!first) first = st.get();
    try {
      if (st->cfgGen != gen || st->latencyEpoch != dd->latencyEpoch.load()) {
        uint64_t g2 = 0;
        refrakt::Config c = pollConfig(&g2);
        st->applyConfig(c, g2);
      }
      st->stats.notePresent();
      ++st->statsData.presents;
      const uint32_t idx = info->pImageIndices[s];
      const bool wanted = st->cfg.enabled && !st->cfg.chain.empty();
      if (st->failed || !wanted || idx >= st->images.size()) {  // passthrough
        st->writeStats();
        continue;
      }
      if (!st->setup(family)) {
        refrakt::log(Level::Warn, "swapchain setup failed or unsupported; passthrough for this swapchain");
        st->teardown();
        st->failed = true;
        st->writeStats();
        continue;
      }
      if (!st->chain->enabled()) {
        st->writeStats();
        continue;
      }
      Frame& f = st->frames[idx];
      VkResult wr = VK_SUCCESS;
      if (f.submitted) {
        wr = dd->vk.WaitForFences(dd->device, 1, &f.fence, VK_TRUE, kFenceTimeoutNs);
        if (wr == VK_SUCCESS) {
          dd->vk.ResetFences(dd->device, 1, &f.fence);
          f.submitted = false;
          if (f.preK >= 0 && st->pre.map) {
            const double total = double(st->extent.width) * st->extent.height;
            inj::preUiFeedback(dd, f.preK, st->pre.map[idx * 4] / total);
            f.preK = -1;
          }
        }
      }
      if (wr == VK_SUCCESS) wr = st->retireOld();
      if (wr == VK_TIMEOUT) {
        refrakt::log(Level::Warn, "fence wait timed out; skipping processing of this frame");
        continue;
      }
      if (wr != VK_SUCCESS) {
        refrakt::log(Level::Error, "vkWaitForFences failed (%d); disabling refrakt on this device", wr);
        dd->lost = true;
        break;
      }
      // Same-frame NVOF split only for a single swapchain per present (planSubmits chains
      // multiple jobs through link semaphores; keep that path unchanged).
      if (!st->record(idx, info->swapchainCount == 1)) {
        st->writeStats();
        continue;
      }
      jobs.push_back({st.get(), &f});
      locks.push_back(std::move(lk));
    } catch (...) {
      refrakt::log(Level::Error, "exception in present processing; swapchain passthrough");
      st->failed = true;
    }
  }

#ifdef REFRAKT_HAVE_MOTION
  // NVOF hand-off of the motion providers (timeline semaphores). Collected once
  // for all jobs: waits go on the first submit, signals on the last.
  thread_local refrakt::motion::SubmitSync msync;
  msync.clear();
  if (!jobs.empty() && !dd->lost) refrakt::motion::collectSubmitSync(dd->device, msync);
#endif
  thread_local std::vector<VkCommandBuffer> sCmds;
  // REFRAKT_FAULT_DEVICE_LOST=N (refrakt/fault.h): the first submit of the Nth
  // processed present reports VK_ERROR_DEVICE_LOST without submitting (mocked).
  bool faultPending = !jobs.empty() && !dd->lost && refrakt::faultDeviceLostNow();
  // One vkQueueSubmit (binary semaphores get value 0 when timeline values are given).
  auto submit = [&](const std::vector<VkCommandBuffer>& cmds, bool timeline, VkFence fence) {
    if (faultPending) {
      faultPending = false;
      refrakt::log(Level::Warn, "fault injection: vkQueueSubmit -> VK_ERROR_DEVICE_LOST (mocked, nothing submitted)");
      return VK_ERROR_DEVICE_LOST;
    }
    VkTimelineSemaphoreSubmitInfo tl{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    tl.waitSemaphoreValueCount = static_cast<uint32_t>(sWaitVals.size());
    tl.pWaitSemaphoreValues = sWaitVals.data();
    tl.signalSemaphoreValueCount = static_cast<uint32_t>(sSignalVals.size());
    tl.pSignalSemaphoreValues = sSignalVals.data();
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    if (timeline) si.pNext = &tl;
    si.waitSemaphoreCount = static_cast<uint32_t>(sWait.size());
    si.pWaitSemaphores = sWait.data();
    si.pWaitDstStageMask = sStages.data();
    si.commandBufferCount = static_cast<uint32_t>(cmds.size());
    si.pCommandBuffers = cmds.data();
    si.signalSemaphoreCount = static_cast<uint32_t>(sSignal.size());
    si.pSignalSemaphores = sSignal.data();
    return dd->vk.QueueSubmit(queue, 1, &si, fence);
  };

  // Pass 2: submit. Every submit is ordered after the app's wait semaphores:
  // job 0 waits on them, job j waits on job j-1's link semaphore.
  const auto plan = planSubmits(jobs.size());
  bool submittedAll = !jobs.empty();
  for (size_t j = 0; j < jobs.size(); ++j) {
    SwapchainState* st = jobs[j].st;
    Frame& f = *jobs[j].f;
    if (dd->lost) {
      submittedAll = false;
      break;
    }
    sWait.clear(); sStages.clear(); sWaitVals.clear();
    sSignal.clear(); sSignalVals.clear();
    if (plan[j].waitApp)
      for (uint32_t w = 0; w < info->waitSemaphoreCount; ++w) {
        sWait.push_back(info->pWaitSemaphores[w]);
        sStages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        sWaitVals.push_back(0);
      }
    if (plan[j].waitLink) {
      sWait.push_back(jobs[j - 1].f->link);
      sStages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
      sWaitVals.push_back(0);
    }
    sCmds.clear();
    if (f.usePre) sCmds.push_back(f.pre);
    bool timeline = false;
#ifdef REFRAKT_HAVE_MOTION
    // Same-frame NVOF: pre part (copy_in + luma prologues) first, then the OF job
    // (afterPreSubmit), then the main part waiting on it.
    if (plan[j].motionWaits && !msync.preCommandBuffers.empty()) {
      const auto t0 = std::chrono::steady_clock::now();
      for (VkCommandBuffer c : msync.preCommandBuffers) sCmds.push_back(c);
      for (size_t k = 0; k < msync.preWaitSemaphores.size(); ++k) {
        sWait.push_back(msync.preWaitSemaphores[k]);
        sStages.push_back(msync.preWaitStages[k]);
        sWaitVals.push_back(msync.preWaitValues[k]);
      }
      sSignal.assign(msync.preSignalSemaphores.begin(), msync.preSignalSemaphores.end());
      sSignalVals.assign(msync.preSignalValues.begin(), msync.preSignalValues.end());
      VkResult pr = submit(sCmds, true, VK_NULL_HANDLE);
      refrakt::motion::afterPreSubmit(dd->device, pr == VK_SUCCESS, msync);
      if (pr != VK_SUCCESS) {
        refrakt::log(Level::Error, "vkQueueSubmit (pre) failed (%d); disabling refrakt on this device", pr);
        dd->lost = true;
        submittedAll = false;
        break;
      }
      // CPU cost of the split (extra submit + OF submit), logged every 120 frames.
      static thread_local double splitUs = 0;
      static thread_local uint32_t splitN = 0;
      splitUs += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      if (++splitN == 120) {
        refrakt::log(Level::Info, "same-frame motion split: pre submit + OF submit %.1f us/frame (CPU, avg of 120)",
                     splitUs / splitN);
        splitUs = 0;
        splitN = 0;
      }
      // The app's semaphores (and the link) were consumed by the pre submit.
      sWait.clear(); sStages.clear(); sWaitVals.clear();
      sSignal.clear(); sSignalVals.clear();
      sCmds.clear();
      timeline = true;
    }
#endif
    sCmds.push_back(f.cmd);
    sSignal.push_back(f.done);
    sSignalVals.push_back(0);
    if (plan[j].signalLink) {
      sSignal.push_back(f.link);
      sSignalVals.push_back(0);
    }
#ifdef REFRAKT_HAVE_MOTION
    if (plan[j].motionWaits)
      for (size_t k = 0; k < msync.waitSemaphores.size(); ++k) {
        sWait.push_back(msync.waitSemaphores[k]);
        sStages.push_back(msync.waitStages[k]);
        sWaitVals.push_back(msync.waitValues[k]);
        timeline = true;
      }
    if (plan[j].motionSignals)
      for (size_t k = 0; k < msync.signalSemaphores.size(); ++k) {
        sSignal.push_back(msync.signalSemaphores[k]);
        sSignalVals.push_back(msync.signalValues[k]);
        timeline = true;
      }
#endif
    VkResult sr = submit(sCmds, timeline, f.fence);
    if (sr != VK_SUCCESS) {
      refrakt::log(Level::Error, "vkQueueSubmit failed (%d); disabling refrakt on this device", sr);
      dd->lost = true;
      submittedAll = false;
      // Earlier jobs signalled done/link semaphores that nobody will wait on:
      // the device is passthrough from now on, so they are never reused.
      break;
    }
    f.submitted = true;
    f.serial = st->frameIndex - 1;  // record() already advanced frameIndex
    if (st->dump && st->dump->pending())
      st->dump->finish(f.fence, f.serial, st->hdr.space, st->chain ? st->chain->activeNames() : std::vector<std::string>{});
    ++st->statsData.processed;
    waits.push_back(f.done);
    st->writeStats();
  }
#ifdef REFRAKT_HAVE_MOTION
  if (!jobs.empty()) refrakt::motion::afterSubmit(dd->device, submittedAll);
#endif
  locks.clear();

  // Latency hooks (once per present, first swapchain decides). Post mode paces
  // before the present (gamescope's composite); injector after it, i.e. before
  // the game's next input sample, so the frame just presented is not delayed.
#ifdef REFRAKT_HAVE_LATENCY
  latency::Plan lplan;
  VkSwapchainKHR lsc = VK_NULL_HANDLE;
  if (first) {
    lplan = first->plan;
    lsc = first->sc;
    if (lplan.useLimiter && first->limiterTarget != lplan.limiterFps) {
      std::lock_guard lk(dd->latencyMtx);
      dd->limiter.setTarget(lplan.limiterFps);
      first->limiterTarget = lplan.limiterFps;
    }
    if (!lplan.afterPresent && !dd->lost) pace(dd, queue, lplan, lsc);
  }
  // Reflex markers around the present (injector + NV sleep): the driver's
  // low-latency mode needs frame boundaries; the game's own submits are not
  // visible here, so simulation/render are approximated by the present.
  uint64_t markerId = 0;
  if (first && lplan.useNvSleep && lplan.afterPresent && nvMarkers()) {
    markerId = presentIdOf(info);
    if (!markerId) markerId = ++dd->nvMarkerId;
    std::lock_guard lk(dd->latencyMtx);
    dd->nv.marker(lsc, markerId, VK_LATENCY_MARKER_SIMULATION_END_NV);
    dd->nv.marker(lsc, markerId, VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
    dd->nv.marker(lsc, markerId, VK_LATENCY_MARKER_RENDERSUBMIT_END_NV);
    dd->nv.marker(lsc, markerId, VK_LATENCY_MARKER_PRESENT_START_NV);
  }
#endif

  // Nothing submitted: the app semaphores are untouched, present as-is. Once
  // job 0 went through, they are consumed and the present waits on ours.
  VkResult r;
#ifdef REFRAKT_HAVE_LATENCY
  const int64_t tPresentCall = dd->frameLog.ready() ? latency::monotonicNowNs() : 0;
#endif
  if (waits.empty()) {
    r = dd->QueuePresentKHR(queue, info);
  } else {
    VkPresentInfoKHR pi = *info;
    pi.waitSemaphoreCount = static_cast<uint32_t>(waits.size());
    pi.pWaitSemaphores = waits.data();
    r = dd->QueuePresentKHR(queue, &pi);
  }
  if (r == VK_ERROR_DEVICE_LOST) dd->lost = true;
  held.clear();
#ifdef REFRAKT_HAVE_LATENCY
  if (markerId) {
    std::lock_guard lk(dd->latencyMtx);
    dd->nv.marker(lsc, markerId, VK_LATENCY_MARKER_PRESENT_END_NV);
  }
  if (first && lplan.afterPresent && !dd->lost) pace(dd, queue, lplan, lsc);
  if (markerId) {
    std::lock_guard lk(dd->latencyMtx);
    dd->nv.marker(lsc, markerId + 1, VK_LATENCY_MARKER_SIMULATION_START_NV);
  }
  if (tPresentCall && !dd->lost) dd->frameLog.afterPresent(queue, tPresentCall, latency::monotonicNowNs());
#endif
  return r;
}

}  // namespace

}  // namespace refrakt::layer
