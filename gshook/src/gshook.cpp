// SPDX-License-Identifier: MIT-0
// librefrakt_gamescope.so: refrakt's effect chain inside gamescope's own Vulkan
// composite (soft-fork patch 0002, ABI include/refrakt/gamescope_hook.h).
//
// Per hooked frame, recorded into gamescope's composite command buffer (compute queue):
//   copy_in : game layer (sampled, raw view) -> color (RGBA16F) + input[parity]
//   core Chain::recordFrame(ctx{color, colorPrev = input[!parity], source = input[parity]})
//   copy_out: color -> gamescope's output texture (storage), which gamescope then
//             composites as the base layer, under overlays and the cursor.
// gamescope bounds hooked frames in flight to RefraktGsInit::framesInFlight, so
// per-frame descriptor sets and retired images are recycled after that many frames.
// No fences, no CPU waits of our own. Any failure -> return 0 (gamescope
// composites the untouched game layer).
//
// NVIDIA optical flow (motion provider, backend nvof|auto) needs soft-fork patch
// 0008: refrakt_gs_patch_device() adds VK_NV_optical_flow + an OF queue to
// gamescope's vkCreateDevice, and the composite submit carries the motion
// provider's timeline waits/signals (RefraktGsSync) -> refrakt_gs_submitted().
// Same-frame (REFRAKT_MOTION_SAMEFRAME, default 1): copy_in + the provider's luma
// prologue go into one submit of our own on gamescope's queue, made inside
// refrakt_gs_process before gamescope's composite submit; the OF job runs between
// the two. Without 0008 the compute fallback is used.
//
// ReShade .fx effects (render passes, draws) fault on gamescope's compute-only
// composite queue (NVIDIA, Xid 13). refrakt_gs_patch_device() also adds one
// graphics queue for the hook; with fx: effects in the chain, copy_in + the whole
// chain run in a hook command buffer on it (waits on the game layer's acquire
// point, signals gfx.tl), and gamescope's composite buffer keeps copy_out and
// waits on gfx.tl through RefraktGsSync. Same frame, no CPU wait. The work images
// are shared (CONCURRENT) by both queue families. With same-frame NVOF in fx mode
// the split happens on the graphics queue: pre submit [copy_in + luma prologue]
// (waits on the acquire point), OF job, then the chain submit (waits on OF).
#include "gshook_logic.h"

#include <refrakt/chain.h>
#include <refrakt/config.h>
#include <refrakt/dispatch.h>
#include <refrakt/effect.h>
#include <refrakt/fault.h>
#include <refrakt/gamescope_hook.h>
#include <refrakt/log.h>
#include <refrakt/profile.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>
#include <refrakt/stats.h>

#ifdef REFRAKT_HAVE_MOTION
#include <refrakt/motion/motion_layer.h>
#endif
#ifdef REFRAKT_HAVE_ANALYSIS
#include <refrakt_analysis/analysis.h>
#endif
#ifdef REFRAKT_HAVE_FX
#include <refrakt_fx/fx_effect.h>
#endif
#ifdef REFRAKT_HAVE_DEPTH
#include "vk_glue.h"
#endif

#include "gs_copy_in.h"
#include "gs_copy_out_rgb10a2.h"
#include "gs_copy_out_rgba16f.h"
#include "gs_copy_out_rgba8.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <vector>

#define RGS_EXPORT extern "C" __attribute__((visibility("default")))

namespace refrakt::gshook {
namespace {

constexpr VkFormat kWork = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr uint32_t kRing = 8;  // descriptor ring; >= framesInFlight (clamped below)

struct OwnedImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
};

// Ring of kRing hook-owned command buffers on one queue family; each reuse is
// guarded by the ring's own timeline (value n = submit n retired; gamescope only
// bounds frames whose processing succeeded, the wait is normally already satisfied).
struct CmdRing {
  VkCommandPool pool = VK_NULL_HANDLE;
  std::array<VkCommandBuffer, kRing> cmds{};
  VkSemaphore tl = VK_NULL_HANDLE;
  uint64_t count = 0;  // submits made
};

struct State {
  VkInstance instance = VK_NULL_HANDLE;
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  uint32_t family = 0;
  uint32_t inFlight = 4;
  bool graphicsQueue = false;  // gamescope's composite queue is compute-only on NVIDIA
  VkQueue queue = VK_NULL_HANDLE;  // gamescope's composite queue (pre submits of the split)
  // NVOF (patch 0008): device created with the optical-flow patch.
  bool nvof = false;
  bool wantedComposite = true;  // last refrakt_gs_wants_composite answer (log on change)
  bool syncPending = false;   // collectSubmitSync done, afterSubmit due (refrakt_gs_submitted)
  int splitLogged = -1;       // last logged split state (-1 none)
  CmdRing pre;  // pre submits of the split on gamescope's queue
  // .fx (ReShade) effects in post mode: the hook's own graphics queue (added to
  // gamescope's device by refrakt_gs_patch_device). With fx: effects in the chain,
  // copy-in + the whole chain go into a hook command buffer on it; gamescope's
  // composite buffer keeps copy-out and waits on gfx.tl (RefraktGsSync).
  uint32_t gfxFamily = UINT32_MAX;
  VkQueue gfxQueue = VK_NULL_HANDLE;
  CmdRing gfx;     // copy-in (unless split) + chain, signals gfx.tl for the composite
  CmdRing gfxPre;  // fx + same-frame NVOF: copy-in + luma prologue before gfx
  bool fxChain = false;  // configured chain has fx: effects
  bool fxMode = false;   // chain runs on gfxQueue
  int fxLogged = -1;
  DeviceDispatch vk{};
  VkPhysicalDeviceMemoryProperties memProps{};

  std::unique_ptr<ShaderCache> shaders;
  std::unique_ptr<ResourcePool> rpool;
  std::unique_ptr<ProviderSet> providers;
  std::unique_ptr<Chain> chain;
  std::unique_ptr<LayeredConfigWatcher> watcher;
  uint64_t cfgGen = 0;

  VkSampler sampler = VK_NULL_HANDLE;
  VkDescriptorSetLayout inDsl = VK_NULL_HANDLE, outDsl = VK_NULL_HANDLE;
  VkPipelineLayout inPl = VK_NULL_HANDLE, outPl = VK_NULL_HANDLE;
  VkDescriptorPool descPool = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kRing> inSet{}, outSet{};
  std::map<uint32_t, VkPipeline> pipes;  // key: (out variant << 8) | (transfer << 1) | in/out

  VkExtent2D extent{0, 0};
  OwnedImage color, input[2];
  bool imagesInitialised = false, historyValid = false;
  uint32_t parity = 0;
  std::vector<std::pair<uint64_t, OwnedImage>> retired;  // (destroy at frame, image)
  // Chain + providers + pool of the other queue mode (fx on/off switch): their
  // resources belong to the other queue family; destroyed once out of flight.
  struct RetiredChain {
    uint64_t at = 0;
    std::unique_ptr<ResourcePool> rpool;  // declared first: destroyed last
    std::unique_ptr<ProviderSet> providers;
    std::unique_ptr<Chain> chain;
  };
  std::vector<RetiredChain> retiredChains;

  uint64_t frameIndex = 0;
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now(), tLast = t0;
  StatsWriter stats;
  Stats statsData;
  std::chrono::steady_clock::time_point lastStats{};
  bool failed = false;
  // Fatal error / device loss: after the frames that may still use our objects
  // have retired (failCalls > inFlight + 2 composites), everything that holds
  // GPU memory or other processes' resources is released (releaseFailed()).
  bool lost = false;      // a call of ours returned VK_ERROR_DEVICE_LOST (or fault injection)
  bool released = false;
  uint32_t failCalls = 0;

  // REFRAKT_GS_DUMP=DIR (+ REFRAKT_GS_DUMP_AT=N, default 300): once, the game
  // layer before (source) and after the chain (color) of hooked frame N as
  // 16-bit PPMs in DIR (QA; gamescope's own screenshots bypass the hook).
  // REFRAKT_GS_DUMP_COUNT=K (default 1, max 64): K consecutive hooked frames,
  // written as before_NNN.ppm / after_NNN.ppm (temporal-effect evaluation).
  struct Dump {
    std::string dir;
    uint64_t at = 300, readyAt = 0;
    uint32_t count = 1, taken = 0;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkExtent2D ext{};
    bool recorded = false, done = false;
  } dump;
};

State* g = nullptr;  // leaked on purpose: gamescope exits without tearing Vulkan down
std::mutex g_mtx;

// Graphics queue for .fx effects, added to gamescope's vkCreateDevice (patch 0010's
// refrakt_gs_patch_device, after the motion patch). REFRAKT_GS_FX_QUEUE=0: not added.
struct GfxPatch {
  VkDeviceCreateInfo ci{};
  std::vector<VkDeviceQueueCreateInfo> queues;
  std::vector<std::vector<float>> prios;
  GfxQueueRequest req;
  bool applied = false;  // last patch_device returned our create info
  bool ok = false;       // device created with it
  VkDevice device = VK_NULL_HANDLE;
} g_gfx;

const VkDeviceCreateInfo* patchGfxQueue(VkInstance instance, PFN_vkGetInstanceProcAddr gipa, VkPhysicalDevice phys,
                                        const VkDeviceCreateInfo* in) {
  g_gfx.applied = g_gfx.ok = false;
  if (const char* e = std::getenv("REFRAKT_GS_FX_QUEUE"); e && *e == '0') return in;
  auto qfp = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
      gipa(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
  if (!qfp || !in->queueCreateInfoCount) return in;
  uint32_t n = 0;
  qfp(phys, &n, nullptr);
  std::vector<VkQueueFamilyProperties> fams(n);
  qfp(phys, &n, fams.data());
  // gamescope's composite family: the compute family without graphics it asks for
  uint32_t comp = UINT32_MAX;
  for (uint32_t i = 0; i < in->queueCreateInfoCount; ++i) {
    const uint32_t f = in->pQueueCreateInfos[i].queueFamilyIndex;
    if (f < n && (fams[f].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(fams[f].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
      comp = f;
      break;
    }
  }
  if (comp == UINT32_MAX) return in;  // composite queue can do graphics already
  g_gfx.queues.assign(in->pQueueCreateInfos, in->pQueueCreateInfos + in->queueCreateInfoCount);
  g_gfx.req = {};
  if (!addGraphicsQueue(g_gfx.queues, g_gfx.prios, fams.data(), n, comp, g_gfx.req)) {
    log(Level::Info, "gamescope hook: no free graphics queue for .fx effects (they are skipped in post mode)");
    return in;
  }
  g_gfx.ci = *in;
  g_gfx.ci.queueCreateInfoCount = static_cast<uint32_t>(g_gfx.queues.size());
  g_gfx.ci.pQueueCreateInfos = g_gfx.queues.data();
  g_gfx.applied = true;
  log(Level::Info, "gamescope hook: vkCreateDevice + graphics queue %u.%u for .fx effects", g_gfx.req.family,
      g_gfx.req.index);
  return &g_gfx.ci;
}

#ifdef REFRAKT_HAVE_MOTION
// NVOF device patch of gamescope's vkCreateDevice (patch 0008), applied before
// refrakt_gs_init. Only for backend nvof|auto (same rule as the layer).
motion::DeviceCreatePatch g_mpatch;
bool g_mpatchOffered = false;  // gamescope called refrakt_gs_patch_device (patch 0008)
bool g_mpatchWanted = false;   // backend nvof|auto
bool g_mpatchOk = false;
VkDevice g_mpatchDevice = VK_NULL_HANDLE;

bool wantMotionNvof() {
  std::optional<std::string> b;
  if (auto c = loadConfigFile(defaultConfigPath())) b = c->get("provider.motion", "backend");
  return motion::parseBackendChoice(std::getenv("REFRAKT_MOTION_BACKEND"), b ? b->c_str() : nullptr) !=
         motion::BackendChoice::Compute;
}
#endif

#ifdef REFRAKT_HAVE_DEPTH
// What the depth provider needs about gamescope's device (vk_glue.h), filled
// once in refrakt_gs_init. gamescope always enables VK_KHR_external_memory_fd
// (rendervulkan.cpp, needed for its dma-buf imports), so the OPAQUE_FD
// exchange with refraktd works; the provider falls back to shm otherwise.
depth::VkHost g_depthHost;
bool g_depthHostOk = false;

void fillDepthHost(const RefraktGsInit& info, const VkPhysicalDeviceMemoryProperties& memProps) {
  depth::VkHost h;
  h.getDeviceProcAddr = info.getDeviceProcAddr;
  h.memProps = memProps;
  auto props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
      info.getInstanceProcAddr(info.instance, "vkGetPhysicalDeviceProperties2"));
  if (!props2)
    props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        info.getInstanceProcAddr(info.instance, "vkGetPhysicalDeviceProperties2KHR"));
  if (props2) {
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    props2(info.physicalDevice, &p2);
    std::memcpy(h.deviceUUID, id.deviceUUID, sizeof h.deviceUUID);
    h.vendorID = p2.properties.vendorID;
  } else {
    log(Level::Warn, "gamescope hook: vkGetPhysicalDeviceProperties2 missing; depth GPU match unchecked");
  }
  h.externalMemoryFd = info.getDeviceProcAddr(info.device, "vkGetMemoryFdKHR") != nullptr;
  g_depthHost = h;
  g_depthHostOk = true;
}
#endif

const char* processName() {
#ifdef __GLIBC__
  return program_invocation_short_name ? program_invocation_short_name : "";
#else
  return "";
#endif
}

void applyModuleConfig([[maybe_unused]] const Config& c) {
#ifdef REFRAKT_HAVE_FX
  auto it = c.sections.find("fx");
  fx::applyFxConfig(it != c.sections.end() ? it->second : std::map<std::string, std::string>{});
#endif
}

void pollConfig(State& s) {
  if (!s.chain) return;  // released after a fatal error
  bool changed = false;
  if (!s.watcher) {
    s.watcher = std::make_unique<LayeredConfigWatcher>(
        defaultConfigPath(), profileCandidates(profileIdentityFromEnv(processName())));
    changed = true;
  } else if (s.watcher->poll()) {
    changed = true;
    log(Level::Info, "config reloaded from %s", s.watcher->path().c_str());
  }
  if (!changed) return;
  for (auto& w : s.watcher->warnings()) log(Level::Warn, "config: %s", w.c_str());
  applyModuleConfig(s.watcher->current());
  s.chain->configure(s.watcher->current());
  const auto chainStr = s.watcher->current().get("general", "chain");
  s.fxChain = chainStr && chainNeedsGraphics(*chainStr);
  ++s.cfgGen;
}

void destroyImage(State& s, OwnedImage& im) {
  if (im.view) s.vk.DestroyImageView(s.device, im.view, nullptr);
  if (im.image) s.vk.DestroyImage(s.device, im.image, nullptr);
  if (im.memory) s.vk.FreeMemory(s.device, im.memory, nullptr);
  im = {};
}

bool createWorkImage(State& s, OwnedImage& im) {
  VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ici.imageType = VK_IMAGE_TYPE_2D;
  ici.format = kWork;
  ici.extent = {s.extent.width, s.extent.height, 1};
  ici.mipLevels = 1;
  ici.arrayLayers = 1;
  ici.samples = VK_SAMPLE_COUNT_1_BIT;
  ici.tiling = VK_IMAGE_TILING_OPTIMAL;
  ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
              VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  // fx mode: written on the hook's graphics queue, read by copy-out on gamescope's
  // compute queue: shared by both families, no ownership transfers
  const uint32_t fams[2] = {s.family, s.gfxFamily};
  if (s.gfxQueue && s.gfxFamily != s.family) {
    ici.sharingMode = VK_SHARING_MODE_CONCURRENT;
    ici.queueFamilyIndexCount = 2;
    ici.pQueueFamilyIndices = fams;
  }
  if (s.vk.CreateImage(s.device, &ici, nullptr, &im.image) != VK_SUCCESS) return false;
  VkMemoryRequirements req{};
  s.vk.GetImageMemoryRequirements(s.device, im.image, &req);
  uint32_t type = UINT32_MAX;
  for (uint32_t i = 0; i < s.memProps.memoryTypeCount; ++i)
    if ((req.memoryTypeBits & (1u << i)) &&
        (s.memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
      type = i;
      break;
    }
  if (type == UINT32_MAX) return false;
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = type;
  if (s.vk.AllocateMemory(s.device, &mai, nullptr, &im.memory) != VK_SUCCESS) return false;
  if (s.vk.BindImageMemory(s.device, im.image, im.memory, 0) != VK_SUCCESS) return false;
  VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vci.image = im.image;
  vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vci.format = kWork;
  vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  return s.vk.CreateImageView(s.device, &vci, nullptr, &im.view) == VK_SUCCESS;
}

// (Re)creates the work images for a new game-layer size. Old ones are destroyed
// once every frame that may use them has retired.
bool ensureImages(State& s, VkExtent2D e) {
  if (s.color.image && e.width == s.extent.width && e.height == s.extent.height) return true;
  for (OwnedImage* im : {&s.color, &s.input[0], &s.input[1]})
    if (im->image) s.retired.emplace_back(s.frameIndex + s.inFlight, std::exchange(*im, {}));
  s.extent = e;
  s.imagesInitialised = s.historyValid = false;
  s.parity = 0;
  if (!createWorkImage(s, s.color) || !createWorkImage(s, s.input[0]) || !createWorkImage(s, s.input[1]))
    return false;
  s.chain->resize(e);
  log(Level::Info, "gamescope hook: game layer %ux%u", e.width, e.height);
  return true;
}

void destroyRetired(State& s) {
  for (size_t i = 0; i < s.retiredChains.size();) {
    if (s.retiredChains[i].at <= s.frameIndex) {
      State::RetiredChain dead = std::move(s.retiredChains[i]);
      s.retiredChains.erase(s.retiredChains.begin() + static_cast<long>(i));
      dead.chain.reset();
      dead.providers.reset();
      dead.rpool.reset();
    } else {
      ++i;
    }
  }
  for (size_t i = 0; i < s.retired.size();) {
    if (s.retired[i].first <= s.frameIndex) {
      destroyImage(s, s.retired[i].second);
      s.retired[i] = std::move(s.retired.back());
      s.retired.pop_back();
    } else {
      ++i;
    }
  }
}

VkPipeline pipeline(State& s, bool in, CopyOut variant, int32_t transfer, bool clamp) {
  const uint32_t key = (uint32_t(variant) << 8) | (uint32_t(transfer) << 2) | (clamp ? 2u : 0u) | (in ? 1u : 0u);
  if (auto it = s.pipes.find(key); it != s.pipes.end()) return it->second;
  std::span<const uint32_t> spirv;
  if (in) spirv = gs_copy_in;
  else if (variant == CopyOut::Rgba8) spirv = gs_copy_out_rgba8;
  else if (variant == CopyOut::Rgb10a2) spirv = gs_copy_out_rgb10a2;
  else spirv = gs_copy_out_rgba16f;
  VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smi.codeSize = spirv.size_bytes();
  smi.pCode = spirv.data();
  VkShaderModule mod = VK_NULL_HANDLE;
  if (s.vk.CreateShaderModule(s.device, &smi, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
  struct {
    VkBool32 clamp;
    int32_t transfer;  // hdr_transfer.glsl kTransfer
  } sd{clamp ? VK_TRUE : VK_FALSE, transfer};
  VkSpecializationMapEntry me[2] = {{0, 0, sizeof(VkBool32)}, {1, sizeof(VkBool32), sizeof(int32_t)}};
  VkSpecializationInfo spec{2, me, sizeof(sd), &sd};
  VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpi.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpi.stage.module = mod;
  cpi.stage.pName = "main";
  cpi.stage.pSpecializationInfo = &spec;
  cpi.layout = in ? s.inPl : s.outPl;
  VkPipeline p = VK_NULL_HANDLE;
  if (s.vk.CreateComputePipelines(s.device, s.shaders->vkCache(), 1, &cpi, nullptr, &p) != VK_SUCCESS)
    p = VK_NULL_HANDLE;
  s.vk.DestroyShaderModule(s.device, mod, nullptr);
  if (p) s.pipes[key] = p;
  return p;
}

bool setupStatic(State& s) {
  VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sci.magFilter = sci.minFilter = VK_FILTER_NEAREST;
  sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  if (s.vk.CreateSampler(s.device, &sci, nullptr, &s.sampler) != VK_SUCCESS) return false;

  VkDescriptorSetLayoutBinding ib[3] = {
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &s.sampler},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
  VkDescriptorSetLayoutBinding ob[2] = {
      {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
  VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dci.bindingCount = 3;
  dci.pBindings = ib;
  if (s.vk.CreateDescriptorSetLayout(s.device, &dci, nullptr, &s.inDsl) != VK_SUCCESS) return false;
  dci.bindingCount = 2;
  dci.pBindings = ob;
  if (s.vk.CreateDescriptorSetLayout(s.device, &dci, nullptr, &s.outDsl) != VK_SUCCESS) return false;
  VkPipelineLayoutCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pci.setLayoutCount = 1;
  pci.pSetLayouts = &s.inDsl;
  if (s.vk.CreatePipelineLayout(s.device, &pci, nullptr, &s.inPl) != VK_SUCCESS) return false;
  pci.pSetLayouts = &s.outDsl;
  if (s.vk.CreatePipelineLayout(s.device, &pci, nullptr, &s.outPl) != VK_SUCCESS) return false;

  VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kRing},
                                {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kRing * 4}};
  VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dpi.maxSets = kRing * 2;
  dpi.poolSizeCount = 2;
  dpi.pPoolSizes = ps;
  if (s.vk.CreateDescriptorPool(s.device, &dpi, nullptr, &s.descPool) != VK_SUCCESS) return false;
  for (uint32_t i = 0; i < kRing; ++i) {
    VkDescriptorSetLayout l[2] = {s.inDsl, s.outDsl};
    VkDescriptorSet sets[2];
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = s.descPool;
    ai.descriptorSetCount = 2;
    ai.pSetLayouts = l;
    if (s.vk.AllocateDescriptorSets(s.device, &ai, sets) != VK_SUCCESS) return false;
    s.inSet[i] = sets[0];
    s.outSet[i] = sets[1];
  }
  return true;
}

void barrier(State& s, VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags srcA,
             VkPipelineStageFlags dst, VkAccessFlags dstA) {
  VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  m.srcAccessMask = srcA;
  m.dstAccessMask = dstA;
  s.vk.CmdPipelineBarrier(cmd, src, dst, 0, 1, &m, 0, nullptr, 0, nullptr);
}

void imageInit(State& s, VkCommandBuffer cmd, VkImage img) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = img;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  s.vk.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                          0, nullptr, 0, nullptr, 1, &b);
}

void writeStats(State& s) {
  const auto now = std::chrono::steady_clock::now();
  s.stats.notePresent(now);
  if (now - s.lastStats < std::chrono::seconds(1)) return;
  s.lastStats = now;
  Stats& d = s.statsData;
  if (!s.chain) {  // released after a fatal error / device loss
    d = Stats{};
    d.mode = "gamescope";
    d.warnings.push_back(s.lost ? "gamescope hook: device lost; refrakt resources released (fail-open)"
                                : "gamescope hook: processing disabled after an error; resources released (fail-open)");
    s.stats.maybeWrite(d, now);
    return;
  }
  d.enabled = s.chain->enabled();
  d.mode = "gamescope";
  d.profile = s.watcher ? s.watcher->activeProfile() : std::string();
  d.width = s.extent.width;
  d.height = s.extent.height;
  d.gpuPasses.clear();
  d.gpuTotalMs = 0;
  for (auto& [name, ms] : s.chain->timer().results()) {
    if (name == "total") d.gpuTotalMs = ms;
    else d.gpuPasses.emplace_back(name, ms);
  }
  d.chain = s.chain->activeNames();
  d.warnings = s.chain->statusWarnings();
  if (s.failed) d.warnings.push_back("gamescope hook: processing disabled (fail-open)");
  d.governorJson = s.chain->governorJson();
  d.fpsTargetJson = s.chain->fpsTargetJson();
  d.depthSource.clear();
  d.motionSource.clear();
  if (s.providers) {
    const refrakt::Provider* dp = s.providers->get("depth");
    const refrakt::Provider* mp = s.providers->get("motion");
    if (dp) d.depthSource = refrakt::depthSourceName(refrakt::depthSourceOf(dp));
    if (mp) d.motionSource = refrakt::motionSourceName(refrakt::motionSourceOf(mp), mp->output() != nullptr);
  }
  s.stats.maybeWrite(d, now);
}

uint16_t halfToU16(uint16_t h) {
  const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
  float v;
  if (h & 0x8000) return 0;
  if (e == 0) v = std::ldexp(float(m), -24);
  else if (e == 31) v = 1.f;
  else v = std::ldexp(float(m | 0x400), int(e) - 25);
  v = v < 0 ? 0 : v > 1 ? 1 : v;
  return uint16_t(v * 65535.f + 0.5f);
}

// Records copies of source + color into a host buffer (frame dump.at).
void dumpRecord(State& s, VkCommandBuffer cmd, VkImage source, VkImage color, VkExtent2D e) {
  auto& d = s.dump;
  const VkDeviceSize one = VkDeviceSize(e.width) * e.height * 8;
  if (d.buf) {  // later frames of a multi-frame dump: same buffer, next slot pair
    if (e.width != d.ext.width || e.height != d.ext.height) {
      d.count = d.taken;  // size changed mid-dump: keep what we have
    } else {
      VkImage imgs[2] = {source, color};
      for (int k = 0; k < 2; ++k) {
        VkBufferImageCopy r{};
        r.bufferOffset = one * (2 * d.taken + k);
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {e.width, e.height, 1};
        s.vk.CmdCopyImageToBuffer(cmd, imgs[k], VK_IMAGE_LAYOUT_GENERAL, d.buf, 1, &r);
      }
      ++d.taken;
    }
    if (d.taken >= d.count) {
      d.recorded = true;
      d.readyAt = s.frameIndex + s.inFlight + 2;
    }
    return;
  }
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = one * 2 * d.count;
  bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (s.vk.CreateBuffer(s.device, &bi, nullptr, &d.buf) != VK_SUCCESS) {
    d.done = true;
    return;
  }
  VkMemoryRequirements req{};
  s.vk.GetBufferMemoryRequirements(s.device, d.buf, &req);
  uint32_t type = UINT32_MAX;
  const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  for (uint32_t i = 0; i < s.memProps.memoryTypeCount; ++i)
    if ((req.memoryTypeBits & (1u << i)) && (s.memProps.memoryTypes[i].propertyFlags & want) == want) {
      type = i;
      break;
    }
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = type;
  if (type == UINT32_MAX || s.vk.AllocateMemory(s.device, &mai, nullptr, &d.mem) != VK_SUCCESS ||
      s.vk.BindBufferMemory(s.device, d.buf, d.mem, 0) != VK_SUCCESS) {
    d.done = true;
    return;
  }
  VkImage imgs[2] = {source, color};
  for (int k = 0; k < 2; ++k) {
    VkBufferImageCopy r{};
    r.bufferOffset = one * k;
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {e.width, e.height, 1};
    s.vk.CmdCopyImageToBuffer(cmd, imgs[k], VK_IMAGE_LAYOUT_GENERAL, d.buf, 1, &r);
  }
  d.ext = e;
  d.taken = 1;
  d.recorded = d.taken >= d.count;
  d.readyAt = s.frameIndex + s.inFlight + 2;
  log(Level::Info, "gamescope hook: dump of frame %llu recorded", (unsigned long long)s.frameIndex);
}

void dumpWrite(State& s) {
  auto& d = s.dump;
  d.done = true;
  void* p = nullptr;
  if (s.vk.MapMemory(s.device, d.mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) return;
  const size_t n = size_t(d.ext.width) * d.ext.height;
  const char* names[2] = {"before", "after"};
  for (uint32_t j = 0; j < 2 * d.taken; ++j) {
    const int k = int(j & 1u);
    const uint16_t* src = static_cast<const uint16_t*>(p) + n * 4 * j;
    char idx[16] = "";
    if (d.count > 1) std::snprintf(idx, sizeof idx, "_%03u", j / 2);
    std::string path = d.dir + "/" + names[k] + idx + ".ppm";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) continue;
    std::fprintf(f, "P6\n%u %u\n65535\n", d.ext.width, d.ext.height);
    std::vector<uint8_t> row(size_t(d.ext.width) * 6);
    for (uint32_t y = 0; y < d.ext.height; ++y) {
      for (uint32_t x = 0; x < d.ext.width; ++x)
        for (int c = 0; c < 3; ++c) {
          const uint16_t v = halfToU16(src[(size_t(y) * d.ext.width + x) * 4 + c]);
          row[x * 6 + c * 2] = uint8_t(v >> 8);
          row[x * 6 + c * 2 + 1] = uint8_t(v & 0xff);
        }
      std::fwrite(row.data(), 1, row.size(), f);
    }
    std::fclose(f);
  }
  s.vk.UnmapMemory(s.device, d.mem);
  log(Level::Info, "gamescope hook: dump written to %s/{before,after}.ppm", d.dir.c_str());
}

VkCommandBuffer beginRingCmd(State& s, CmdRing& g, uint32_t family) {
  if (!g.tl) {
    VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
    if (!s.vk.WaitSemaphores || s.vk.CreateSemaphore(s.device, &sci, nullptr, &g.tl) != VK_SUCCESS) {
      g.tl = VK_NULL_HANDLE;
      return VK_NULL_HANDLE;
    }
  }
  if (!g.pool) {
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    if (s.vk.CreateCommandPool(s.device, &pci, nullptr, &g.pool) != VK_SUCCESS) {
      g.pool = VK_NULL_HANDLE;
      return VK_NULL_HANDLE;
    }
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = g.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = kRing;
    if (s.vk.AllocateCommandBuffers(s.device, &ai, g.cmds.data()) != VK_SUCCESS) {
      s.vk.DestroyCommandPool(s.device, g.pool, nullptr);
      g.pool = VK_NULL_HANDLE;
      return VK_NULL_HANDLE;
    }
  }
  if (g.count >= kRing) {
    const uint64_t v = g.count - kRing + 1;
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &g.tl;
    wi.pValues = &v;
    const VkResult wr = s.vk.WaitSemaphores(s.device, &wi, 1000000000ull);
    if (wr != VK_SUCCESS) {
      if (wr == VK_ERROR_DEVICE_LOST && !s.lost) {
        log(Level::Error, "gamescope hook: device lost (vkWaitSemaphores); processing disabled");
        s.failed = s.lost = true;
      }
      return VK_NULL_HANDLE;
    }
  }
  VkCommandBuffer c = g.cmds[g.count % kRing];
  if (s.vk.ResetCommandBuffer(c, 0) != VK_SUCCESS) return VK_NULL_HANDLE;
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  return s.vk.BeginCommandBuffer(c, &bi) == VK_SUCCESS ? c : VK_NULL_HANDLE;
}

#ifdef REFRAKT_HAVE_MOTION
// Queue family ownership of gamescope's imported game layer around the pre submit
// (acquire from FOREIGN/EXTERNAL, release back after copy-in reads it).
void inOwnership(State& s, VkCommandBuffer cmd, const RefraktGsFrame& f, bool acquire) {
  if (f.inSrcQueueFamily == VK_QUEUE_FAMILY_IGNORED) return;
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcAccessMask = 0;
  b.dstAccessMask = acquire ? VK_ACCESS_SHADER_READ_BIT : 0;
  b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b.srcQueueFamilyIndex = acquire ? f.inSrcQueueFamily : s.family;
  b.dstQueueFamilyIndex = acquire ? s.family : f.inSrcQueueFamily;
  b.image = f.inImage;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  s.vk.CmdPipelineBarrier(cmd, acquire ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          acquire ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                          0, 0, nullptr, 0, nullptr, 1, &b);
}

// The pre part: [copy-in, motion luma prologue...], waits on the game layer's
// acquire point + the provider's pre waits, signals the provider's pre signals.
// On gamescope's queue (ring s.pre), or in fx mode on the hook's graphics queue (s.gfxPre).
VkResult submitPre(State& s, const RefraktGsFrame& f, VkCommandBuffer pre, const motion::SubmitSync& ms,
                   VkQueue queue, CmdRing& ring) {
  std::vector<VkCommandBuffer> cmds{pre};
  cmds.insert(cmds.end(), ms.preCommandBuffers.begin(), ms.preCommandBuffers.end());
  std::vector<VkSemaphore> waits(ms.preWaitSemaphores);
  std::vector<uint64_t> waitVals(ms.preWaitValues);
  std::vector<VkPipelineStageFlags> stages(ms.preWaitStages);
  if (f.inWaitSemaphore) {
    waits.push_back(f.inWaitSemaphore);
    waitVals.push_back(f.inWaitValue);
    stages.push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  }
  std::vector<VkSemaphore> signals(ms.preSignalSemaphores);
  std::vector<uint64_t> signalVals(ms.preSignalValues);
  signals.push_back(ring.tl);
  signalVals.push_back(ring.count + 1);
  VkTimelineSemaphoreSubmitInfo tl{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  tl.waitSemaphoreValueCount = static_cast<uint32_t>(waitVals.size());
  tl.pWaitSemaphoreValues = waitVals.data();
  tl.signalSemaphoreValueCount = static_cast<uint32_t>(signalVals.size());
  tl.pSignalSemaphoreValues = signalVals.data();
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.pNext = &tl;
  si.waitSemaphoreCount = static_cast<uint32_t>(waits.size());
  si.pWaitSemaphores = waits.data();
  si.pWaitDstStageMask = stages.data();
  si.commandBufferCount = static_cast<uint32_t>(cmds.size());
  si.pCommandBuffers = cmds.data();
  si.signalSemaphoreCount = static_cast<uint32_t>(signals.size());
  si.pSignalSemaphores = signals.data();
  const VkResult r = s.vk.QueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
  if (r == VK_SUCCESS) ++ring.count;
  return r;
}

// Main (composite) submit waits/signals into gamescope's RefraktGsSync.
bool exportSync(const motion::SubmitSync& ms, RefraktGsSync& out) {
  return appendSync(out.waitSemaphores, out.waitValues, out.waitCount, ms.waitSemaphores.data(),
                    ms.waitValues.data(), ms.waitSemaphores.size()) &&
         appendSync(out.signalSemaphores, out.signalValues, out.signalCount, ms.signalSemaphores.data(),
                    ms.signalValues.data(), ms.signalSemaphores.size());
}
#endif

// Ownership of gamescope's imported game layer (foreign/external) around copy-in
// on the graphics queue; gamescope's composite buffer acquires it again after us.
void fxOwnership(State& s, VkCommandBuffer cmd, const RefraktGsFrame& f, bool acquire) {
  VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  b.srcAccessMask = 0;
  b.dstAccessMask = acquire ? VK_ACCESS_SHADER_READ_BIT : 0;
  b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
  b.srcQueueFamilyIndex = acquire ? f.inSrcQueueFamily : s.gfxFamily;
  b.dstQueueFamilyIndex = acquire ? s.gfxFamily : f.inSrcQueueFamily;
  b.image = f.inImage;
  b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  s.vk.CmdPipelineBarrier(cmd, acquire ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          acquire ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                          0, 0, nullptr, 0, nullptr, 1, &b);
}

VkResult submitGfx(State& s, VkCommandBuffer c, const std::vector<VkSemaphore>& waits,
                   const std::vector<uint64_t>& waitVals, std::vector<VkSemaphore> signals,
                   std::vector<uint64_t> signalVals) {
  std::vector<VkPipelineStageFlags> stages(waits.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  signals.push_back(s.gfx.tl);
  signalVals.push_back(s.gfx.count + 1);
  VkTimelineSemaphoreSubmitInfo tl{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  tl.waitSemaphoreValueCount = static_cast<uint32_t>(waitVals.size());
  tl.pWaitSemaphoreValues = waitVals.data();
  tl.signalSemaphoreValueCount = static_cast<uint32_t>(signalVals.size());
  tl.pSignalSemaphoreValues = signalVals.data();
  VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  si.pNext = &tl;
  si.waitSemaphoreCount = static_cast<uint32_t>(waits.size());
  si.pWaitSemaphores = waits.data();
  si.pWaitDstStageMask = stages.data();
  si.commandBufferCount = 1;
  si.pCommandBuffers = &c;
  si.signalSemaphoreCount = static_cast<uint32_t>(signals.size());
  si.pSignalSemaphores = signals.data();
  const VkResult r = s.vk.QueueSubmit(s.gfxQueue, 1, &si, VK_NULL_HANDLE);
  if (r == VK_SUCCESS) ++s.gfx.count;
  return r;
}

// fx mode on/off: the chain, providers and pool are rebuilt for the other queue
// family; the old ones are destroyed once every frame that used them retired.
void switchFxMode(State& s, bool on) {
  s.retiredChains.push_back(
      {s.frameIndex + s.inFlight + 2, std::move(s.rpool), std::move(s.providers), std::move(s.chain)});
  s.rpool = std::make_unique<ResourcePool>(s.device, s.phys, &s.vk);
  s.providers = std::make_unique<ProviderSet>();
  s.chain = std::make_unique<Chain>();
  if (s.watcher) {
    applyModuleConfig(s.watcher->current());
    s.chain->configure(s.watcher->current());
  }
  if (s.extent.width) s.chain->resize(s.extent);
  s.historyValid = false;
  s.fxMode = on;
}

// After a fatal error or device loss (s.failed): once the composites that may
// still reference our images/descriptor sets have retired, release everything
// that holds GPU memory or another process's resources: the chain (effects), the
// providers (depth client: the socket to refraktd closes so it frees its CUDA
// import of our exported memory; motion: NVOF sessions, timeline semaphores),
// the resource pools, the work images and the dump buffer. Pipelines, layouts,
// the descriptor pool and the command rings stay (a few KB; gamescope may still
// hold the borrowed ring semaphore). Gamescope keeps running unprocessed.
void releaseFailed(State& s) {
  if (s.released) return;
  s.released = true;
  if (faultKeepResources()) {
    log(Level::Warn, "gamescope hook: REFRAKT_FAULT_KEEP=1, resources kept (old behaviour)");
    return;
  }
  log(Level::Warn, "gamescope hook: %s: releasing refrakt's resources (effects, providers, depth daemon link, "
                   "optical flow, images); gamescope keeps running unprocessed",
      s.lost ? "device lost" : "fatal error");
  // Our own submits (bounded; a lost device returns at once).
  for (CmdRing* g : {&s.pre, &s.gfx, &s.gfxPre})
    if (g->tl && g->count && s.vk.WaitSemaphores) {
      VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
      wi.semaphoreCount = 1;
      wi.pSemaphores = &g->tl;
      wi.pValues = &g->count;
      s.vk.WaitSemaphores(s.device, &wi, 1000000000ull);
    }
  s.chain.reset();
  s.providers.reset();
  s.retiredChains.clear();  // each: chain, providers, then its pool
  s.rpool.reset();
  for (OwnedImage* im : {&s.color, &s.input[0], &s.input[1]}) destroyImage(s, *im);
  for (auto& r : s.retired) destroyImage(s, r.second);
  s.retired.clear();
  if (s.dump.buf) s.vk.DestroyBuffer(s.device, s.dump.buf, nullptr), s.dump.buf = VK_NULL_HANDLE;
  if (s.dump.mem) s.vk.FreeMemory(s.device, s.dump.mem, nullptr), s.dump.mem = VK_NULL_HANDLE;
  s.extent = {0, 0};
  s.imagesInitialised = s.historyValid = false;
#ifdef REFRAKT_HAVE_MOTION
  s.syncPending = false;
  motion::onDeviceDestroyed(s.device);  // device-level OF state
#endif
  if (s.shaders) s.shaders->save();
  log(Level::Info, "gamescope hook: resources released");
}

// Returns true if the frame was processed into f.outView.
bool record(State& s, const RefraktGsFrame& f) {
  const CopyOut variant = copyOutFor(f.outFormat);
  if (variant == CopyOut::None) return false;
  const int32_t transfer = transferFor(f.colorspace, f.outFormat);
  const bool clamp = variant != CopyOut::Rgba16f;
  VkPipeline inPipe = pipeline(s, true, CopyOut::None, transfer, false);
  VkPipeline outPipe = pipeline(s, false, variant, transfer, clamp);
  if (!inPipe || !outPipe || !ensureImages(s, f.extent)) return false;
  destroyRetired(s);

  const uint32_t slot = static_cast<uint32_t>(s.frameIndex % kRing);
  VkDescriptorImageInfo ii[5] = {
      {s.sampler, f.inView, VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, s.color.view, VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, s.input[s.parity].view, VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, s.color.view, VK_IMAGE_LAYOUT_GENERAL},
      {VK_NULL_HANDLE, f.outView, VK_IMAGE_LAYOUT_GENERAL}};
  VkWriteDescriptorSet w[5];
  const VkDescriptorSet dst[5] = {s.inSet[slot], s.inSet[slot], s.inSet[slot], s.outSet[slot], s.outSet[slot]};
  const uint32_t bind[5] = {0, 1, 2, 0, 1};
  for (int k = 0; k < 5; ++k) {
    w[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w[k].dstSet = dst[k];
    w[k].dstBinding = bind[k];
    w[k].descriptorCount = 1;
    w[k].descriptorType = k == 0 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[k].pImageInfo = &ii[k];
  }
  s.vk.UpdateDescriptorSets(s.device, 5, w, 0, nullptr);

  const auto now = std::chrono::steady_clock::now();
  FrameContext ctx;
  ctx.device = s.device;
  ctx.phys = s.phys;
  ctx.vk = &s.vk;
  ctx.cmd = f.cmd;
  ctx.queueFamily = s.family;
  ctx.graphicsQueue = s.graphicsQueue;
  ctx.frameIndex = s.frameIndex;
  ctx.timeSeconds = std::chrono::duration<double>(now - s.t0).count();
  ctx.deltaSeconds = s.frameIndex ? std::chrono::duration<double>(now - s.tLast).count() : 0.0;
  ctx.providers = s.providers.get();
  ctx.pool = s.rpool.get();
  ctx.shaders = s.shaders.get();
  ctx.framesInFlight = s.inFlight;
  ctx.workingSpace = transfer ? WorkingSpace::LinearScRGB : WorkingSpace::DisplaySdr;
  s.rpool->beginFrame(s.frameIndex);

  const VkCommandBuffer cmd = f.cmd;
  const VkPipelineStageFlags ALL = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
  const VkPipelineStageFlags CS = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  const VkAccessFlags RW = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  const uint32_t gx = (f.extent.width + 7) / 8, gy = (f.extent.height + 7) / 8;
  bool initPending = false;
  auto copyIn = [&](VkCommandBuffer c) {
    if (!s.imagesInitialised) {
      for (VkImage im : {s.color.image, s.input[0].image, s.input[1].image}) imageInit(s, c, im);
      initPending = true;
    } else {
      barrier(s, c, ALL, RW, CS, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    s.vk.CmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, inPipe);
    s.vk.CmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, s.inPl, 0, 1, &s.inSet[slot], 0, nullptr);
    s.vk.CmdDispatch(c, gx, gy, 1);
    barrier(s, c, CS, VK_ACCESS_SHADER_WRITE_BIT, ALL, RW);
  };

  // Same-frame NVOF split (patch 0008 + NVOF device): copy-in goes into a pre
  // submit of our own, together with the motion provider's luma prologue, so the
  // optical-flow queue works on this frame's luma while the chain (gamescope's
  // composite command buffer, or in fx mode the hook's graphics-queue buffer)
  // waits for it. In fx mode both parts go to the hook's graphics queue (the
  // provider records its prologue for ctx.queueFamily = the graphics family).
  // Else everything is in f.cmd (or gc).
  VkCommandBuffer gc = VK_NULL_HANDLE;  // fx mode: copy-in + chain on the graphics queue
  if (s.fxMode && !(gc = beginRingCmd(s, s.gfx, s.gfxFamily))) return false;
  [[maybe_unused]] const bool hasSync = frameHasSync(f);
  VkCommandBuffer pre = VK_NULL_HANDLE;
#ifdef REFRAKT_HAVE_MOTION
  if (splitWanted(s.nvof, hasSync, std::getenv("REFRAKT_MOTION_SAMEFRAME")) &&
      (pre = gc ? beginRingCmd(s, s.gfxPre, s.gfxFamily) : beginRingCmd(s, s.pre, s.family))) {
    if (gc) {
      fxOwnership(s, pre, f, true);
      copyIn(pre);
      fxOwnership(s, pre, f, false);
    } else {
      inOwnership(s, pre, f, true);
      copyIn(pre);
      inOwnership(s, pre, f, false);
    }
    if (s.vk.EndCommandBuffer(pre) != VK_SUCCESS) {
      pre = VK_NULL_HANDLE;
      initPending = false;
    }
  }
  const bool split = pre != VK_NULL_HANDLE;
  if (s.nvof && int(split) != s.splitLogged) {
    s.splitLogged = int(split);
    log(Level::Info, "gamescope hook: NVIDIA optical flow %s",
        split ? (gc ? "same-frame (.fx: copy-in + luma submitted before the chain, graphics queue)"
                    : "same-frame (copy-in + luma submitted before the composite)")
              : hasSync ? "one frame late (REFRAKT_MOTION_SAMEFRAME=0 or split setup failed)"
                        : "unusable: gamescope lacks patch 0008 submit sync (compute fallback)");
  }
  motion::beginFrame(s.device, split);
#else
  const bool split = false;
#endif
  if (gc) {
    if (split) {
      barrier(s, gc, ALL, RW, ALL, RW);  // pre part is earlier in queue order (same queue)
    } else {
      fxOwnership(s, gc, f, true);
      copyIn(gc);
      fxOwnership(s, gc, f, false);
    }
    ctx.cmd = gc;
    ctx.queueFamily = s.gfxFamily;
    ctx.graphicsQueue = true;
  } else if (split) {
    barrier(s, cmd, ALL, RW, ALL, RW);  // pre part is earlier in queue order
  } else {
    copyIn(cmd);
  }

  ctx.color = {s.color.image, s.color.view, kWork, f.extent, VK_IMAGE_LAYOUT_GENERAL};
  if (s.historyValid) {
    const OwnedImage& prev = s.input[s.parity ^ 1u];
    ctx.colorPrev = {prev.image, prev.view, kWork, f.extent, VK_IMAGE_LAYOUT_GENERAL};
  }
  ctx.source = {s.input[s.parity].image, s.input[s.parity].view, kWork, f.extent, VK_IMAGE_LAYOUT_GENERAL};
  s.providers->clearImages();
  const bool ok = s.chain->recordFrame(ctx);
  if (!s.dump.dir.empty() && !s.dump.recorded && !s.dump.done && s.frameIndex >= s.dump.at) {
    barrier(s, ctx.cmd, ALL, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    dumpRecord(s, ctx.cmd, s.input[s.parity].image, s.color.image, f.extent);
  } else if (s.dump.recorded && !s.dump.done && s.frameIndex >= s.dump.readyAt) {
    dumpWrite(s);
  }

  bool fxOk = true;
  if (gc) {
    // Submit copy-in + chain on the graphics queue: waits on the game layer's
    // acquire point (+ the motion provider's main waits), signals gfx.tl (+ motion's
    // signals); gamescope's composite (copy-out, overlays) waits on gfx.tl. With the
    // split, the pre part (copy-in + luma, waits on the acquire point) goes first on
    // the same queue and the provider's OF job sits between both.
    VkResult r = s.vk.EndCommandBuffer(gc);
    std::vector<VkSemaphore> w, sg;
    std::vector<uint64_t> wv, sv;
    if (f.inWaitSemaphore && !split) {
      w.push_back(f.inWaitSemaphore);
      wv.push_back(f.inWaitValue);
    }
#ifdef REFRAKT_HAVE_MOTION
    motion::SubmitSync ms;
    const bool motionSync = s.nvof && hasSync;
    if (motionSync) {
      motion::collectSubmitSync(s.device, ms);
      if (split) {
        const VkResult pr = submitPre(s, f, pre, ms, s.gfxQueue, s.gfxPre);
        if (!ms.preCommandBuffers.empty()) motion::afterPreSubmit(s.device, pr == VK_SUCCESS, ms);
        if (pr != VK_SUCCESS) r = pr;  // copy-in never ran
      }
      w.insert(w.end(), ms.waitSemaphores.begin(), ms.waitSemaphores.end());
      wv.insert(wv.end(), ms.waitValues.begin(), ms.waitValues.end());
      sg.insert(sg.end(), ms.signalSemaphores.begin(), ms.signalSemaphores.end());
      sv.insert(sv.end(), ms.signalValues.begin(), ms.signalValues.end());
    }
#endif
    if (r == VK_SUCCESS) r = submitGfx(s, gc, w, wv, sg, sv);
#ifdef REFRAKT_HAVE_MOTION
    if (motionSync) motion::afterSubmit(s.device, r == VK_SUCCESS);
#endif
    const uint64_t v = s.gfx.count;
    if (r != VK_SUCCESS) {
      log(Level::Error, "gamescope hook: graphics-queue submit failed (%d); processing disabled", int(r));
      s.failed = true;
      s.lost |= r == VK_ERROR_DEVICE_LOST;
      fxOk = false;
    } else if (!appendSync(f.sync->waitSemaphores, f.sync->waitValues, f.sync->waitCount, &s.gfx.tl, &v, 1)) {
      log(Level::Error, "gamescope hook: composite submit has no room for the .fx wait; processing disabled");
      s.failed = true;
      fxOk = false;
    }
  }

  barrier(s, cmd, ALL, VK_ACCESS_MEMORY_WRITE_BIT, CS, VK_ACCESS_SHADER_READ_BIT);
  s.vk.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, outPipe);
  s.vk.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.outPl, 0, 1, &s.outSet[slot], 0, nullptr);
  s.vk.CmdDispatch(cmd, gx, gy, 1);
  barrier(s, cmd, CS, VK_ACCESS_SHADER_WRITE_BIT, ALL, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_MEMORY_READ_BIT);

  bool syncOk = true;
#ifdef REFRAKT_HAVE_MOTION
  // Motion hand-off protocol around gamescope's composite submit (see
  // providers/motion/include/refrakt/motion/motion_layer.h).
  if (!gc && s.nvof && hasSync) {
    motion::SubmitSync ms;
    motion::collectSubmitSync(s.device, ms);
    if (split) {
      const VkResult pr = submitPre(s, f, pre, ms, s.queue, s.pre);
      if (!ms.preCommandBuffers.empty()) motion::afterPreSubmit(s.device, pr == VK_SUCCESS, ms);
      if (pr != VK_SUCCESS) {
        // copy-in never ran: this frame's output is garbage; fail open from here on.
        log(Level::Error, "gamescope hook: pre submit failed (%d); processing disabled", int(pr));
        s.failed = true;
        s.lost |= pr == VK_ERROR_DEVICE_LOST;
        syncOk = false;
      }
    }
    if (!exportSync(ms, *f.sync)) {
      log(Level::Error, "gamescope hook: too many motion semaphores for the composite submit; processing disabled");
      f.sync->waitCount = f.sync->signalCount = 0;
      s.failed = true;
      syncOk = false;
    }
    s.syncPending = true;  // afterSubmit in refrakt_gs_submitted, whatever happens
  }
#endif

  // The commands are in gamescope's buffer either way: advance as if submitted.
  if (initPending) s.imagesInitialised = true;
  s.parity ^= 1u;
  s.historyValid = true;
  s.tLast = now;
  ++s.frameIndex;
  return ok && syncOk && fxOk;
}

}  // namespace
}  // namespace refrakt::gshook

using namespace refrakt;
using namespace refrakt::gshook;

RGS_EXPORT int refrakt_gs_init(const RefraktGsInit* info) {
  std::lock_guard lk(g_mtx);
  if (g) return 0;
  if (!info || info->abi != REFRAKT_GS_ABI || info->size < sizeof(RefraktGsInit) || !info->device ||
      !info->getInstanceProcAddr || !info->getDeviceProcAddr) {
    log(Level::Error, "gamescope hook: ABI mismatch (got %u, want %u); update refrakt or gamescope",
        info ? info->abi : 0u, REFRAKT_GS_ABI);
    return 1;
  }
  auto s = std::make_unique<State>();
  s->instance = info->instance;
  s->phys = info->physicalDevice;
  s->device = info->device;
  s->family = info->queueFamily;
  s->inFlight = clampInFlight(info->framesInFlight, kRing);
  if (!loadDeviceDispatch(s->vk, s->instance, info->getInstanceProcAddr, s->device, info->getDeviceProcAddr)) {
    log(Level::Error, "gamescope hook: Vulkan function table incomplete");
    return 2;
  }
  s->vk.GetPhysicalDeviceMemoryProperties(s->phys, &s->memProps);
  {
    auto qfp = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        info->getInstanceProcAddr(s->instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    uint32_t n = 0;
    if (qfp) qfp(s->phys, &n, nullptr);
    std::vector<VkQueueFamilyProperties> fams(n);
    if (qfp && n) qfp(s->phys, &n, fams.data());
    s->graphicsQueue = s->family < n && (fams[s->family].queueFlags & VK_QUEUE_GRAPHICS_BIT);
    if (!s->graphicsQueue && g_gfx.ok && g_gfx.device == s->device && g_gfx.req.family < n &&
        (fams[g_gfx.req.family].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
      s->vk.GetDeviceQueue(s->device, g_gfx.req.family, g_gfx.req.index, &s->gfxQueue);
      if (s->gfxQueue) s->gfxFamily = g_gfx.req.family;
    }
    if (s->gfxQueue)
      log(Level::Info, "gamescope hook: compute-only composite queue; ReShade (.fx) effects run on the hook's "
                       "graphics queue %u.%u", g_gfx.req.family, g_gfx.req.index);
    else if (!s->graphicsQueue)
      log(Level::Info, "gamescope hook: compute-only queue: ReShade (.fx) effects are skipped in post mode "
                       "(needs gamescope patch 0010 for a graphics queue)");
  }
#ifdef REFRAKT_HAVE_DEPTH
  // Depth (refraktd) in post mode; REFRAKT_GS_DEPTH=0 turns it off. (The Xid 13
  // first blamed on it was .fx render passes on the compute queue, 2026-12-10.)
  if (const char* e = std::getenv("REFRAKT_GS_DEPTH"); e && *e == '0')
    log(Level::Info, "gamescope hook: depth provider off (REFRAKT_GS_DEPTH=0)");
  else fillDepthHost(*info, s->memProps);
#endif
#ifdef REFRAKT_HAVE_MOTION
  // NVOF only if gamescope (patch 0008) let refrakt_gs_patch_device add the
  // optical-flow extension/queue to this device; else compute fallback.
  s->queue = info->queue;
  s->nvof = g_mpatchOk && g_mpatchDevice == s->device && s->queue;
  motion::onDeviceCreated(s->device, s->phys, s->instance, info->getInstanceProcAddr,
                          info->getDeviceProcAddr, nullptr, s->nvof ? &g_mpatch : nullptr);
  if (!s->nvof)
    log(Level::Info, "gamescope hook: motion: %s",
        !g_mpatchOffered ? "gamescope lacks soft-fork patch 0008 (no optical-flow device patch): compute fallback"
        : !g_mpatchWanted ? "backend compute (REFRAKT_MOTION_BACKEND / [provider.motion] backend = auto|nvof "
                            "for NVIDIA optical flow)"
                          : "optical-flow device patch not applied: compute fallback");
#endif
#ifdef REFRAKT_HAVE_ANALYSIS
  analysis::setDeviceLoader(s->device, info->getDeviceProcAddr, s->memProps);
#endif
#ifdef REFRAKT_HAVE_FX
  fx::setDeviceProcAddr(info->getDeviceProcAddr);
  fx::setPhysicalDeviceMemoryProperties(reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
      info->getInstanceProcAddr(s->instance, "vkGetPhysicalDeviceMemoryProperties")));
#endif
  const int n = registerGenericEffectsFromDefaultDirs();
  s->shaders = std::make_unique<ShaderCache>(s->device, s->phys, &s->vk);
  s->rpool = std::make_unique<ResourcePool>(s->device, s->phys, &s->vk);
  s->providers = std::make_unique<ProviderSet>();
  s->chain = std::make_unique<Chain>();
  if (!setupStatic(*s)) {
    log(Level::Error, "gamescope hook: setup failed");
    return 3;
  }
  if (const char* d = std::getenv("REFRAKT_GS_DUMP"); d && *d) {
    s->dump.dir = d;
    if (const char* a = std::getenv("REFRAKT_GS_DUMP_AT"); a && *a) s->dump.at = std::strtoull(a, nullptr, 10);
    if (const char* c = std::getenv("REFRAKT_GS_DUMP_COUNT"); c && *c)
      s->dump.count = uint32_t(std::clamp(std::strtol(c, nullptr, 10), 1L, 64L));
  }
  pollConfig(*s);
  log(Level::Info, "gamescope hook: ready (ABI %u, queue family %u, %u frames in flight, %d generic effects)",
      REFRAKT_GS_ABI, s->family, s->inFlight, n);
  g = s.release();
  return 0;
}

// LeakSanitizer in gamescope (leak soaks with LD_PRELOAD=libasan.so): gamescope
// ends with _exit() when the hook is active (patch 0011), so the at-exit leak
// check never runs. REFRAKT_LSAN_CHECK_S=N runs a recoverable check every N s.
extern "C" int __lsan_do_recoverable_leak_check(void) __attribute__((weak));

namespace {
void maybeLeakCheck() {
  static const double every = [] {
    const char* e = std::getenv("REFRAKT_LSAN_CHECK_S");
    return e && *e ? std::atof(e) : 0.0;
  }();
  if (every <= 0 || !__lsan_do_recoverable_leak_check) return;
  static auto next = std::chrono::steady_clock::now() + std::chrono::duration<double>(every);
  const auto now = std::chrono::steady_clock::now();
  if (now < next) return;
  next = now + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(every));
  const int leaks = __lsan_do_recoverable_leak_check();
  log(leaks ? Level::Warn : Level::Info, "gamescope hook: LeakSanitizer check: %s", leaks ? "LEAKS (see ASan log)" : "no leaks");
}
}  // namespace

RGS_EXPORT int refrakt_gs_process(const RefraktGsFrame* f) {
  std::lock_guard lk(g_mtx);
  maybeLeakCheck();
  if (!g || !f || f->abi != REFRAKT_GS_ABI || !frameSizeOk(f->size) || !f->cmd) return 0;
  RefraktGsFrame fr{};  // 0002 frames are shorter: the 0008 fields stay zero
  std::memcpy(&fr, f, f->size < sizeof fr ? f->size : sizeof fr);
  f = &fr;
  State& s = *g;
  ++s.statsData.presents;
  pollConfig(s);
  // .fx in the chain + a graphics queue + gamescope's submit sync (patch 0010) +
  // an imported game layer (ownership transfer to our queue): fx mode.
  const bool wantFx = s.fxChain && s.gfxQueue && frameHasSync(*f) && f->inSrcQueueFamily != VK_QUEUE_FAMILY_IGNORED;
  if (wantFx != s.fxMode && !s.failed) switchFxMode(s, wantFx);
  if (s.fxChain && int(wantFx) != s.fxLogged) {
    s.fxLogged = int(wantFx);
    log(Level::Info, "gamescope hook: .fx effects %s",
        wantFx ? "on: chain runs on the hook's graphics queue"
               : !s.gfxQueue ? "skipped: no graphics queue (gamescope without patch 0010 or REFRAKT_GS_FX_QUEUE=0)"
               : !frameHasSync(*f) ? "skipped: gamescope lacks patch 0010 submit sync"
                                   : "skipped: game layer not imported (no ownership transfer possible)");
  }
  bool ok = false;
  // REFRAKT_FAULT_DEVICE_LOST=N (refrakt/fault.h): the Nth processed composite
  // behaves as if one of our Vulkan calls had returned VK_ERROR_DEVICE_LOST.
  if (!s.failed && s.chain && s.chain->enabled() && f->extent.width && faultDeviceLostNow()) {
    log(Level::Error, "fault injection: VK_ERROR_DEVICE_LOST (mocked); processing disabled");
    s.failed = s.lost = true;
  }
  if (!s.failed && s.chain->enabled() && f->extent.width && f->extent.height) {
    ok = record(s, *f);
    if (ok) ++s.statsData.processed;
  }
  if (s.failed && !s.released && releaseDue(++s.failCalls, s.inFlight)) releaseFailed(s);
  writeStats(s);
  return ok ? 1 : 0;
}

// Patch 0012: gamescope asks once per frame, before it decides between
// compositing and handing the game's buffer to the parent / the display as is.
// 0 = refrakt has nothing to do (disabled, empty or passthrough chain, failed):
// gamescope skips the composite (direct scanout / no recomposite) and
// refrakt_gs_process is not called for that frame. Polls the config itself so a
// panel toggle switches back to compositing within ~1 s.
RGS_EXPORT int refrakt_gs_wants_composite(void) {
  std::lock_guard lk(g_mtx);
  if (!g) return 0;
  State& s = *g;
  pollConfig(s);
  // The configured chain, not the built one: the chain is built on composited frames.
  const bool want = !s.failed && s.watcher && wantsComposite(s.chain->enabled(), s.watcher->current().chain);
  if (want != s.wantedComposite) {
    s.wantedComposite = want;
    log(Level::Info, "gamescope hook: %s", want ? "effects on: compositing" : "no effect active: composite bypassed");
  }
  if (!want) {
    ++s.statsData.presents;
    writeStats(s);
  }
  return want ? 1 : 0;
}

RGS_EXPORT const VkDeviceCreateInfo* refrakt_gs_patch_device(VkInstance instance, PFN_vkGetInstanceProcAddr gipa,
                                                             VkPhysicalDevice phys, const VkDeviceCreateInfo* in) {
  std::lock_guard lk(g_mtx);
  if (!in) return in;
  const VkDeviceCreateInfo* out = in;
#ifdef REFRAKT_HAVE_MOTION
  g_mpatchOk = false;
  g_mpatchDevice = VK_NULL_HANDLE;
  g_mpatchOffered = true;
  const bool want = g_mpatchWanted = wantMotionNvof();
  out = g_mpatch.apply(instance, gipa, phys, *in, want);
  if (out != in)
    log(Level::Info, "gamescope hook: vkCreateDevice + NVIDIA optical flow (extension, features, queue family %u)",
        g_mpatch.ofQueueFamily());
  else if (want)
    log(Level::Info, "gamescope hook: motion backend nvof/auto but the device has no usable VK_NV_optical_flow");
#endif
  return patchGfxQueue(instance, gipa, phys, out);
}

RGS_EXPORT void refrakt_gs_device_created(VkResult result, VkDevice device) {
  std::lock_guard lk(g_mtx);
  g_gfx.ok = g_gfx.applied && result == VK_SUCCESS && device;
  g_gfx.device = g_gfx.ok ? device : VK_NULL_HANDLE;
  if (g_gfx.applied && !g_gfx.ok)
    log(Level::Warn, "gamescope hook: vkCreateDevice with the extra graphics queue failed (%d); .fx skipped",
        int(result));
#ifdef REFRAKT_HAVE_MOTION
  if (result == VK_SUCCESS && device) {
    g_mpatchOk = g_mpatch.opticalFlowEnabled();
    g_mpatchDevice = device;
  } else {
    g_mpatch.markFallback();
    g_mpatchOk = false;
    log(Level::Warn, "gamescope hook: vkCreateDevice with the optical-flow patch failed (%d); "
                     "gamescope retries without it (compute fallback)", int(result));
  }
#else
  (void)result, (void)device;
#endif
}

RGS_EXPORT void refrakt_gs_submitted(int submitted) {
  std::lock_guard lk(g_mtx);
  if (!g || !g->syncPending) return;
  g->syncPending = false;
#ifdef REFRAKT_HAVE_MOTION
  motion::afterSubmit(g->device, submitted != 0);
#else
  (void)submitted;
#endif
}

RGS_EXPORT void refrakt_gs_shutdown(void) {
  // Nothing to do: state is leaked on purpose (gamescope may already have
  // destroyed its device; Vulkan teardown at exit only risks crashes).
}

#ifdef REFRAKT_HAVE_DEPTH
// Strong definition of the depth provider's host query (the weak default in
// providers/depth disables the provider: post mode had no depth until 2026-12-10).
namespace refrakt::depth {
bool depthQueryVkHost(const FrameContext& ctx, VkHost& out) {
  if (!g_depthHostOk || !g || ctx.device != g->device) return false;
  out = g_depthHost;
  return true;
}
}  // namespace refrakt::depth
#endif
