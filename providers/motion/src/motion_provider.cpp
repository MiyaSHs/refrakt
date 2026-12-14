// SPDX-License-Identifier: MIT-0
#include <refrakt/cnum.h>
#include "motion_provider.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string>

#include "motion_log.h"
#include <refrakt/config.h>
#include <refrakt/motion/motion_layer.h>
#include <refrakt/resources.h>  // ShaderCache::vkCache (shared on-disk pipeline cache)

namespace refrakt::motion {
namespace {

// SPIR-V generated at build time (glslangValidator -x / glslc -mfmt=num).
const uint32_t kLumaRgba16f[] = {
#include "luma_rgba16f.comp.inc"
};
const uint32_t kLumaRgb10a2[] = {
#include "luma_rgb10_a2.comp.inc"
};
const uint32_t kLumaRgba8[] = {
#include "luma_rgba8.comp.inc"
};
const uint32_t kPyrDown[] = {
#include "pyr_down.comp.inc"
};
const uint32_t kGmSad[] = {
#include "gm_sad.comp.inc"
};
const uint32_t kGmPick[] = {
#include "gm_pick.comp.inc"
};
const uint32_t kBlockMatch[] = {
#include "block_match.comp.inc"
};
const uint32_t kConvert[] = {
#include "nvof_convert.comp.inc"
};
const uint32_t kFinal[] = {
#include "final.comp.inc"
};
const uint32_t kCellConf[] = {
#include "cell_conf.comp.inc"
};
const uint32_t kSmooth[] = {
#include "motion_smooth.comp.inc"
};

constexpr uint32_t kBlock = 8;         // fallback block size (px at each level)
constexpr int kGmRadiusCoarse = 8;     // must be <= GM_MAX_RADIUS in motion_common.glsl
constexpr int kGmRadiusFine = 2;
constexpr int kGmCands = (2 * kGmRadiusCoarse + 1) * (2 * kGmRadiusCoarse + 1);
constexpr float kAlpha = 0.01f, kBeta = 0.5f;
constexpr float kSigmaL = 0.1f;        // smoothing: relative luma difference scale
constexpr float kGlobalW = 0.05f;      // smoothing: weight of the global motion
constexpr uint32_t kLogEvery = 120;    // timing log interval (samples)

struct LumaPC { int32_t srcW, srcH, dstW, dstH, div, writeOf; };
struct PyrPC { int32_t dstW, dstH, srcW, srcH; };
struct GmSadPC { int32_t w, h, radius, step; };
struct GmPickPC { int32_t radius, level, last, pad; };
struct BmPC {
  int32_t w, h, gw, gh, pgw, pgh, level, radius, hasParent, block;
  float gmSign, lambda;
};
struct ConvPC { int32_t gw, gh; };
struct FinalPC {
  int32_t outW, outH, gridW, gridH, lumaW, lumaH;
  float cellPx, scale, alpha, beta;
  int32_t refine, valid, cellConfOut;
};
struct CellConfPC {
  int32_t gw, gh, lw, lh;
  float cellPx, alpha, beta, texLo, texHi, costScale;
  int32_t flags, gmStep;
};
struct SmoothPC {
  int32_t gw, gh, lw, lh;
  float cellPx, sigmaL, globalW;
  int32_t radius;
};

uint32_t groups(uint32_t n, uint32_t g) { return (n + g - 1) / g; }

float envFloat(const char* name, float def) {
  const char* e = std::getenv(name);
  if (!e || !*e) return def;
  double v = 0;
  return refrakt::parseDouble(e, &v) != e && std::isfinite(v) ? float(v) : def;
}

// $REFRAKT_MOTION_BACKEND, else [provider.motion] backend, else auto
// (parseBackendChoice in motion_layer.h; the layer applies the NVOF device
// patch by the same rule).
Backend backendSetting() {
  std::optional<std::string> b;
  if (auto c = loadConfigFile(defaultConfigPath())) b = c->get("provider.motion", "backend");
  switch (parseBackendChoice(std::getenv("REFRAKT_MOTION_BACKEND"), b ? b->c_str() : nullptr)) {
    case BackendChoice::Nvof: return Backend::Nvof;
    case BackendChoice::Auto: return Backend::Auto;
    case BackendChoice::Compute: break;
  }
  return Backend::Compute;
}

Settings settingsFromEnv() {
  Settings s;
  s.backend = backendSetting();  // env, else [provider.motion] backend, else auto
  if (const char* e = std::getenv("REFRAKT_MOTION_LUMA_DIV")) s.lumaDivEnv = std::atoi(e) == 4 ? 4u : 2u;
  if (const char* e = std::getenv("REFRAKT_MOTION_NVOF_GRID")) s.gridWant = static_cast<uint32_t>(std::atoi(e));
  // perf: env, else [provider.motion] nvof_perf, else fast for backend = auto (same-frame latency
  // budget; Palworld EPE 5.76 vs 5.38 px medium) and medium for an explicit nvof.
  {
    const char* pe = std::getenv("REFRAKT_MOTION_NVOF_PERF");
    std::optional<std::string> pc;
    if (!(pe && *pe))
      if (auto c = loadConfigFile(defaultConfigPath())) pc = c->get("provider.motion", "nvof_perf");
    s.perf = pe && *pe ? parsePerfLevel(pe) : pc ? parsePerfLevel(pc->c_str()) : s.backend == Backend::Auto ? 3u : 2u;
  }
  s.hints = parseFlag(std::getenv("REFRAKT_MOTION_NVOF_HINT"), false);
  s.cost = parseFlag(std::getenv("REFRAKT_MOTION_NVOF_COST"), false);
  s.costScale = std::max(envFloat("REFRAKT_MOTION_NVOF_COST_SCALE", 128.0f), 1.0f);
  s.sameFrame = parseFlag(std::getenv("REFRAKT_MOTION_SAMEFRAME"), true);
  if (const char* e = std::getenv("REFRAKT_MOTION_SMOOTH"); e && *e) s.smooth = parseFlag(e, true) ? 1 : 0;
  s.texConf = parseFlag(std::getenv("REFRAKT_MOTION_TEXCONF"), true);
  if (const char* e = std::getenv("REFRAKT_MOTION_CONF_OUT")) s.cellConfOut = !std::strcmp(e, "cell");
  s.texLo = envFloat("REFRAKT_MOTION_TEX_LO", s.texLo);
  if (auto c = loadConfigFile(defaultConfigPath())) {
    auto iniF = [&](const char* key, float& dst) {
      if (auto v = c->get("provider.motion", key)) {
        double f = 0;
        if (refrakt::parseDouble(v->c_str(), &f) != v->c_str() && std::isfinite(f)) dst = float(f);
      }
    };
    iniF("auto_max_stall_ms", s.autoMaxStallMs);
    iniF("auto_stall_frac", s.autoStallFrac);
    iniF("auto_probe_s", s.autoProbeS);
  }
  s.autoMaxStallMs = std::max(0.0f, envFloat("REFRAKT_MOTION_AUTO_MAX_STALL_MS", s.autoMaxStallMs));
  s.autoStallFrac = std::max(0.0f, envFloat("REFRAKT_MOTION_AUTO_STALL_FRAC", s.autoStallFrac));
  s.autoProbeS = std::max(0.0f, envFloat("REFRAKT_MOTION_AUTO_PROBE_S", s.autoProbeS));
  s.texHi = std::max(envFloat("REFRAKT_MOTION_TEX_HI", s.texHi), s.texLo + 1e-4f);
  return s;
}

struct DW {
  uint32_t binding;
  VkDescriptorType type;
  VkImageView view = VK_NULL_HANDLE;
  VkSampler sampler = VK_NULL_HANDLE;
  VkBuffer buffer = VK_NULL_HANDLE;
};

VkOpticalFlowGridSizeFlagBitsNV gridBit(uint32_t px) {
  return static_cast<VkOpticalFlowGridSizeFlagBitsNV>(px);  // bit value == cell size
}

}  // namespace

MotionProvider::MotionProvider() = default;

MotionProvider::~MotionProvider() {
  if (!ds_) return;
  const Fns& f = ds_->fn;
  if (syncRegistered_) unregisterSync(*ds_, &sync_);
  // Wait (bounded) for our optical-flow work; the layer guarantees the frame
  // queue is idle before destroying providers.
  uint64_t lastOf = lastSubmittedOf_;
  if (sync_.jobOk) lastOf = std::max(lastOf, lastJobSerial_);
  if (ofTL_ && lastOf && f.WaitSemaphores) {
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &ofTL_;
    wi.pValues = &lastOf;
    f.WaitSemaphores(dev_, &wi, 2'000'000'000ull);
  }
  for (auto& g : graveyard_) destroyResources(*g.first);
  graveyard_.clear();
  if (res_) destroyResources(*res_);
  res_.reset();
  for (Pipe* p : {&lumaRgba16f_, &lumaRgb10a2_, &lumaRgba8_, &pyrDown_, &gmSad_, &gmPick_,
                  &blockMatch_, &convert_, &final_, &cellConf_, &smooth_}) {
    if (p->pipe) f.DestroyPipeline(dev_, p->pipe, nullptr);
    if (p->layout) f.DestroyPipelineLayout(dev_, p->layout, nullptr);
    if (p->dsl) f.DestroyDescriptorSetLayout(dev_, p->dsl, nullptr);
  }
  if (linear_) f.DestroySampler(dev_, linear_, nullptr);
  if (nearest_) f.DestroySampler(dev_, nearest_, nullptr);
  if (ofPool_) f.DestroyCommandPool(dev_, ofPool_, nullptr);
  if (prePool_) f.DestroyCommandPool(dev_, prePool_, nullptr);
  if (qpool_) f.DestroyQueryPool(dev_, qpool_, nullptr);
  if (mainTL_) f.DestroySemaphore(dev_, mainTL_, nullptr);
  if (ofTL_) f.DestroySemaphore(dev_, ofTL_, nullptr);
}

// ---------------------------------------------------------------- pipelines

static bool makePipe(const Fns& f, VkDevice dev, Pipe& p, const uint32_t* code, size_t bytes,
                     std::initializer_list<std::pair<uint32_t, VkDescriptorType>> bindings,
                     uint32_t pushSize) {
  std::vector<VkDescriptorSetLayoutBinding> b;
  for (auto& [idx, type] : bindings)
    b.push_back({idx, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
  VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dl.bindingCount = static_cast<uint32_t>(b.size());
  dl.pBindings = b.data();
  if (f.CreateDescriptorSetLayout(dev, &dl, nullptr, &p.dsl) != VK_SUCCESS) return false;
  VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &p.dsl;
  pl.pushConstantRangeCount = 1;
  pl.pPushConstantRanges = &pr;
  if (f.CreatePipelineLayout(dev, &pl, nullptr, &p.layout) != VK_SUCCESS) return false;
  VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  sm.codeSize = bytes;
  sm.pCode = code;
  VkShaderModule mod = VK_NULL_HANDLE;
  if (f.CreateShaderModule(dev, &sm, nullptr, &mod) != VK_SUCCESS) return false;
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  ci.stage.module = mod;
  ci.stage.pName = "main";
  ci.layout = p.layout;
  VkResult r = f.CreateComputePipelines(dev, f.pipelineCache, 1, &ci, nullptr, &p.pipe);
  f.DestroyShaderModule(dev, mod, nullptr);
  return r == VK_SUCCESS;
}

bool MotionProvider::createPipelines() {
  const Fns& f = ds_->fn;
  constexpr auto SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  constexpr auto CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  constexpr auto SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  bool ok = true;
  // Luma variants are created lazily in lumaPipe(); pipelines below always.
  ok &= makePipe(f, dev_, pyrDown_, kPyrDown, sizeof(kPyrDown), {{0, CIS}, {1, SI}}, sizeof(PyrPC));
  ok &= makePipe(f, dev_, gmSad_, kGmSad, sizeof(kGmSad), {{0, CIS}, {1, CIS}, {2, SB}},
                 sizeof(GmSadPC));
  ok &= makePipe(f, dev_, gmPick_, kGmPick, sizeof(kGmPick), {{2, SB}}, sizeof(GmPickPC));
  ok &= makePipe(f, dev_, blockMatch_, kBlockMatch, sizeof(kBlockMatch),
                 {{0, CIS}, {1, CIS}, {2, CIS}, {3, SI}, {4, SB}}, sizeof(BmPC));
  ok &= makePipe(f, dev_, convert_, kConvert, sizeof(kConvert), {{0, CIS}, {1, CIS}, {2, SI}, {3, SI}},
                 sizeof(ConvPC));
  ok &= makePipe(f, dev_, final_, kFinal, sizeof(kFinal),
                 {{0, CIS}, {1, CIS}, {2, CIS}, {3, CIS}, {4, SI}, {5, SI}, {6, CIS}}, sizeof(FinalPC));
  ok &= makePipe(f, dev_, cellConf_, kCellConf, sizeof(kCellConf),
                 {{0, CIS}, {1, CIS}, {2, CIS}, {3, CIS}, {4, CIS}, {5, SI}, {6, SB}},
                 sizeof(CellConfPC));
  ok &= makePipe(f, dev_, smooth_, kSmooth, sizeof(kSmooth),
                 {{0, CIS}, {1, CIS}, {2, CIS}, {3, CIS}, {4, CIS}, {5, SI}, {6, SI}, {7, SB}},
                 sizeof(SmoothPC));

  VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sc.magFilter = sc.minFilter = VK_FILTER_LINEAR;
  sc.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sc.addressModeU = sc.addressModeV = sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  ok &= f.CreateSampler(dev_, &sc, nullptr, &linear_) == VK_SUCCESS;
  sc.magFilter = sc.minFilter = VK_FILTER_NEAREST;
  ok &= f.CreateSampler(dev_, &sc, nullptr, &nearest_) == VK_SUCCESS;
  return ok;
}

const Pipe* MotionProvider::lumaPipe(VkFormat fmt) {
  Pipe* p = nullptr;
  const uint32_t* code = nullptr;
  size_t bytes = 0;
  switch (fmt) {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
      p = &lumaRgba16f_, code = kLumaRgba16f, bytes = sizeof(kLumaRgba16f);
      break;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      p = &lumaRgb10a2_, code = kLumaRgb10a2, bytes = sizeof(kLumaRgb10a2);
      break;
    case VK_FORMAT_R8G8B8A8_UNORM:
      p = &lumaRgba8_, code = kLumaRgba8, bytes = sizeof(kLumaRgba8);
      break;
    default:
      return nullptr;
  }
  if (!p->pipe) {
    constexpr auto SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    if (!makePipe(ds_->fn, dev_, *p, code, bytes, {{0, SI}, {1, SI}, {2, SI}}, sizeof(LumaPC)))
      return nullptr;
  }
  return p;
}

bool MotionProvider::smoothOn() const {
  if (settings_.smooth >= 0) return settings_.smooth != 0;
  return useNvof_;  // default: NVOF on, compute fallback off
}

// ---------------------------------------------------------------- images

bool MotionProvider::createImage(Img& img, VkFormat fmt, Dim d, VkImageUsageFlags usage,
                                 uint32_t ofUsage) {
  const Fns& f = ds_->fn;
  img.format = fmt;
  img.dim = d;
  VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ci.imageType = VK_IMAGE_TYPE_2D;
  ci.format = fmt;
  ci.extent = {d.w, d.h, 1};
  ci.mipLevels = 1;
  ci.arrayLayers = 1;
  ci.samples = VK_SAMPLE_COUNT_1_BIT;
  ci.tiling = VK_IMAGE_TILING_OPTIMAL;
  ci.usage = usage;
  ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  uint32_t fams[2] = {queueFamily_, ds_->ofFamily};
  if (ofUsage && ds_->ofFamily != queueFamily_) {
    ci.sharingMode = VK_SHARING_MODE_CONCURRENT;
    ci.queueFamilyIndexCount = 2;
    ci.pQueueFamilyIndices = fams;
  }
  VkOpticalFlowImageFormatInfoNV ofi{VK_STRUCTURE_TYPE_OPTICAL_FLOW_IMAGE_FORMAT_INFO_NV};
  ofi.usage = ofUsage;
  ci.pNext = ofUsage ? &ofi : nullptr;
  if (f.CreateImage(dev_, &ci, nullptr, &img.image) != VK_SUCCESS) return false;
  VkMemoryRequirements mr{};
  f.GetImageMemoryRequirements(dev_, img.image, &mr);
  int32_t type = ds_->findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (type < 0) return false;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = static_cast<uint32_t>(type);
  if (f.AllocateMemory(dev_, &ai, nullptr, &img.mem) != VK_SUCCESS) return false;
  if (f.BindImageMemory(dev_, img.image, img.mem, 0) != VK_SUCCESS) return false;
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = img.image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = fmt;
  vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  return f.CreateImageView(dev_, &vi, nullptr, &img.view) == VK_SUCCESS;
}

void MotionProvider::destroyImage(Img& img) {
  const Fns& f = ds_->fn;
  if (img.view) f.DestroyImageView(dev_, img.view, nullptr);
  if (img.image) f.DestroyImage(dev_, img.image, nullptr);
  if (img.mem) f.FreeMemory(dev_, img.mem, nullptr);
  img = {};
}

bool MotionProvider::createBuffer(VkBuffer& buf, VkDeviceMemory& mem, VkDeviceSize size) {
  const Fns& f = ds_->fn;
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = size;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (f.CreateBuffer(dev_, &bi, nullptr, &buf) != VK_SUCCESS) return false;
  VkMemoryRequirements mr{};
  f.GetBufferMemoryRequirements(dev_, buf, &mr);
  int32_t t = ds_->findMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = static_cast<uint32_t>(t);
  return t >= 0 && f.AllocateMemory(dev_, &ai, nullptr, &mem) == VK_SUCCESS &&
         f.BindBufferMemory(dev_, buf, mem, 0) == VK_SUCCESS;
}

void MotionProvider::destroyResources(Resources& r) {
  const Fns& f = ds_->fn;
  for (auto& s : r.sessions)
    if (s) f.DestroyOpticalFlowSessionNV(dev_, s, nullptr);
  for (auto* a : {&r.lumaL0, &r.ofLuma, &r.ofFlowI, &r.ofFlowF, &r.ofCost})
    for (auto& i : *a) destroyImage(i);
  for (auto& i : r.ofFlow) destroyImage(i);
  for (Img* i : {&r.motion, &r.conf, &r.dummyR8, &r.dummyU8, &r.cellConf, &r.smF, &r.smB})
    destroyImage(*i);
  for (auto& pp : r.pyr)
    for (size_t l = 1; l < pp.size(); ++l) destroyImage(pp[l]);
  for (auto& i : r.flowF) destroyImage(i);
  for (auto& i : r.flowB) destroyImage(i);
  if (r.gmBuf) f.DestroyBuffer(dev_, r.gmBuf, nullptr);
  if (r.gmMem) f.FreeMemory(dev_, r.gmMem, nullptr);
  if (r.smBuf) f.DestroyBuffer(dev_, r.smBuf, nullptr);
  if (r.smMem) f.FreeMemory(dev_, r.smMem, nullptr);
  if (r.pool) f.DestroyDescriptorPool(dev_, r.pool, nullptr);
  r = Resources{};
}

bool MotionProvider::createNvof(Resources& r) {
  const Fns& f = ds_->fn;
  bool ok = true;
  r.nvof = true;
  r.hints = settings_.hints;
  r.cost = settings_.cost && ds_->ofCostFormat != VK_FORMAT_UNDEFINED;
  r.cellPx = static_cast<float>(gridPx_);
  r.grid = nvofGrid(r.luma, gridPx_);
  constexpr VkImageUsageFlags kRW = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  for (auto& i : r.ofLuma)
    ok &= createImage(i, ds_->ofInputFormat, r.luma, VK_IMAGE_USAGE_STORAGE_BIT,
                      VK_OPTICAL_FLOW_USAGE_INPUT_BIT_NV);
  const uint32_t n = nvofSessionCount(r.hints);
  // NVOF writes R16G16_SFIXED5; it is copied (same 32-bit class) into an
  // R16G16_SINT image for the shader instead of aliasing it with a mutable
  // view (VUID-VkImageCreateInfo-imageCreateMaxMipLevels-02251).
  r.ofFlow.resize(n);
  for (auto& i : r.ofFlow)
    // SAMPLED only so the session's view has a view-capable usage (VUID-04441).
    ok &= createImage(i, ds_->ofFlowFormat, r.grid,
                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                      VK_OPTICAL_FLOW_USAGE_OUTPUT_BIT_NV);
  for (auto& i : r.ofFlowI)
    ok &= createImage(i, VK_FORMAT_R16G16_SINT, r.grid,
                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  for (auto& i : r.ofFlowF) ok &= createImage(i, VK_FORMAT_R16G16_SFLOAT, r.grid, kRW);
  if (r.cost)
    for (auto& i : r.ofCost)
      ok &= createImage(i, ds_->ofCostFormat, r.grid, VK_IMAGE_USAGE_SAMPLED_BIT,
                        VK_OPTICAL_FLOW_USAGE_COST_BIT_NV);
  r.sessions.assign(n, VK_NULL_HANDLE);
  for (uint32_t k = 0; k < n && ok; ++k) {
    const bool withCost = r.cost && k < 2;  // forward-role sessions (all sessions without hints)
    VkOpticalFlowSessionCreateInfoNV sc{VK_STRUCTURE_TYPE_OPTICAL_FLOW_SESSION_CREATE_INFO_NV};
    sc.width = r.luma.w;
    sc.height = r.luma.h;
    sc.imageFormat = ds_->ofInputFormat;
    sc.flowVectorFormat = ds_->ofFlowFormat;
    sc.costFormat = withCost ? ds_->ofCostFormat : VK_FORMAT_UNDEFINED;
    sc.outputGridSize = gridBit(gridPx_);
    sc.hintGridSize = 0;
    sc.performanceLevel = static_cast<VkOpticalFlowPerformanceLevelNV>(settings_.perf);
    sc.flags = withCost ? VK_OPTICAL_FLOW_SESSION_CREATE_ENABLE_COST_BIT_NV : 0;
    if (f.CreateOpticalFlowSessionNV(dev_, &sc, nullptr, &r.sessions[k]) != VK_SUCCESS) {
      ok = false;
      break;
    }
    const uint32_t in = sessionInputSlot(k);
    auto bind = [&](VkOpticalFlowSessionBindingPointNV p, VkImageView v) {
      ok &= f.BindOpticalFlowSessionImageNV(dev_, r.sessions[k], p, v, VK_IMAGE_LAYOUT_GENERAL) ==
            VK_SUCCESS;
    };
    bind(VK_OPTICAL_FLOW_SESSION_BINDING_POINT_INPUT_NV, r.ofLuma[in].view);
    bind(VK_OPTICAL_FLOW_SESSION_BINDING_POINT_REFERENCE_NV, r.ofLuma[1 - in].view);
    bind(VK_OPTICAL_FLOW_SESSION_BINDING_POINT_FLOW_VECTOR_NV, r.ofFlow[k].view);
    if (withCost) bind(VK_OPTICAL_FLOW_SESSION_BINDING_POINT_COST_NV, r.ofCost[k].view);
  }
  return ok;
}

bool MotionProvider::createResources(Dim work, uint32_t queueFamily) {
  auto r = std::make_unique<Resources>();
  res_ = nullptr;
  r->work = work;
  lumaDiv_ = settings_.lumaDivEnv ? settings_.lumaDivEnv : (useNvof_ ? 2u : 4u);
  r->lumaDiv = lumaDiv_;
  r->luma = lumaDim(work, lumaDiv_);
  queueFamily_ = queueFamily;
  constexpr VkImageUsageFlags kRW = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  constexpr VkImageUsageFlags kOut = kRW | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  bool ok = true;
  for (auto& i : r->lumaL0) ok &= createImage(i, VK_FORMAT_R16_SFLOAT, r->luma, kRW);
  ok &= createImage(r->motion, VK_FORMAT_R16G16_SFLOAT, work, kOut);
  ok &= createImage(r->conf, VK_FORMAT_R16_SFLOAT, work, kOut);

  if (useNvof_) {
    const auto& p = ds_->ofProps;
    if (r->luma.w < p.minWidth || r->luma.h < p.minHeight || r->luma.w > p.maxWidth ||
        r->luma.h > p.maxHeight) {
      MLOG_WARN("motion: luma %ux%u outside NVOF limits", r->luma.w, r->luma.h);
      useNvof_ = false;
      destroyResources(*r);
      return createResources(work, queueFamily);
    }
  }
  if (useNvof_ && ok) {
    if (!createNvof(*r)) {
      MLOG_WARN("motion: NVOF resource setup failed, using compute fallback");
      destroyResources(*r);
      useNvof_ = false;
      return createResources(work, queueFamily);
    }
  } else {
    ok &= createImage(r->dummyR8, VK_FORMAT_R8_UNORM, {1, 1}, VK_IMAGE_USAGE_STORAGE_BIT);
  }
  if (!r->cost) ok &= createImage(r->dummyU8, VK_FORMAT_R8_UINT, {1, 1}, VK_IMAGE_USAGE_SAMPLED_BIT);

  if (!useNvof_ && ok) {
    r->compute = true;
    r->levels = pyramidDims(r->luma);
    r->grid = blockGrid(r->levels[0], kBlock);
    r->cellPx = static_cast<float>(kBlock);
    for (uint32_t pp = 0; pp < 2; ++pp) {
      r->pyr[pp].resize(r->levels.size());
      r->pyr[pp][0] = r->lumaL0[pp];  // alias, not owned (destroyResources skips level 0)
      for (size_t l = 1; l < r->levels.size(); ++l)
        ok &= createImage(r->pyr[pp][l], VK_FORMAT_R16_SFLOAT, r->levels[l], kRW);
    }
    r->flowF.resize(r->levels.size());
    r->flowB.resize(r->levels.size());
    for (size_t l = 0; l < r->levels.size(); ++l) {
      Dim g = blockGrid(r->levels[l], kBlock);
      ok &= createImage(r->flowF[l], VK_FORMAT_R16G16_SFLOAT, g, kRW);
      ok &= createImage(r->flowB[l], VK_FORMAT_R16G16_SFLOAT, g, kRW);
    }
    ok &= createBuffer(r->gmBuf, r->gmMem, 16 + 4 * kGmCands);
  }
  if (ok && cellConfOn()) {
    ok &= createImage(r->cellConf, VK_FORMAT_R16G16_SFLOAT, r->grid, kRW);
    ok &= createBuffer(r->smBuf, r->smMem, 32);
  }
  if (ok && smoothOn()) {
    ok &= createImage(r->smF, VK_FORMAT_R16G16_SFLOAT, r->grid, kRW);
    ok &= createImage(r->smB, VK_FORMAT_R16G16_SFLOAT, r->grid, kRW);
  }
  res_ = std::move(r);
  ok = ok && allocSets(*res_);
  if (!ok) {
    MLOG_ERR("motion: resource creation failed");
    destroyResources(*res_);
    res_.reset();
    return false;
  }
  outMotion_ = {res_->motion.image, res_->motion.view, res_->motion.format,
                {work.w, work.h}, VK_IMAGE_LAYOUT_GENERAL};
  outConf_ = {res_->conf.image, res_->conf.view, res_->conf.format, {work.w, work.h},
              VK_IMAGE_LAYOUT_GENERAL};
  return true;
}

// ---------------------------------------------------------------- descriptors

static void writeSet(const Fns& f, VkDevice dev, VkDescriptorSet set, std::initializer_list<DW> ws) {
  std::vector<VkWriteDescriptorSet> w;
  std::vector<VkDescriptorImageInfo> ii(ws.size());
  std::vector<VkDescriptorBufferInfo> bi(ws.size());
  size_t k = 0;
  for (const DW& d : ws) {
    VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    x.dstSet = set;
    x.dstBinding = d.binding;
    x.descriptorCount = 1;
    x.descriptorType = d.type;
    if (d.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
      bi[k] = {d.buffer, 0, VK_WHOLE_SIZE};
      x.pBufferInfo = &bi[k];
    } else {
      ii[k] = {d.sampler, d.view, VK_IMAGE_LAYOUT_GENERAL};
      x.pImageInfo = &ii[k];
    }
    w.push_back(x);
    ++k;
  }
  f.UpdateDescriptorSets(dev, static_cast<uint32_t>(w.size()), w.data(), 0, nullptr);
}

static VkDescriptorSet alloc(const Fns& f, VkDevice dev, VkDescriptorPool pool,
                             VkDescriptorSetLayout l) {
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = pool;
  ai.descriptorSetCount = 1;
  ai.pSetLayouts = &l;
  VkDescriptorSet s = VK_NULL_HANDLE;
  if (f.AllocateDescriptorSets(dev, &ai, &s) != VK_SUCCESS) return VK_NULL_HANDLE;
  return s;
}

bool MotionProvider::allocSets(Resources& r) {
  const Fns& f = ds_->fn;
  VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256},
                                  {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 256},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64}};
  VkDescriptorPoolCreateInfo pc{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pc.maxSets = 128;
  pc.poolSizeCount = 3;
  pc.pPoolSizes = sizes;
  if (f.CreateDescriptorPool(dev_, &pc, nullptr, &r.pool) != VK_SUCCESS) return false;
  constexpr auto SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
  constexpr auto CIS = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  constexpr auto SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  auto A = [&](const Pipe& p) { return alloc(f, dev_, r.pool, p.dsl); };

  if (r.compute) {
    size_t L = r.levels.size();
    r.gmPickSet = A(gmPick_);
    if (!r.gmPickSet) return false;
    writeSet(f, dev_, r.gmPickSet, {{2, SB, {}, {}, r.gmBuf}});
    for (uint32_t pp = 0; pp < 2; ++pp) {
      const auto& cur = r.pyr[pp];
      const auto& prv = r.pyr[1 - pp];
      for (size_t l = 1; l < L; ++l) {
        VkDescriptorSet s = A(pyrDown_);
        if (!s) return false;
        writeSet(f, dev_, s, {{0, CIS, cur[l - 1].view, linear_}, {1, SI, cur[l].view}});
        r.pyrSets[pp].push_back(s);
      }
      for (size_t l = 0; l < L; ++l) {
        VkDescriptorSet s = A(gmSad_);
        if (!s) return false;
        writeSet(f, dev_, s,
                 {{0, CIS, cur[l].view, nearest_}, {1, CIS, prv[l].view, nearest_},
                  {2, SB, {}, {}, r.gmBuf}});
        r.gmSets[pp].push_back(s);
      }
      for (uint32_t dir = 0; dir < 2; ++dir) {
        const auto& a = dir == 0 ? cur : prv;   // dir 0: cur -> prev ; dir 1: prev -> cur
        const auto& b = dir == 0 ? prv : cur;
        const auto& flow = dir == 0 ? r.flowF : r.flowB;
        for (size_t l = 0; l < L; ++l) {
          VkDescriptorSet s = A(blockMatch_);
          if (!s) return false;
          VkImageView parent = l + 1 < L ? flow[l + 1].view : flow[l].view;  // unused if none
          writeSet(f, dev_, s,
                   {{0, CIS, a[l].view, linear_}, {1, CIS, b[l].view, linear_},
                    {2, CIS, parent, nearest_}, {3, SI, flow[l].view}, {4, SB, {}, {}, r.gmBuf}});
          r.bmSets[pp][dir].push_back(s);
        }
      }
    }
  }
  if (r.nvof) {
    r.convertSet = A(convert_);
    if (!r.convertSet) return false;
    writeSet(f, dev_, r.convertSet,
             {{0, CIS, r.ofFlowI[0].view, nearest_}, {1, CIS, r.ofFlowI[1].view, nearest_},
              {2, SI, r.ofFlowF[0].view}, {3, SI, r.ofFlowF[1].view}});
  }
  // Per parity c (current luma = lumaL0[c], previous = lumaL0[1-c]).
  const Img& gridF = r.nvof ? r.ofFlowF[0] : r.flowF[0];
  const Img& gridB = r.nvof ? r.ofFlowF[1] : r.flowB[0];
  const bool sm = smoothOn();
  for (uint32_t c = 0; c < 2; ++c) {
    const Img& cur = r.lumaL0[c];
    const Img& prv = r.lumaL0[1 - c];
    if (r.cellConf.view) {
      VkDescriptorSet s = A(cellConf_);
      if (!s) return false;
      VkImageView cost = r.cost ? r.ofCost[fwdSession(c, r.hints)].view : r.dummyU8.view;
      writeSet(f, dev_, s,
               {{0, CIS, gridF.view, linear_}, {1, CIS, gridB.view, linear_},
                {2, CIS, cur.view, nearest_}, {3, CIS, prv.view, nearest_},
                {4, CIS, cost, nearest_}, {5, SI, r.cellConf.view}, {6, SB, {}, {}, r.smBuf}});
      r.cellConfSets[c] = s;
    }
    if (sm) {
      VkDescriptorSet s = A(smooth_);
      if (!s) return false;
      writeSet(f, dev_, s,
               {{0, CIS, gridF.view, nearest_}, {1, CIS, gridB.view, nearest_},
                {2, CIS, r.cellConf.view, nearest_}, {3, CIS, cur.view, linear_},
                {4, CIS, prv.view, linear_}, {5, SI, r.smF.view}, {6, SI, r.smB.view},
                {7, SB, {}, {}, r.smBuf}});
      r.smoothSets[c] = s;
    }
    VkDescriptorSet fs = A(final_);
    if (!fs) return false;
    writeSet(f, dev_, fs,
             {{0, CIS, sm ? r.smF.view : gridF.view, linear_},
              {1, CIS, sm ? r.smB.view : gridB.view, linear_},
              {2, CIS, cur.view, linear_}, {3, CIS, prv.view, linear_},
              {4, SI, r.motion.view}, {5, SI, r.conf.view},
              {6, CIS, r.cellConf.view ? r.cellConf.view : cur.view, linear_}});
    r.finalSets[c] = fs;
  }
  return true;
}

VkDescriptorSet MotionProvider::lumaSet(VkImageView colorView, uint32_t slot) {
  Resources& r = *res_;
  auto key = std::make_pair(colorView, slot);
  auto it = r.lumaSets.find(key);
  if (it != r.lumaSets.end()) return it->second;
  if (r.lumaSets.size() >= 16) return VK_NULL_HANDLE;  // pool budget; views should be stable
  // Layout is identical for all luma variants (3 storage images) -> compatible.
  const Pipe* p = lumaPipe(VK_FORMAT_R16G16B16A16_SFLOAT);
  if (!p) return VK_NULL_HANDLE;
  VkDescriptorSet set = alloc(ds_->fn, dev_, r.pool, p->dsl);
  if (!set) return VK_NULL_HANDLE;
  // Written once: a set may still be in use by an in-flight frame.
  writeSet(ds_->fn, dev_, set,
           {{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, colorView},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, r.lumaL0[slot].view},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
             r.nvof ? r.ofLuma[slot].view : r.dummyR8.view}});
  r.lumaSets.emplace(key, set);
  return set;
}

// ---------------------------------------------------------------- init

bool MotionProvider::init(FrameContext& ctx) {
  ds_ = deviceState(ctx.device);
  if (!ds_) {
    MLOG_WARN("motion: layer did not call refrakt::motion::onDeviceCreated; provider disabled");
    return false;
  }
  dev_ = ctx.device;
  ds_->fn.pipelineCache = ctx.shaders ? ctx.shaders->vkCache() : VK_NULL_HANDLE;
  settings_ = settingsFromEnv();
  useNvof_ = settings_.backend != Backend::Compute && ds_->ofEnabled;
  if (settings_.backend == Backend::Nvof && !ds_->ofEnabled)
    MLOG_WARN("motion: NVOF requested but unavailable; using compute fallback");
  gridPx_ = chooseNvofGrid(settings_.gridWant, ds_->ofProps.supportedOutputGridSizes);
  if (useNvof_ && gridPx_ != settings_.gridWant)
    MLOG_WARN("motion: NVOF grid %u not supported (mask 0x%x); using %u", settings_.gridWant,
              ds_->ofProps.supportedOutputGridSizes, gridPx_);
  if (useNvof_ && settings_.cost && ds_->ofCostFormat == VK_FORMAT_UNDEFINED)
    MLOG_WARN("motion: NVOF cost output requested but unsupported; ignored");
  if (!createPipelines()) {
    MLOG_ERR("motion: pipeline creation failed");
    return false;
  }
  if (!lumaPipe(ctx.color.format)) {
    MLOG_ERR("motion: unsupported working colour format %d", static_cast<int>(ctx.color.format));
    return false;
  }
  const Fns& f = ds_->fn;
  if (useNvof_) {
    VkSemaphoreTypeCreateInfo st{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    st.initialValue = 0;
    VkSemaphoreCreateInfo sc{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sc.pNext = &st;
    VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pc.queueFamilyIndex = ds_->ofFamily;
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 3;
    bool ok = f.CreateSemaphore(dev_, &sc, nullptr, &mainTL_) == VK_SUCCESS &&
              f.CreateSemaphore(dev_, &sc, nullptr, &ofTL_) == VK_SUCCESS &&
              f.CreateCommandPool(dev_, &pc, nullptr, &ofPool_) == VK_SUCCESS;
    if (ok) {
      ai.commandPool = ofPool_;
      ok = f.AllocateCommandBuffers(dev_, &ai, ofCmds_.data()) == VK_SUCCESS;
      // Dispatchable objects created inside a layer need the loader dispatch pointer.
      if (ok && ds_->setLoaderData)
        for (VkCommandBuffer c : ofCmds_) ds_->setLoaderData(dev_, c);
    }
    if (ok) {
      registerSync(*ds_, &sync_);
      syncRegistered_ = true;
    } else {
      MLOG_WARN("motion: NVOF sync setup failed; using compute fallback");
      useNvof_ = false;
    }
  }
  if (ds_->timestamps(ctx.queueFamily)) {
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = kQuerySlots * kQueriesPerSlot;
    if (f.CreateQueryPool(dev_, &qi, nullptr, &qpool_) != VK_SUCCESS) qpool_ = VK_NULL_HANDLE;
  }
  if (!createResources({ctx.color.extent.width, ctx.color.extent.height}, ctx.queueFamily))
    return false;
  if (useNvof_)
    MLOG_INFO("motion: NVOF backend, luma 1/%u (%ux%u), grid %u, perf %s, hints %s, cost %s, "
              "same-frame %s, smooth %s, texconf %s, conf_out %s",
              lumaDiv_, res_->luma.w, res_->luma.h, gridPx_, perfName(settings_.perf),
              res_->hints ? "on" : "off", res_->cost ? "on" : "off",
              settings_.sameFrame ? "wanted (needs the layer's split)" : "off",
              smoothOn() ? "on" : "off", settings_.texConf ? "on" : "off",
              settings_.cellConfOut ? "cell" : "consistency");
  else
    MLOG_INFO("motion: compute backend, luma 1/%u (%ux%u), smooth %s, texconf %s, conf_out %s",
              lumaDiv_, res_->luma.w, res_->luma.h, smoothOn() ? "on" : "off",
              settings_.texConf ? "on" : "off", settings_.cellConfOut ? "cell" : "consistency");
  return true;
}

// ---------------------------------------------------------------- recording

void MotionProvider::barrier(VkCommandBuffer cmd, VkPipelineStageFlags src) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  // Access bits must be supported by `src` (VUID-vkCmdPipelineBarrier-srcAccessMask-02815).
  mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  if (src & (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT))
    mb.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
  if (src & (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT))
    mb.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  ds_->fn.CmdPipelineBarrier(cmd, src, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
}

void MotionProvider::initLayouts(VkCommandBuffer cmd) {
  Resources& r = *res_;
  std::vector<VkImageMemoryBarrier> b;
  auto add = [&](const Img& i) {
    if (!i.image) return;
    VkImageMemoryBarrier x{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    x.srcAccessMask = 0;
    x.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    x.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    x.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    x.srcQueueFamilyIndex = x.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    x.image = i.image;
    x.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.push_back(x);
  };
  for (auto& i : r.lumaL0) add(i);
  for (const Img* i : {&r.motion, &r.conf, &r.dummyR8, &r.dummyU8, &r.cellConf, &r.smF, &r.smB})
    add(*i);
  for (auto& pp : r.pyr)
    for (size_t l = 1; l < pp.size(); ++l) add(pp[l]);
  for (auto& i : r.flowF) add(i);
  for (auto& i : r.flowB) add(i);
  for (auto& i : r.ofFlow) add(i);
  for (auto* a : {&r.ofLuma, &r.ofFlowI, &r.ofFlowF, &r.ofCost})
    for (auto& i : *a) add(i);
  ds_->fn.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                             static_cast<uint32_t>(b.size()), b.data());
  r.needsInitLayout = false;
}

void MotionProvider::recordLuma(VkCommandBuffer cmd, const FrameContext& ctx, uint32_t slot,
                                bool writeOf) {
  const Fns& f = ds_->fn;
  Resources& r = *res_;
  const Pipe* p = lumaPipe(ctx.color.format);
  VkDescriptorSet set = lumaSet(ctx.color.view, slot);
  if (!p || !set) return;
  LumaPC pc{static_cast<int32_t>(r.work.w), static_cast<int32_t>(r.work.h),
            static_cast<int32_t>(r.luma.w),  static_cast<int32_t>(r.luma.h),
            static_cast<int32_t>(r.lumaDiv), writeOf ? 1 : 0};
  f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
  f.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->layout, 0, 1, &set, 0, nullptr);
  f.CmdPushConstants(cmd, p->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
  f.CmdDispatch(cmd, groups(r.luma.w, 8), groups(r.luma.h, 8), 1);
}

void MotionProvider::recordCompute(VkCommandBuffer cmd, uint32_t pp, bool history) {
  const Fns& f = ds_->fn;
  Resources& r = *res_;
  size_t L = r.levels.size();
  auto bind = [&](const Pipe& p, VkDescriptorSet s, const void* pc, uint32_t size) {
    f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    f.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &s, 0, nullptr);
    f.CmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, size, pc);
  };
  // Pyramid of the current frame (previous frame's pyramid is kept in the other slot).
  for (size_t l = 1; l < L; ++l) {
    barrier(cmd);
    PyrPC pc{static_cast<int32_t>(r.levels[l].w), static_cast<int32_t>(r.levels[l].h),
             static_cast<int32_t>(r.levels[l - 1].w), static_cast<int32_t>(r.levels[l - 1].h)};
    bind(pyrDown_, r.pyrSets[pp][l - 1], &pc, sizeof(pc));
    f.CmdDispatch(cmd, groups(r.levels[l].w, 8), groups(r.levels[l].h, 8), 1);
  }
  if (!history) return;

  // Global motion, coarse to fine: exhaustive +-8 at the coarsest level, then +-2.
  f.CmdFillBuffer(cmd, r.gmBuf, 0, VK_WHOLE_SIZE, 0);
  barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  int coarse = static_cast<int>(L) - 1;
  int finest = std::max(coarse - 2, 0);
  for (int l = coarse; l >= finest; --l) {
    int radius = l == coarse ? kGmRadiusCoarse : kGmRadiusFine;
    const Dim& d = r.levels[l];
    int step = gmStep(d);
    GmSadPC sp{static_cast<int32_t>(d.w), static_cast<int32_t>(d.h), radius, step};
    bind(gmSad_, r.gmSets[pp][l], &sp, sizeof(sp));
    f.CmdDispatch(cmd, static_cast<uint32_t>((2 * radius + 1) * (2 * radius + 1)), 1, 1);
    barrier(cmd);
    GmPickPC kp{radius, l, l == finest ? 1 : 0, 0};
    bind(gmPick_, r.gmPickSet, &kp, sizeof(kp));
    f.CmdDispatch(cmd, 1, 1, 1);
    barrier(cmd);
  }

  // Hierarchical block matching, both directions per level.
  for (int l = coarse; l >= 0; --l) {
    const Dim& d = r.levels[l];
    Dim g = blockGrid(d, kBlock);
    Dim pg = l < coarse ? blockGrid(r.levels[l + 1], kBlock) : g;
    for (uint32_t dir = 0; dir < 2; ++dir) {
      BmPC pc{static_cast<int32_t>(d.w), static_cast<int32_t>(d.h),
              static_cast<int32_t>(g.w), static_cast<int32_t>(g.h),
              static_cast<int32_t>(pg.w), static_cast<int32_t>(pg.h), l,
              l == coarse ? 4 : 2, l < coarse ? 1 : 0, static_cast<int32_t>(kBlock),
              dir == 0 ? 1.0f : -1.0f, 1.0f};
      bind(blockMatch_, r.bmSets[pp][dir][l], &pc, sizeof(pc));
      f.CmdDispatch(cmd, g.w, g.h, 1);  // one 8x8 workgroup per block
    }
    barrier(cmd);
  }
}

void MotionProvider::recordPost(VkCommandBuffer cmd, uint32_t c) {
  Resources& r = *res_;
  if (!r.cellConfSets[c]) return;
  const Fns& f = ds_->fn;
  const bool sm = smoothOn() && r.smoothSets[c];
  if (sm) {
    f.CmdFillBuffer(cmd, r.smBuf, 0, VK_WHOLE_SIZE, 0);
    barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  }
  const uint32_t cells = r.grid.w * r.grid.h;
  int32_t step = std::max(1, static_cast<int32_t>(std::ceil(std::sqrt(cells / 16384.0))));
  CellConfPC cp{static_cast<int32_t>(r.grid.w), static_cast<int32_t>(r.grid.h),
                static_cast<int32_t>(r.luma.w), static_cast<int32_t>(r.luma.h),
                r.cellPx, kAlpha, kBeta, settings_.texLo, settings_.texHi, settings_.costScale,
                (settings_.texConf ? 1 : 0) | (r.cost ? 2 : 0) | (sm ? 4 : 0), step};
  f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cellConf_.pipe);
  f.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cellConf_.layout, 0, 1,
                          &r.cellConfSets[c], 0, nullptr);
  f.CmdPushConstants(cmd, cellConf_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cp), &cp);
  f.CmdDispatch(cmd, groups(r.grid.w, 8), groups(r.grid.h, 8), 1);
  barrier(cmd);
  if (!sm) return;
  SmoothPC sp{static_cast<int32_t>(r.grid.w), static_cast<int32_t>(r.grid.h),
              static_cast<int32_t>(r.luma.w), static_cast<int32_t>(r.luma.h),
              r.cellPx, kSigmaL, kGlobalW, r.cellPx >= 4.0f ? 2 : 3};
  f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, smooth_.pipe);
  f.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, smooth_.layout, 0, 1,
                          &r.smoothSets[c], 0, nullptr);
  f.CmdPushConstants(cmd, smooth_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sp), &sp);
  f.CmdDispatch(cmd, groups(r.grid.w, 8), groups(r.grid.h, 8), 1);
  barrier(cmd);
}

void MotionProvider::recordFinal(VkCommandBuffer cmd, uint32_t c, bool valid) {
  const Fns& f = ds_->fn;
  Resources& r = *res_;
  FinalPC pc{static_cast<int32_t>(r.work.w), static_cast<int32_t>(r.work.h),
             static_cast<int32_t>(r.grid.w),   static_cast<int32_t>(r.grid.h),
             static_cast<int32_t>(r.luma.w), static_cast<int32_t>(r.luma.h),
             r.cellPx, static_cast<float>(r.work.w) / static_cast<float>(r.luma.w),
             kAlpha, kBeta, 1, valid ? 1 : 0,
             settings_.cellConfOut && r.cellConf.view ? 1 : 0};
  f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, final_.pipe);
  f.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, final_.layout, 0, 1,
                          &r.finalSets[c], 0, nullptr);
  f.CmdPushConstants(cmd, final_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
  f.CmdDispatch(cmd, groups(r.luma.w, 8), groups(r.luma.h, 8), 1);  // one thread per luma px
}

// OF result of parity c (written by the OF queue, the submit waited on it) ->
// RG16F grids -> confidence / smoothing -> final.
void MotionProvider::recordConsume(VkCommandBuffer cmd, uint32_t c, int stallQuery) {
  const Fns& f = ds_->fn;
  Resources& r = *res_;
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  f.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                       1, &mb, 0, nullptr, 0, nullptr);
  VkImageCopy cpy{};
  cpy.srcSubresource = cpy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  cpy.extent = {r.grid.w, r.grid.h, 1};
  f.CmdCopyImage(cmd, r.ofFlow[fwdSession(c, r.hints)].image, VK_IMAGE_LAYOUT_GENERAL,
                 r.ofFlowI[0].image, VK_IMAGE_LAYOUT_GENERAL, 1, &cpy);
  f.CmdCopyImage(cmd, r.ofFlow[bwdSession(c, r.hints)].image, VK_IMAGE_LAYOUT_GENERAL,
                 r.ofFlowI[1].image, VK_IMAGE_LAYOUT_GENERAL, 1, &cpy);
  if (stallQuery >= 0) writeTs(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, static_cast<uint32_t>(stallQuery), 1);
  barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT);
  ConvPC cp{static_cast<int32_t>(r.grid.w), static_cast<int32_t>(r.grid.h)};
  f.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, convert_.pipe);
  f.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, convert_.layout, 0, 1, &r.convertSet,
                          0, nullptr);
  f.CmdPushConstants(cmd, convert_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cp), &cp);
  f.CmdDispatch(cmd, groups(r.grid.w, 8), groups(r.grid.h, 8), 1);
  barrier(cmd);
  recordPost(cmd, c);
  recordFinal(cmd, c, true);
}

bool MotionProvider::recordOfJob(uint64_t serial, uint32_t slot, uint32_t qslot) {
  const Fns& f = ds_->fn;
  uint32_t k = static_cast<uint32_t>(serial % ofCmds_.size());
  // Reuse the command buffer only if its previous submission has finished (no CPU wait).
  if (ofCmdSerial_[k]) {
    uint64_t done = 0;
    if (f.GetSemaphoreCounterValue(dev_, ofTL_, &done) != VK_SUCCESS || done < ofCmdSerial_[k])
      return false;
  }
  VkCommandBuffer cmd = ofCmds_[k];
  if (f.ResetCommandBuffer(cmd, 0) != VK_SUCCESS) return false;
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (f.BeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return false;
  const bool ts = qpool_ && ds_->timestamps(ds_->ofFamily);
  if (ts) writeTs(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qslot, 2);
  VkOpticalFlowExecuteInfoNV ei{VK_STRUCTURE_TYPE_OPTICAL_FLOW_EXECUTE_INFO_NV};
  // Without hints the 2 sessions alternate roles every frame -> their temporal hints would be wrong.
  ei.flags = res_->hints ? 0 : VK_OPTICAL_FLOW_EXECUTE_DISABLE_TEMPORAL_HINTS_BIT_NV;
  f.CmdOpticalFlowExecuteNV(cmd, res_->sessions[fwdSession(slot, res_->hints)], &ei);  // cur -> prev
  f.CmdOpticalFlowExecuteNV(cmd, res_->sessions[bwdSession(slot, res_->hints)], &ei);  // prev -> cur
  if (ts) {
    writeTs(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qslot, 3);
    qFlags_[qslot] |= 4u;
  }
  if (f.EndCommandBuffer(cmd) != VK_SUCCESS) return false;
  ofCmdSerial_[k] = serial;
  std::lock_guard lk(ds_->mutex);
  sync_.job = {cmd, mainTL_, serial, ofTL_, serial};
  sync_.hasJob = true;
  sync_.jobOk = false;
  return true;
}

VkCommandBuffer MotionProvider::acquirePreCmd(uint64_t serial) {
  const Fns& f = ds_->fn;
  if (!f.GetSemaphoreCounterValue) return VK_NULL_HANDLE;
  if (prePoolFamily_ != queueFamily_) {
    if (prePool_) {
      // Only reached after a queue-family change; the old buffers are idle by then
      // (resources were recreated, which already went through the graveyard).
      f.DestroyCommandPool(dev_, prePool_, nullptr);
      prePool_ = VK_NULL_HANDLE;
    }
    VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pc.queueFamilyIndex = queueFamily_;
    if (f.CreateCommandPool(dev_, &pc, nullptr, &prePool_) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = prePool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = kPreRing;
    if (f.AllocateCommandBuffers(dev_, &ai, preCmds_.data()) != VK_SUCCESS) {
      f.DestroyCommandPool(dev_, prePool_, nullptr);
      prePool_ = VK_NULL_HANDLE;
      return VK_NULL_HANDLE;
    }
    if (ds_->setLoaderData)
      for (VkCommandBuffer c : preCmds_) ds_->setLoaderData(dev_, c);
    preSerial_.fill(0);
    prePoolFamily_ = queueFamily_;
  }
  uint32_t k = static_cast<uint32_t>(serial % kPreRing);
  if (preSerial_[k]) {  // its pre submit signalled mainTL = preSerial_[k] when done
    uint64_t done = 0;
    if (f.GetSemaphoreCounterValue(dev_, mainTL_, &done) != VK_SUCCESS || done < preSerial_[k])
      return VK_NULL_HANDLE;
  }
  VkCommandBuffer cmd = preCmds_[k];
  if (f.ResetCommandBuffer(cmd, 0) != VK_SUCCESS) return VK_NULL_HANDLE;
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (f.BeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return VK_NULL_HANDLE;
  preSerial_[k] = serial;
  return cmd;
}

void MotionProvider::writeTs(VkCommandBuffer cmd, VkPipelineStageFlagBits stage, uint32_t qslot,
                             uint32_t q) {
  ds_->fn.CmdWriteTimestamp(cmd, stage, qpool_, qslot * kQueriesPerSlot + q);
}

// Reads the timings of the frame that used `qslot` kQuerySlots frames ago (no wait),
// then resets the slot for this frame. Recorded into the first command buffer of the frame.
void MotionProvider::timingsBefore(VkCommandBuffer cmd, uint32_t qslot) {
  if (!qpool_) return;
  const Fns& f = ds_->fn;
  const uint32_t flags = qFlags_[qslot];
  if (flags) {
    uint64_t v[kQueriesPerSlot * 2] = {};
    VkResult r = f.GetQueryPoolResults(dev_, qpool_, qslot * kQueriesPerSlot, kQueriesPerSlot,
                                       sizeof(v), v, 2 * sizeof(uint64_t),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (r == VK_SUCCESS || r == VK_NOT_READY) {
      const double ns = ds_->timestampPeriodNs * 1e-6;  // ticks -> ms
      auto ok = [&](int q) { return v[2 * q + 1] != 0; };
      if ((flags & 3u) == 3u && ok(0) && ok(1) && v[2] >= v[0]) {
        const double st = static_cast<double>(v[2] - v[0]) * ns;
        stallSum_ += st;
        ++stallN_;
        stallRing_[stallRingPos_] = static_cast<float>(st);
        stallRingPos_ = (stallRingPos_ + 1) % kStallRing;
        stallRingN_ = std::min(stallRingN_ + 1, kStallRing);
      }
      if ((flags & 4u) && ok(2) && ok(3) && v[6] >= v[4]) {
        ofSum_ += static_cast<double>(v[6] - v[4]) * ns;
        ++ofN_;
      }
    }
    if (ofN_ >= kLogEvery || stallN_ >= kLogEvery) {
      ofAvg_ = ofN_ ? static_cast<float>(ofSum_ / ofN_) : -1.0f;
      stallAvg_ = stallN_ ? static_cast<float>(stallSum_ / stallN_) : -1.0f;
      if (stallRingN_) {
        std::array<float, kStallRing> s = stallRing_;
        auto* e = s.begin() + stallRingN_;
        auto at = [&](float q) {
          auto* k = s.begin() + std::min<uint32_t>(stallRingN_ - 1, uint32_t(q * float(stallRingN_)));
          std::nth_element(s.begin(), k, e);
          return *k;
        };
        stallP50_ = at(0.50f);
        stallP95_ = at(0.95f);
      }
      MLOG_INFO("motion: NVOF %ux%u grid %u %s: OF exec %.3f ms (n=%u), same-frame stall "
                "(luma done -> OF result copied) %.3f ms (n=%u), last %u frames p50 %.3f p95 %.3f ms",
                res_ ? res_->luma.w : 0, res_ ? res_->luma.h : 0, gridPx_,
                perfName(settings_.perf), ofAvg_, ofN_, stallAvg_, stallN_, stallRingN_, stallP50_, stallP95_);
      // backend = auto: same-frame NVOF only while its critical-path stall stays a
      // small part of the frame: p95 <= min(cap, frac x median frame interval)
      if (settings_.backend == Backend::Auto && settings_.autoMaxStallMs > 0.0f &&
          stallRingN_ == kStallRing) {
        float lim = settings_.autoMaxStallMs;
        if (intRingN_ >= kStallRing / 2) {
          std::array<float, kStallRing> s = intRing_;
          auto* m = s.begin() + intRingN_ / 2;
          std::nth_element(s.begin(), m, s.begin() + intRingN_);
          lim = std::min(lim, settings_.autoStallFrac * *m);
        }
        stallLimitMs_ = lim;
        stallOver_ = stallP95_ > lim ? stallOver_ + 1 : 0;
        if (stallOver_ >= 2 && !wantCompute_) wantCompute_ = "auto: same-frame NVOF stall p95 over the limit";
      }
      ofSum_ = stallSum_ = 0;
      ofN_ = stallN_ = 0;
    }
  }
  qFlags_[qslot] = 0;
  f.CmdResetQueryPool(cmd, qpool_, qslot * kQueriesPerSlot, kQueriesPerSlot);
}

bool MotionProvider::sceneCut(FrameContext& ctx) const {
  // ProviderSet lookup by name (core API, contracts.md).
  if (!ctx.providers) return false;
  const Provider* p = ctx.providers->get("scene_cut");
  return p && p->scalar() > 0.5f;
}

void MotionProvider::switchToCompute(const char* why) {
  MLOG_WARN("motion: switching to compute fallback: %s", why);
  useNvof_ = false;
  if (syncRegistered_) {
    unregisterSync(*ds_, &sync_);
    syncRegistered_ = false;
  }
  if (res_) graveyard_.emplace_back(std::move(res_), 8);
}

void MotionProvider::publishStatus(bool sameFrame) {
  MotionStatus st;
  const bool nv = res_ && res_->nvof;
  source_ = nv ? (sameFrame ? kMotionNvofSameFrame : kMotionNvofLate) : kMotionCompute;
  st.backend = nv ? "nvof" : "compute";
  st.lumaDiv = lumaDiv_;
  st.gridPx = nv ? gridPx_ : kBlock;
  st.perf = nv ? perfName(settings_.perf) : "";
  st.hints = nv && res_->hints;
  st.cost = nv && res_->cost;
  st.sameFrame = nv ? sameFrame : true;  // compute fallback is always same-frame
  st.smooth = smoothOn();
  st.texConf = settings_.texConf && cellConfOn();
  st.cellConfOut = settings_.cellConfOut;
  st.frames = serial_;
  st.ofExecMs = ofAvg_;
  st.stallMs = stallAvg_;
  st.stallP50Ms = stallP50_;
  st.stallP95Ms = stallP95_;
  const int mode = (nv ? 2 : 0) | (st.sameFrame ? 1 : 0);
  if (mode != loggedMode_) {
    loggedMode_ = mode;
    MLOG_INFO("motion: active: %s, %s", st.backend,
              st.sameFrame ? "same-frame motion" : "NVOF motion one frame late");
  }
  std::lock_guard lk(ds_->mutex);
  ds_->status = st;
  ds_->haveStatus = true;
}

void MotionProvider::record(FrameContext& ctx) {
  if (!ds_) return;
  const Fns& f = ds_->fn;
  // Deferred destruction of replaced resources (no fences available here).
  for (auto it = graveyard_.begin(); it != graveyard_.end();) {
    if (--it->second <= 0) {
      destroyResources(*it->first);
      it = graveyard_.erase(it);
    } else {
      ++it;
    }
  }

  // Bookkeeping of the previous frame's NVOF hand-off.
  bool ofPrevSubmitted = false;  // OF job of serial_ reached the OF queue
  if (useNvof_) {
    bool layerIgnoresHooks = false, prevReachedGpu = true;
    {
      std::lock_guard lk(ds_->mutex);
      layerIgnoresHooks = awaitingCollect_ && !sync_.collected;
      prevReachedGpu = !awaitingCollect_ ||
                       (sync_.submitted && (!sync_.preCmd || sync_.preSubmitted));
      ofPrevSubmitted = serial_ != 0 && lastJobSerial_ == serial_ && sync_.jobOk;
      if (lastJobSerial_ == serial_ && serial_ != 0 && !sync_.jobOk)
        ofCmdSerial_[serial_ % ofCmds_.size()] = 0;  // recorded but never submitted
      if (ofPrevSubmitted) lastSubmittedOf_ = serial_;
      sync_.hasJob = false;
      sync_.collected = false;
      sync_.submitted = false;
      sync_.jobOk = false;
      sync_.waitSem = sync_.signalSem = VK_NULL_HANDLE;
      sync_.preCmd = VK_NULL_HANDLE;
      sync_.preWaitSem = sync_.preSignalSem = VK_NULL_HANDLE;
      sync_.sameFrameJob = false;
      sync_.preSubmitted = false;
      sync_.recorded = true;
    }
    awaitingCollect_ = false;
    // The luma written last frame never reached the GPU: no history for this one.
    if (!prevReachedGpu) lastLumaSerial_ = 0;
    if (layerIgnoresHooks) {
      // A frame the layer recorded but did not submit also lands here; only give up
      // on NVOF when it keeps happening.
      if (++missedCollects_ >= 3) {
        switchToCompute("layer does not call refrakt::motion::collectSubmitSync/afterSubmit");
        ofPrevSubmitted = false;
      }
    } else {
      missedCollects_ = 0;
    }
  } else if (syncRegistered_) {
    unregisterSync(*ds_, &sync_);
    syncRegistered_ = false;
  }
  const auto now = std::chrono::steady_clock::now();
  if (lastRecordT_.time_since_epoch().count()) {
    intRing_[intRingPos_] = std::chrono::duration<float, std::milli>(now - lastRecordT_).count();
    intRingPos_ = (intRingPos_ + 1) % kStallRing;
    intRingN_ = std::min(intRingN_ + 1, kStallRing);
  }
  lastRecordT_ = now;
  if (wantCompute_ && useNvof_) {  // backend = auto stall rule (timingsBefore)
    if (stallP95_ > stallLimitMs_)
      MLOG_WARN("motion: same-frame stall p95 %.2f ms > limit %.2f ms (p50 %.2f ms)", stallP95_, stallLimitMs_,
                stallP50_);
    if (settings_.autoProbeS > 0.0f) MLOG_INFO("motion: auto: NVOF re-probe in %.0f s", settings_.autoProbeS);
    switchToCompute(wantCompute_);
    ofPrevSubmitted = false;
    autoFellBack_ = true;
    probeAt_ = now + std::chrono::milliseconds(int64_t(settings_.autoProbeS * 1000.0f));
  }
  wantCompute_ = nullptr;
  // Re-probe NVOF after an auto fallback (same confirmation windows decide again).
  if (autoFellBack_ && !useNvof_ && settings_.autoProbeS > 0.0f && now >= probeAt_ && mainTL_ && ofTL_ &&
      ofPool_ && ds_->ofEnabled) {
    MLOG_INFO("motion: auto: re-probing same-frame NVOF");
    registerSync(*ds_, &sync_);
    syncRegistered_ = true;
    useNvof_ = true;
    autoFellBack_ = false;
    stallRingN_ = stallRingPos_ = stallOver_ = 0;
    stallP50_ = stallP95_ = -1;
    ofPrevSubmitted = false;
  }

  Dim work{ctx.color.extent.width, ctx.color.extent.height};
  if (!res_ || !(res_->work == work) || res_->nvof != useNvof_) {
    if (res_) graveyard_.emplace_back(std::move(res_), 8);
    if (!createResources(work, ctx.queueFamily)) {
      valid_ = false;
      return;
    }
    lastLumaSerial_ = 0;
    lastJobSerial_ = 0;
    ofPrevSubmitted = false;
  }
  if (!lumaPipe(ctx.color.format)) {
    valid_ = false;
    return;
  }

  ++serial_;
  const uint64_t s = serial_;
  const uint32_t slot = static_cast<uint32_t>(s & 1);
  const uint32_t qslot = static_cast<uint32_t>(s % kQuerySlots);
  const bool cut = sceneCut(ctx);
  const bool history = !cut && lastLumaSerial_ == s - 1 && lastLumaSerial_ != 0;
  Resources& r = *res_;

  if (r.nvof) {
    // Same-frame: luma in a prologue the layer submits first; OF job between the two parts.
    VkCommandBuffer pre = VK_NULL_HANDLE;
    if (settings_.sameFrame && splitAvailable(dev_)) pre = acquirePreCmd(s);
    if (pre) {
      timingsBefore(pre, qslot);
      if (r.needsInitLayout) initLayouts(pre);
      barrier(pre, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
      recordLuma(pre, ctx, slot, true);
      if (qpool_) {
        writeTs(pre, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qslot, 0);
        qFlags_[qslot] |= 1u;
      }
      if (f.EndCommandBuffer(pre) != VK_SUCCESS) {
        valid_ = false;
        lastLumaSerial_ = 0;
        return;  // nothing handed to the layer; next frame starts without history
      }
      lastLumaSerial_ = s;
      const bool job = history && recordOfJob(s, slot, qslot);
      if (job) {
        lastJobSerial_ = s;
        lastJobLate_ = false;
      }
      {
        std::lock_guard lk(ds_->mutex);
        sync_.preCmd = pre;
        // WAR on ofLuma[slot]: a one-frame-late job of s-1 may still read it.
        if (ofPrevSubmitted) {
          sync_.preWaitSem = ofTL_;
          sync_.preWaitValue = s - 1;
        }
        sync_.preSignalSem = mainTL_;
        sync_.preSignalValue = s;
        sync_.sameFrameJob = job;
      }
      awaitingCollect_ = true;
      // Main part: afterPreSubmit() made this submit wait for the OF job of this frame.
      barrier(ctx.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
      if (job && !cut) {
        recordConsume(ctx.cmd, slot, qpool_ ? static_cast<int>(qslot) : -1);
        if (qpool_) qFlags_[qslot] |= 2u;
      } else {
        recordFinal(ctx.cmd, slot, false);
      }
      barrier(ctx.cmd);
      lastSameFrame_ = true;
      lateFrames_ = 0;
      valid_ = true;
      publishStatus(true);
      return;
    }

    // One frame late: consume the OF result of the previous serial. backend = auto does not accept
    // that (worse than zero motion on fast pans: Palworld EPE 32.9 vs 15.5 px): after a second of
    // frames without the split it switches to compute.
    if (settings_.backend == Backend::Auto && ++lateFrames_ >= 60 && !wantCompute_)
      wantCompute_ = "auto: same-frame split unavailable (NVOF would be one frame late)";
    timingsBefore(ctx.cmd, qslot);
    if (r.needsInitLayout) initLayouts(ctx.cmd);
    barrier(ctx.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    uint64_t prev = s - 1;
    // Always wait for a submitted job: we overwrite its input images below.
    if (ofPrevSubmitted) {
      std::lock_guard lk(ds_->mutex);
      sync_.waitSem = ofTL_;
      sync_.waitValue = prev;
    }
    if (ofPrevSubmitted && lastJobLate_ && !cut)
      recordConsume(ctx.cmd, static_cast<uint32_t>(prev & 1), -1);
    else
      recordFinal(ctx.cmd, slot, false);
    // New luma into `slot` (after the final pass read it as "previous").
    barrier(ctx.cmd);
    recordLuma(ctx.cmd, ctx, slot, true);
    lastLumaSerial_ = s;
    // Hand this frame's pair to the OF queue (after the frame submit).
    {
      std::lock_guard lk(ds_->mutex);
      sync_.signalSem = mainTL_;
      sync_.signalValue = s;
    }
    awaitingCollect_ = true;
    if (history && recordOfJob(s, slot, qslot)) {
      lastJobSerial_ = s;
      lastJobLate_ = true;
    }
    lastSameFrame_ = false;
    valid_ = true;
    publishStatus(false);
    return;
  }

  // Compute fallback: everything in this command buffer, same-frame motion.
  if (r.needsInitLayout) initLayouts(ctx.cmd);
  barrier(ctx.cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  recordLuma(ctx.cmd, ctx, slot, false);
  lastLumaSerial_ = s;
  recordCompute(ctx.cmd, slot, history);
  barrier(ctx.cmd);
  if (history) recordPost(ctx.cmd, slot);
  recordFinal(ctx.cmd, slot, history);
  barrier(ctx.cmd);
  valid_ = true;
  publishStatus(true);
}

namespace {
[[maybe_unused]] const bool kRegistered = [] {
  registerProvider("motion", [] { return std::make_unique<MotionProvider>(); });
  return true;
}();
}  // namespace

}  // namespace refrakt::motion
