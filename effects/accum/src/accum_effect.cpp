// SPDX-License-Identifier: MIT-0
// "accumulate" (Stage::Temporal): vendor-neutral FSR2-style temporal accumulator
// at native resolution (DLAA-like, no jitter). Runs AMD FidelityFX FSR2's own GPU
// passes (MIT, third_party/fidelityfx, compiled from GLSL at build time):
//   prep (ours)  providers -> full-res motion px / inverse depth / reactive
//   luminance pyramid (SPD) -> shading-change mip + auto exposure
//   reconstruct previous depth + dilate motion
//   depth clip -> prepared colour + dilated reactive
//   lock -> new locks
//   accumulate -> history + output written straight into ctx.color
// The host logic mirrors ffx_fsr2.cpp (resource ping-pong, resets, constants).
#include "accum_consts.h"

#include <refrakt/dispatch.h>
#include <refrakt/effect.h>
#include <refrakt/frame.h>
#include <refrakt/log.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "accum_prep_spv.h"
#include "fsr2_accumulate_spv.h"
#include "fsr2_depth_clip_spv.h"
#include "fsr2_lock_spv.h"
#include "fsr2_luminance_pyramid_spv.h"
#include "fsr2_reconstruct_spv.h"

namespace refrakt::accum {
namespace {

constexpr VkDescriptorType S = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr VkDescriptorType I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
constexpr VkDescriptorType U = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr VkDescriptorType P = VK_DESCRIPTOR_TYPE_SAMPLER;
constexpr VkDescriptorType C = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
constexpr uint32_t kRing = 8;
constexpr uint32_t kUboStride = 512;     // fsr2 cb at +0, spd cb at +256 (>= any alignment)
constexpr VkImageSubresourceRange kRange0{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

struct Bind { uint32_t binding; VkDescriptorType type; };

enum PassId { kPrep, kPyramid, kReconstruct, kDepthClip, kLock, kAccumulate, kPassCount };

// Binding tables = the FSR2_BIND_* defines of each vendored *_pass.glsl that the
// compiled shader actually uses (glslangValidator -q reflection).
const std::vector<Bind> kBinds[kPassCount] = {
  /* prep */ {{0, C}, {1, C}, {2, C}, {3, C}, {4, I}, {5, I}, {6, I}},
  /* pyramid */ {{0, S}, {1001, P}, {2001, I}, {2002, I}, {2003, I}, {2004, I}, {3000, U}, {3001, U}},
  /* reconstruct */ {{0, S}, {1, S}, {2, S}, {3, S}, {2005, I}, {2006, I}, {2007, I}, {2011, I}, {3000, U}},
  /* depth clip */ {{0, S}, {1, S}, {2, S}, {3, S}, {4, S}, {6, S}, {7, S}, {8, S}, {9, S}, {10, S},
                    {1001, P}, {2012, I}, {2013, I}, {3000, U}},
  /* lock */ {{0, S}, {2001, I}, {2002, I}, {3000, U}},
  /* accumulate */ {{0, S}, {1, S}, {2, S}, {3, S}, {4, S}, {6, S}, {10, S}, {12, S}, {1001, P},
                    {2013, I}, {2014, I}, {2015, I}, {2016, I}, {2017, I}, {3000, U}},
};

struct PrepPush {
  float size[2], invSize[2];
  uint32_t flags;
  float motionScale, hudReactive, confReactive, flatDepth, maxMotion;
};

// A descriptor value: image view (+ sampler for combined), or UBO offset.
struct Res {
  uint32_t binding;
  VkImageView view = VK_NULL_HANDLE;
  uint32_t uboOffset = 0;
  uint32_t uboSize = 0;
};

bool usable(const ImageRef* r) { return r && r->image != VK_NULL_HANDLE && r->view != VK_NULL_HANDLE; }

template <typename... A>
void warn(const char* fmt, A... a) {
  // no arguments: pass the text through "%s" (-Werror=format-security in distro builds)
  if constexpr (sizeof...(A) == 0) refrakt::log(refrakt::Level::Warn, "%s", fmt);
  else refrakt::log(refrakt::Level::Warn, fmt, a...);
}

class AccumEffect final : public Effect {
 public:
  AccumEffect() {
    info_.name = "accumulate";
    info_.stage = Stage::Temporal;
    info_.needs = {"motion", "hud_mask", "scene_cut", "history"};
    info_.after = {"taa"};
    auto add = [&](const char* n, float def, float mn, float mx, const char* label) {
      ParamDesc d; d.name = n; d.type = ParamDesc::Float; d.def = def; d.min = mn; d.max = mx; d.label = label;
      info_.params.push_back(d);
    };
    add("motion_scale", 1.0f, -4.0f, 4.0f, "Motion vector scale");
    add("hud_reactive", 0.9f, 0.0f, 1.0f, "HUD reactivity (1 = no history on HUD)");
    add("conf_reactive", 0.5f, 0.0f, 1.0f, "Reactivity where motion confidence is low");
    add("flat_depth", 0.5f, 0.0f, 1.0f, "Depth used when no depth provider");
    add("use_depth", 1.0f, 0.0f, 1.0f, "Use depth provider when present");
    info_.params.back().type = ParamDesc::Bool;
    for (const auto& p : info_.params) params_.push_back(p.def);
  }
  ~AccumEffect() override { destroy(); }

  const EffectInfo& info() const override { return info_; }
  bool init(FrameContext& ctx) override;
  void setParam(std::string_view name, float v) override {
    if (fallback_) return;  // taa keeps its own defaults ([effect.taa] is not applied here)
    for (size_t i = 0; i < info_.params.size(); ++i)
      if (info_.params[i].name == name) { params_[i] = v; return; }
    warn("accumulate: unknown param");
  }
  void record(FrameContext& ctx) override;
  void resize(VkExtent2D e) override {
    needReset_ = true;
    if (fallback_) fallback_->resize(e);
  }

 private:
  struct Pass {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kRing> sets{};
  };
  struct LumaChain {             // own image: needs a mip chain, the pool has single-mip images
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView all = VK_NULL_HANDLE, mip4 = VK_NULL_HANDLE, mip5 = VK_NULL_HANDLE;
    VkExtent2D ext{0, 0};
    uint32_t levels = 0;
  };

  float param(size_t i) const { return params_[i]; }
  bool makePass(PassId id, const uint32_t* words, size_t bytes, uint32_t pushBytes);
  void destroy();
  void destroyLuma();
  bool ensureLuma(VkExtent2D ext);
  void write(PassId id, uint32_t slot, std::initializer_list<Res> res);
  void dispatch(VkCommandBuffer cmd, PassId id, uint32_t slot, uint32_t gx, uint32_t gy,
                const void* push = nullptr, uint32_t pushBytes = 0);
  void barrier(VkCommandBuffer cmd);

  EffectInfo info_;
  std::vector<float> params_;
  VkDevice device_ = VK_NULL_HANDLE;
  const DeviceDispatch* vk_ = nullptr;
  ResourcePool* pool_ = nullptr;
  VkSampler linear_ = VK_NULL_HANDLE;
  VkDescriptorPool descPool_ = VK_NULL_HANDLE;
  std::array<Pass, kPassCount> passes_{};
  LumaChain luma_{};
  BufferRef* ubo_ = nullptr;
  uint32_t ring_ = 0;
  int32_t fsrFrame_ = 0;
  uint32_t resourceFrame_ = 0;
  bool needReset_ = true;
  bool warned_ = false;
  std::vector<VkImage> lastImages_;
  char owner_[40]{};
  // FSR2 passes are SPIR-V 1.3 with subgroup ops: on a Vulkan 1.0 app/device or
  // without the subgroup features the effect runs refrakt's own "taa" instead.
  std::unique_ptr<Effect> fallback_;
};

// Why the FSR2 passes can't run on this device, or nullptr if they can.
const char* fsr2Unsupported(const FrameContext& ctx) {
  if (ctx.apiVersion && ctx.apiVersion < VK_API_VERSION_1_1) return "Vulkan 1.0 app (FSR2 passes need 1.1)";
  if (!ctx.vk || !ctx.vk->GetPhysicalDeviceProperties2 || !ctx.phys) return ctx.apiVersion ? "no vkGetPhysicalDeviceProperties2" : nullptr;
  VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg};
  ctx.vk->GetPhysicalDeviceProperties2(ctx.phys, &p2);
  if (!(sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)) return "no subgroup ops in compute shaders";
  const VkSubgroupFeatureFlags need = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                      VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                                      VK_SUBGROUP_FEATURE_QUAD_BIT;
  if ((sg.supportedOperations & need) != need) return "missing subgroup operations";
  return nullptr;
}

void AccumEffect::destroyLuma() {
  if (!vk_ || !device_) return;
  for (VkImageView v : {luma_.all, luma_.mip4, luma_.mip5})
    if (v) vk_->DestroyImageView(device_, v, nullptr);
  if (luma_.image) vk_->DestroyImage(device_, luma_.image, nullptr);
  if (luma_.mem) vk_->FreeMemory(device_, luma_.mem, nullptr);
  luma_ = {};
}

void AccumEffect::destroy() {
  if (!vk_ || device_ == VK_NULL_HANDLE) return;
  destroyLuma();
  for (auto& p : passes_) {
    if (p.pipe) vk_->DestroyPipeline(device_, p.pipe, nullptr);
    if (p.layout) vk_->DestroyPipelineLayout(device_, p.layout, nullptr);
    if (p.dsl) vk_->DestroyDescriptorSetLayout(device_, p.dsl, nullptr);
    p = {};
  }
  if (descPool_) vk_->DestroyDescriptorPool(device_, descPool_, nullptr);
  if (linear_) vk_->DestroySampler(device_, linear_, nullptr);
  descPool_ = VK_NULL_HANDLE;
  linear_ = VK_NULL_HANDLE;
  if (pool_ && owner_[0]) pool_->release(owner_);
  ubo_ = nullptr;
  device_ = VK_NULL_HANDLE;
}

bool AccumEffect::makePass(PassId id, const uint32_t* words, size_t bytes, uint32_t pushBytes) {
  Pass& p = passes_[id];
  std::vector<VkDescriptorSetLayoutBinding> lb;
  for (const Bind& b : kBinds[id]) {
    VkDescriptorSetLayoutBinding x{};
    x.binding = b.binding;
    x.descriptorType = b.type;
    x.descriptorCount = 1;
    x.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    lb.push_back(x);
  }
  VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dl.bindingCount = uint32_t(lb.size());
  dl.pBindings = lb.data();
  if (vk_->CreateDescriptorSetLayout(device_, &dl, nullptr, &p.dsl) != VK_SUCCESS) return false;
  VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.setLayoutCount = 1;
  pl.pSetLayouts = &p.dsl;
  pl.pushConstantRangeCount = pushBytes ? 1 : 0;
  pl.pPushConstantRanges = pushBytes ? &pr : nullptr;
  if (vk_->CreatePipelineLayout(device_, &pl, nullptr, &p.layout) != VK_SUCCESS) return false;
  VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  smci.codeSize = bytes;
  smci.pCode = words;
  VkShaderModule mod = VK_NULL_HANDLE;
  if (vk_->CreateShaderModule(device_, &smci, nullptr, &mod) != VK_SUCCESS) return false;
  VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = mod;
  cpci.stage.pName = "main";
  cpci.layout = p.layout;
  VkResult r = vk_->CreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipe);
  vk_->DestroyShaderModule(device_, mod, nullptr);
  if (r != VK_SUCCESS) return false;
  std::array<VkDescriptorSetLayout, kRing> layouts;
  layouts.fill(p.dsl);
  VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = descPool_;
  ai.descriptorSetCount = kRing;
  ai.pSetLayouts = layouts.data();
  return vk_->AllocateDescriptorSets(device_, &ai, p.sets.data()) == VK_SUCCESS;
}

bool AccumEffect::init(FrameContext& ctx) {
  destroy();
  device_ = ctx.device;
  vk_ = ctx.vk;
  pool_ = ctx.pool;
  if (!vk_ || !device_ || !pool_) return false;
  fallback_.reset();
  if (const char* why = fsr2Unsupported(ctx)) {
    fallback_ = createEffect("taa");
    if (fallback_ && fallback_->init(ctx)) {
      warn("accumulate: %s; running refrakt's taa instead", why);
      return true;
    }
    fallback_.reset();
    warn("accumulate: %s and taa unavailable; skipped", why);
    return false;
  }
  std::snprintf(owner_, sizeof owner_, "accum@%p", static_cast<void*>(this));
  auto fail = [&](const char* what) {
    warn("accumulate: init failed at %s", what);
    destroy();
    return false;
  };

  VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
  sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
  sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sci.maxLod = 16.0f;
  if (vk_->CreateSampler(device_, &sci, nullptr, &linear_) != VK_SUCCESS) return fail("sampler");

  uint32_t counts[5] = {};  // S I U P C
  for (const auto& t : kBinds)
    for (const Bind& b : t)
      ++counts[b.type == S ? 0 : b.type == I ? 1 : b.type == U ? 2 : b.type == P ? 3 : 4];
  const VkDescriptorType types[5] = {S, I, U, P, C};
  VkDescriptorPoolSize sizes[5];
  for (int i = 0; i < 5; ++i) sizes[i] = {types[i], counts[i] * kRing};
  VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  dp.maxSets = kPassCount * kRing;
  dp.poolSizeCount = 5;
  dp.pPoolSizes = sizes;
  if (vk_->CreateDescriptorPool(device_, &dp, nullptr, &descPool_) != VK_SUCCESS) return fail("descriptor pool");

  if (!makePass(kPrep, rfx_accum_prep, sizeof rfx_accum_prep, sizeof(PrepPush))) return fail("prep");
  if (!makePass(kPyramid, rfx_fsr2_luminance_pyramid, sizeof rfx_fsr2_luminance_pyramid, 0)) return fail("pyramid");
  if (!makePass(kReconstruct, rfx_fsr2_reconstruct, sizeof rfx_fsr2_reconstruct, 0)) return fail("reconstruct");
  if (!makePass(kDepthClip, rfx_fsr2_depth_clip, sizeof rfx_fsr2_depth_clip, 0)) return fail("depth clip");
  if (!makePass(kLock, rfx_fsr2_lock, sizeof rfx_fsr2_lock, 0)) return fail("lock");
  if (!makePass(kAccumulate, rfx_fsr2_accumulate, sizeof rfx_fsr2_accumulate, 0)) return fail("accumulate");

  ubo_ = pool_->buffer(owner_, "accum.ubo", VkDeviceSize(kUboStride) * kRing,
                       VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
  if (!ubo_ || !ubo_->mapped) return fail("uniform buffer");
  needReset_ = true;
  lastImages_.clear();
  return true;
}

bool AccumEffect::ensureLuma(VkExtent2D ext) {
  const VkExtent2D e{std::max(ext.width / 2, 1u), std::max(ext.height / 2, 1u)};
  if (luma_.image && luma_.ext.width == e.width && luma_.ext.height == e.height) return true;
  // Old image may still be in use by an in-flight frame: wait (resize only).
  if (luma_.image) vk_->DeviceWaitIdle(device_);
  destroyLuma();
  luma_.ext = e;
  luma_.levels = lumaMipLevels(ext.width, ext.height);
  VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  ici.imageType = VK_IMAGE_TYPE_2D;
  ici.format = VK_FORMAT_R16_SFLOAT;
  ici.extent = {e.width, e.height, 1};
  ici.mipLevels = luma_.levels;
  ici.arrayLayers = 1;
  ici.samples = VK_SAMPLE_COUNT_1_BIT;
  ici.tiling = VK_IMAGE_TILING_OPTIMAL;
  ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (vk_->CreateImage(device_, &ici, nullptr, &luma_.image) != VK_SUCCESS) return false;
  VkMemoryRequirements mr{};
  vk_->GetImageMemoryRequirements(device_, luma_.image, &mr);
  VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  mai.allocationSize = mr.size;
  mai.memoryTypeIndex = pool_->memoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (mai.memoryTypeIndex == UINT32_MAX ||
      vk_->AllocateMemory(device_, &mai, nullptr, &luma_.mem) != VK_SUCCESS ||
      vk_->BindImageMemory(device_, luma_.image, luma_.mem, 0) != VK_SUCCESS) {
    destroyLuma();
    return false;
  }
  auto view = [&](uint32_t base, uint32_t count, VkImageView* out) {
    VkImageViewCreateInfo v{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    v.image = luma_.image;
    v.viewType = VK_IMAGE_VIEW_TYPE_2D;
    v.format = VK_FORMAT_R16_SFLOAT;
    v.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base, count, 0, 1};
    return vk_->CreateImageView(device_, &v, nullptr, out) == VK_SUCCESS;
  };
  const uint32_t m4 = std::min<uint32_t>(kShadingChangeMip, luma_.levels - 1);
  const uint32_t m5 = std::min<uint32_t>(5, luma_.levels - 1);
  if (!view(0, luma_.levels, &luma_.all) || !view(m4, 1, &luma_.mip4) || !view(m5, 1, &luma_.mip5)) {
    destroyLuma();
    return false;
  }
  needReset_ = true;
  return true;
}

void AccumEffect::write(PassId id, uint32_t slot, std::initializer_list<Res> res) {
  VkWriteDescriptorSet w[16]{};
  VkDescriptorImageInfo ii[16]{};
  VkDescriptorBufferInfo bi[16]{};
  uint32_t n = 0;
  for (const Res& r : res) {
    VkDescriptorType t = S;
    for (const Bind& b : kBinds[id])
      if (b.binding == r.binding) t = b.type;
    w[n].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[n].dstSet = passes_[id].sets[slot];
    w[n].dstBinding = r.binding;
    w[n].descriptorCount = 1;
    w[n].descriptorType = t;
    if (t == U) {
      bi[n] = {ubo_->buffer, r.uboOffset, r.uboSize};
      w[n].pBufferInfo = &bi[n];
    } else {
      ii[n].sampler = (t == P || t == C) ? linear_ : VK_NULL_HANDLE;
      ii[n].imageView = t == P ? VK_NULL_HANDLE : r.view;
      ii[n].imageLayout = t == P ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
      w[n].pImageInfo = &ii[n];
    }
    ++n;
  }
  vk_->UpdateDescriptorSets(device_, n, w, 0, nullptr);
}

void AccumEffect::dispatch(VkCommandBuffer cmd, PassId id, uint32_t slot, uint32_t gx, uint32_t gy,
                           const void* push, uint32_t pushBytes) {
  const Pass& p = passes_[id];
  vk_->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
  vk_->CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.sets[slot], 0, nullptr);
  if (push) vk_->CmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes, push);
  vk_->CmdDispatch(cmd, gx, gy, 1);
}

void AccumEffect::barrier(VkCommandBuffer cmd) {
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                          &mb, 0, nullptr, 0, nullptr);
}

void AccumEffect::record(FrameContext& ctx) {
  if (fallback_) {
    fallback_->record(ctx);
    return;
  }
  if (!passes_[kAccumulate].pipe || !usable(&ctx.color) || !ubo_) return;
  const VkExtent2D ext = ctx.color.extent;
  if (ext.width < 64 || ext.height < 64) return;
  if (!ensureLuma(ext)) {
    if (!warned_) warn("accumulate: luminance mip chain allocation failed, passing through");
    warned_ = true;
    return;
  }

  // ---- internal resources (pool, keyed by this instance) --------------------
  const VkExtent2D one{1, 1};
  auto img = [&](const char* name, VkFormat f, VkExtent2D e) { return pool_->image(owner_, name, e, f); };
  ImageRef* mv = img("mv", VK_FORMAT_R16G16_SFLOAT, ext);
  ImageRef* depth = img("depth", VK_FORMAT_R16_SFLOAT, ext);
  ImageRef* reactive = img("reactive", VK_FORMAT_R8_UNORM, ext);
  ImageRef* tcMask = img("tcmask", VK_FORMAT_R8_UNORM, ext);
  ImageRef* exposure = img("exposure", VK_FORMAT_R32G32_SFLOAT, one);
  ImageRef* autoExp = img("autoexp", VK_FORMAT_R32G32_SFLOAT, one);
  ImageRef* atomic = img("atomic", VK_FORMAT_R32_UINT, one);
  ImageRef* recon = img("recon", VK_FORMAT_R32_UINT, ext);
  ImageRef* ddepth = img("ddepth", VK_FORMAT_R16_SFLOAT, ext);
  ImageRef* lockLuma = img("lockluma", VK_FORMAT_R16_SFLOAT, ext);
  ImageRef* newLocks = img("newlocks", VK_FORMAT_R8_UNORM, ext);
  ImageRef* prepared = img("prepared", VK_FORMAT_R16G16B16A16_SFLOAT, ext);  // YCoCg: Co/Cg are signed
  ImageRef* dreact = img("dreact", VK_FORMAT_R8G8_UNORM, ext);
  ImageRef* dmv[2] = {img("dmv0", VK_FORMAT_R16G16_SFLOAT, ext), img("dmv1", VK_FORMAT_R16G16_SFLOAT, ext)};
  ImageRef* lock[2] = {img("lock0", VK_FORMAT_R16G16_SFLOAT, ext), img("lock1", VK_FORMAT_R16G16_SFLOAT, ext)};
  ImageRef* up[2] = {img("up0", VK_FORMAT_R16G16B16A16_SFLOAT, ext), img("up1", VK_FORMAT_R16G16B16A16_SFLOAT, ext)};
  ImageRef* lh[2] = {img("lh0", VK_FORMAT_R8G8B8A8_UNORM, ext), img("lh1", VK_FORMAT_R8G8B8A8_UNORM, ext)};
  ImageRef* all[] = {mv, depth, reactive, tcMask, exposure, autoExp, atomic, recon, ddepth, lockLuma, newLocks,
                     prepared, dreact, dmv[0], dmv[1], lock[0], lock[1], up[0], up[1], lh[0], lh[1]};
  std::vector<VkImage> handles;
  for (ImageRef* r : all) {
    if (!usable(r)) {
      if (!warned_) warn("accumulate: no pool images, passing through");
      warned_ = true;
      return;
    }
    handles.push_back(r->image);
  }
  handles.push_back(luma_.image);
  const bool fresh = handles != lastImages_;
  lastImages_ = handles;

  // ---- providers --------------------------------------------------------------
  const Provider* motionP = ctx.providers ? ctx.providers->get("motion") : nullptr;
  const Provider* hudP = ctx.providers ? ctx.providers->get("hud_mask") : nullptr;
  const Provider* cutP = ctx.providers ? ctx.providers->get("scene_cut") : nullptr;
  const Provider* depthP = ctx.providers ? ctx.providers->get("depth") : nullptr;
  const ImageRef* mvIn = motionP ? motionP->output() : nullptr;
  const ImageRef* confIn = motionP ? motionP->output2() : nullptr;
  const ImageRef* hudIn = hudP ? hudP->output() : nullptr;
  const ImageRef* depthIn = (depthP && param(4) >= 0.5f) ? depthP->output() : nullptr;
  if (!usable(mvIn)) mvIn = confIn = nullptr;
  if (!usable(confIn)) confIn = nullptr;
  if (!usable(hudIn)) hudIn = nullptr;
  if (!usable(depthIn)) depthIn = nullptr;
  const bool cut = cutP && cutP->scalar() >= 0.5f;

  const bool reset = fresh || needReset_ || cut;
  needReset_ = false;
  fsrFrame_ = reset ? 0 : fsrFrame_ + 1;
  if (fresh) resourceFrame_ = 0;
  const bool odd = resourceFrame_ & 1;
  resourceFrame_ = (resourceFrame_ + 1) % 16;
  // ffx_fsr2.cpp ping-pong: odd frame reads *_2 and writes *_1.
  const int rd = odd ? 1 : 0, wr = odd ? 0 : 1;

  VkCommandBuffer cmd = ctx.cmd;
  const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;

  // ---- fresh images -> GENERAL, prior writes -> our reads/clears --------------
  {
    std::vector<VkImageMemoryBarrier> bs;
    if (fresh) {
      for (ImageRef* r : all) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = G;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = r->image;
        b.subresourceRange = kRange0;
        bs.push_back(b);
        r->layout = G;
      }
      VkImageMemoryBarrier b = bs.back();
      b.image = luma_.image;
      b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, luma_.levels, 0, 1};
      bs.push_back(b);
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                            nullptr, uint32_t(bs.size()), bs.data());
  }
  if (reset) {
    VkClearColorValue zero{};
    auto clear = [&](VkImage im, const VkClearColorValue& v, uint32_t levels = 1) {
      VkImageSubresourceRange rr{VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1};
      vk_->CmdClearColorImage(cmd, im, G, &v, 1, &rr);
    };
    if (fresh) {
      for (ImageRef* r : all)
        if (r != autoExp) clear(r->image, zero);
    } else {
      clear(lock[rd]->image, zero);
      clear(up[rd]->image, zero);
      clear(recon->image, zero);
    }
    clear(luma_.image, zero, luma_.levels);
    VkClearColorValue ae{};
    ae.float32[0] = -1.0f;
    ae.float32[1] = 1e8f;
    clear(autoExp->image, ae);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                            0, nullptr, 0, nullptr);
  }

  // ---- constants ----------------------------------------------------------------
  const uint32_t slot = ring_;
  ring_ = (ring_ + 1) % kRing;
  const uint32_t cbOff = slot * kUboStride, spdOff = cbOff + 256;
  Fsr2Constants cb = makeFsr2Constants(ext.width, ext.height, fsrFrame_, float(ctx.deltaSeconds));
  if (ctx.jitterPhases) {  // injector engine_jitter: FSR2's jitter = the projection offset in px (= ctx.jitter)
    cb.jitter[0] = ctx.jitter[0];
    cb.jitter[1] = ctx.jitter[1];
    cb.jitterSequenceLength = float(ctx.jitterPhases);
  }
  const SpdSetup spd = makeSpd(ext.width, ext.height);
  auto* base = static_cast<uint8_t*>(ubo_->mapped);
  std::memcpy(base + cbOff, &cb, sizeof cb);
  std::memcpy(base + spdOff, &spd.c, sizeof spd.c);
  const uint32_t cbSz = sizeof(Fsr2Constants), spdSz = sizeof(SpdConstants);

  // ---- descriptors --------------------------------------------------------------
  const VkImageView dummy = tcMask->view;   // zero R8 image, only read when the flag says so
  write(kPrep, slot, {{0, mvIn ? mvIn->view : dummy}, {1, confIn ? confIn->view : dummy},
                      {2, hudIn ? hudIn->view : dummy}, {3, depthIn ? depthIn->view : dummy},
                      {4, mv->view}, {5, depth->view}, {6, reactive->view}});
  write(kPyramid, slot, {{0, ctx.color.view}, {1001}, {2001, atomic->view}, {2002, luma_.mip4},
                         {2003, luma_.mip5}, {2004, autoExp->view}, {3000, {}, cbOff, cbSz},
                         {3001, {}, spdOff, spdSz}});
  // dilated MVs: odd frame writes/reads dmv[1] (=_2), previous is dmv[0]; even the reverse.
  ImageRef* dmvCur = odd ? dmv[1] : dmv[0];
  ImageRef* dmvPrev = odd ? dmv[0] : dmv[1];
  write(kReconstruct, slot, {{0, mv->view}, {1, depth->view}, {2, ctx.color.view}, {3, exposure->view},
                             {2005, recon->view}, {2006, dmvCur->view}, {2007, ddepth->view},
                             {2011, lockLuma->view}, {3000, {}, cbOff, cbSz}});
  write(kDepthClip, slot, {{0, recon->view}, {1, dmvCur->view}, {2, ddepth->view}, {3, reactive->view},
                           {4, tcMask->view}, {6, dmvPrev->view}, {7, mv->view}, {8, ctx.color.view},
                           {9, depth->view}, {10, exposure->view}, {1001}, {2012, dreact->view},
                           {2013, prepared->view}, {3000, {}, cbOff, cbSz}});
  write(kLock, slot, {{0, lockLuma->view}, {2001, newLocks->view}, {2002, recon->view}, {3000, {}, cbOff, cbSz}});
  write(kAccumulate, slot, {{0, exposure->view}, {1, dreact->view}, {2, dmvCur->view}, {3, up[rd]->view},
                            {4, lock[rd]->view}, {6, prepared->view}, {10, luma_.all}, {12, lh[rd]->view},
                            {1001}, {2013, up[wr]->view}, {2014, lock[wr]->view}, {2015, ctx.color.view},
                            {2016, newLocks->view}, {2017, lh[wr]->view}, {3000, {}, cbOff, cbSz}});

  // ---- dispatch -------------------------------------------------------------------
  PrepPush pp{};
  pp.size[0] = float(ext.width); pp.size[1] = float(ext.height);
  pp.invSize[0] = 1.0f / pp.size[0]; pp.invSize[1] = 1.0f / pp.size[1];
  pp.flags = (mvIn ? 1u : 0u) | (confIn ? 2u : 0u) | (hudIn ? 4u : 0u) | (depthIn ? 8u : 0u);
  pp.motionScale = param(0);
  pp.hudReactive = param(1);
  pp.confReactive = param(2);
  pp.flatDepth = param(3);
  pp.maxMotion = float(std::max(ext.width, ext.height));
  const uint32_t gx = (ext.width + 7) / 8, gy = (ext.height + 7) / 8;

  dispatch(cmd, kPrep, slot, gx, gy, &pp, sizeof pp);
  dispatch(cmd, kPyramid, slot, spd.groupsX, spd.groupsY);   // reads only ctx.color
  barrier(cmd);
  dispatch(cmd, kReconstruct, slot, gx, gy);
  barrier(cmd);
  dispatch(cmd, kDepthClip, slot, gx, gy);
  barrier(cmd);
  dispatch(cmd, kLock, slot, gx, gy);
  barrier(cmd);
  dispatch(cmd, kAccumulate, slot, gx, gy);

  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                     VK_ACCESS_TRANSFER_WRITE_BIT;
  vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                          nullptr, 0, nullptr);
}

struct Registrar {
  Registrar() {
    registerEffect("accumulate", [] { return std::unique_ptr<Effect>(new AccumEffect()); });
  }
};
const Registrar kRegistrar;

}  // namespace

void registerAccumEffect() {}

}  // namespace refrakt::accum
