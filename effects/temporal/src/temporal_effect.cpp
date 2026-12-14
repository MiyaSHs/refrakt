// SPDX-License-Identifier: MIT-0
#include "temporal_effect.h"

#include <cstdlib>
#include <cstring>
#include <memory>

#include <refrakt/resources.h>  // ShaderCache::vkCache (shared on-disk pipeline cache)

namespace refrakt::temporal {

namespace {

// SPIR-V generated at build time (glslangValidator -x: bare list; glslc -mfmt=c: braced).
const uint32_t kTaaSpv[] =
#if REFRAKT_SPV_BRACED
#include "taa.spv.inc"
#else
{
#include "taa.spv.inc"
}
#endif
;
const uint32_t kStabSpv[] =
#if REFRAKT_SPV_BRACED
#include "stabilize.spv.inc"
#else
{
#include "stabilize.spv.inc"
}
#endif
;
const uint32_t kResolveSpv[] =
#if REFRAKT_SPV_BRACED
#include "temporal_resolve.spv.inc"
#else
{
#include "temporal_resolve.spv.inc"
}
#endif
;

constexpr VkFormat kHistoryFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkImageSubresourceRange kColorRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

EffectInfo makeInfo(Kind k) {
  EffectInfo i;
  if (k == Kind::Taa) {
    i.name = "taa";
    i.needs = {"motion", "hud_mask", "scene_cut", "history"};
  } else {
    i.name = "stabilize";
    i.needs = {"history"};   // motion / hud_mask / scene_cut used when present
    i.after = {"taa"};
  }
  i.stage = Stage::Temporal;
  i.resolutionScale = 1.0f;
  for (const auto& s : paramSpecs(k)) {
    ParamDesc d;
    d.name = s.name;
    d.type = static_cast<decltype(d.type)>(s.type);
    d.def = s.def; d.min = s.min; d.max = s.max;
    d.label = s.label;
    i.params.push_back(d);
  }
  return i;
}

VkDescriptorImageInfo imgInfo(VkSampler s, const ImageRef& r, VkImageLayout layout) {
  return VkDescriptorImageInfo{s, r.view, layout};
}

VkImageLayout samplingLayout(const ImageRef& r) {
  return (r.layout == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_IMAGE_LAYOUT_GENERAL : r.layout;
}

bool usable(const ImageRef* r) { return r && r->image != VK_NULL_HANDLE && r->view != VK_NULL_HANDLE; }

}  // namespace

TemporalEffect::TemporalEffect(Kind kind) : kind_(kind), info_(makeInfo(kind)), params_(kind) {}

TemporalEffect::~TemporalEffect() { destroy(); }

void TemporalEffect::destroy() {
  if (!vk_ || device_ == VK_NULL_HANDLE) return;
  auto* vk = vk_;
  if (mainPipe_) REFRAKT_VK(vk, DestroyPipeline)(device_, mainPipe_, nullptr);
  if (resolvePipe_) REFRAKT_VK(vk, DestroyPipeline)(device_, resolvePipe_, nullptr);
  if (mainLayout_) REFRAKT_VK(vk, DestroyPipelineLayout)(device_, mainLayout_, nullptr);
  if (resolveLayout_) REFRAKT_VK(vk, DestroyPipelineLayout)(device_, resolveLayout_, nullptr);
  if (descPool_) REFRAKT_VK(vk, DestroyDescriptorPool)(device_, descPool_, nullptr);
  if (mainSetLayout_) REFRAKT_VK(vk, DestroyDescriptorSetLayout)(device_, mainSetLayout_, nullptr);
  if (resolveSetLayout_) REFRAKT_VK(vk, DestroyDescriptorSetLayout)(device_, resolveSetLayout_, nullptr);
  if (sampler_) REFRAKT_VK(vk, DestroySampler)(device_, sampler_, nullptr);
  mainPipe_ = resolvePipe_ = VK_NULL_HANDLE;
  mainLayout_ = resolveLayout_ = VK_NULL_HANDLE;
  descPool_ = VK_NULL_HANDLE;
  mainSetLayout_ = resolveSetLayout_ = VK_NULL_HANDLE;
  sampler_ = VK_NULL_HANDLE;
  device_ = VK_NULL_HANDLE;
}

bool TemporalEffect::createPipeline(const uint32_t* words, size_t bytes, VkPipelineLayout layout,
                                    VkPipeline* out) {
  VkShaderModuleCreateInfo smci{};
  smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smci.codeSize = bytes;
  smci.pCode = words;
  VkShaderModule mod = VK_NULL_HANDLE;
  if (REFRAKT_VK(vk_, CreateShaderModule)(device_, &smci, nullptr, &mod) != VK_SUCCESS) return false;
  VkComputePipelineCreateInfo cpci{};
  cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = mod;
  cpci.stage.pName = "main";
  cpci.layout = layout;
  VkResult r = REFRAKT_VK(vk_, CreateComputePipelines)(device_, pcache_, 1, &cpci, nullptr, out);
  REFRAKT_VK(vk_, DestroyShaderModule)(device_, mod, nullptr);
  return r == VK_SUCCESS;
}

bool TemporalEffect::init(FrameContext& ctx) {
  destroy();
  device_ = ctx.device;
  vk_ = ctx.vk;
  pcache_ = ctx.shaders ? ctx.shaders->vkCache() : VK_NULL_HANDLE;
  if (!vk_ || device_ == VK_NULL_HANDLE) return false;
  auto fail = [&](const char* what) {
    glue::warn("temporal/%s: init failed at %s", info_.name.c_str(), what);
    destroy();
    return false;
  };

  VkSamplerCreateInfo sci{};
  sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
  sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sci.maxLod = 0.0f;
  if (REFRAKT_VK(vk_, CreateSampler)(device_, &sci, nullptr, &sampler_) != VK_SUCCESS)
    return fail("sampler");

  // main: 0 color storage, 1 history sampler, 2 history-out storage, 3 motion, 4 conf, 5 hud
  VkDescriptorSetLayoutBinding mb[7]{};
  for (uint32_t i = 0; i < 7; ++i) {
    mb[i].binding = i;
    mb[i].descriptorCount = 1;
    mb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    mb[i].descriptorType = (i == 0 || i == 2) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                              : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  }
  VkDescriptorSetLayoutCreateInfo dl{};
  dl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dl.bindingCount = 7; dl.pBindings = mb;
  if (REFRAKT_VK(vk_, CreateDescriptorSetLayout)(device_, &dl, nullptr, &mainSetLayout_) != VK_SUCCESS)
    return fail("set layout");

  VkDescriptorSetLayoutBinding rb[2]{};
  for (uint32_t i = 0; i < 2; ++i) {
    rb[i].binding = i;
    rb[i].descriptorCount = 1;
    rb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    rb[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                  : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  }
  dl.bindingCount = 2; dl.pBindings = rb;
  if (REFRAKT_VK(vk_, CreateDescriptorSetLayout)(device_, &dl, nullptr, &resolveSetLayout_) != VK_SUCCESS)
    return fail("resolve set layout");

  VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TemporalPush)};
  VkPipelineLayoutCreateInfo pl{};
  pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pl.setLayoutCount = 1; pl.pSetLayouts = &mainSetLayout_;
  pl.pushConstantRangeCount = 1; pl.pPushConstantRanges = &pr;
  if (REFRAKT_VK(vk_, CreatePipelineLayout)(device_, &pl, nullptr, &mainLayout_) != VK_SUCCESS)
    return fail("pipeline layout");
  VkPushConstantRange rpr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ResolvePush)};
  pl.pSetLayouts = &resolveSetLayout_; pl.pPushConstantRanges = &rpr;
  if (REFRAKT_VK(vk_, CreatePipelineLayout)(device_, &pl, nullptr, &resolveLayout_) != VK_SUCCESS)
    return fail("resolve pipeline layout");

  bool ok = kind_ == Kind::Taa ? createPipeline(kTaaSpv, sizeof(kTaaSpv), mainLayout_, &mainPipe_)
                               : createPipeline(kStabSpv, sizeof(kStabSpv), mainLayout_, &mainPipe_);
  if (!ok) return fail("main pipeline");
  if (!createPipeline(kResolveSpv, sizeof(kResolveSpv), resolveLayout_, &resolvePipe_))
    return fail("resolve pipeline");

  VkDescriptorPoolSize sizes[2] = {
    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3 * kRing},
    {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6 * kRing},
  };
  VkDescriptorPoolCreateInfo dp{};
  dp.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dp.maxSets = 2 * kRing; dp.poolSizeCount = 2; dp.pPoolSizes = sizes;
  if (REFRAKT_VK(vk_, CreateDescriptorPool)(device_, &dp, nullptr, &descPool_) != VK_SUCCESS)
    return fail("descriptor pool");
  std::array<VkDescriptorSetLayout, kRing> ml, rl;
  ml.fill(mainSetLayout_); rl.fill(resolveSetLayout_);
  VkDescriptorSetAllocateInfo ai{};
  ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  ai.descriptorPool = descPool_; ai.descriptorSetCount = kRing; ai.pSetLayouts = ml.data();
  if (REFRAKT_VK(vk_, AllocateDescriptorSets)(device_, &ai, mainSets_.data()) != VK_SUCCESS)
    return fail("descriptor sets");
  ai.pSetLayouts = rl.data();
  if (REFRAKT_VK(vk_, AllocateDescriptorSets)(device_, &ai, resolveSets_.data()) != VK_SUCCESS)
    return fail("resolve descriptor sets");

  tracker_.forceReset();
  lastHistory_ = {};
  return true;
}

void TemporalEffect::setParam(std::string_view name, float v) {
  if (!params_.set(name, v)) glue::warn("temporal/%s: unknown param", info_.name.c_str());
}

void TemporalEffect::record(FrameContext& ctx) {
  if (!mainPipe_ || !resolvePipe_ || !usable(&ctx.color)) return;
  const VkExtent2D ext = ctx.color.extent;
  if (ext.width == 0 || ext.height == 0) return;

  const ImageRef* hist[2] = {glue::poolImage(ctx, this, "temporal.history0", ext, kHistoryFormat),
                             glue::poolImage(ctx, this, "temporal.history1", ext, kHistoryFormat)};
  if (!usable(hist[0]) || !usable(hist[1])) {
    if (!warnedNoPool_) glue::warn("temporal/%s: no history images, passing through", info_.name.c_str());
    warnedNoPool_ = true;
    tracker_.forceReset();
    return;
  }

  // Fresh pool images (first use, resize, re-creation) -> UNDEFINED -> GENERAL + reset.
  VkImageMemoryBarrier fresh[2];
  uint32_t freshCount = 0;
  for (int i = 0; i < 2; ++i) {
    if (hist[i]->image == lastHistory_[size_t(i)]) continue;
    lastHistory_[size_t(i)] = hist[i]->image;
    VkImageMemoryBarrier b{};
  b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = hist[i]->image;
    b.subresourceRange = kColorRange;
    fresh[freshCount++] = b;
  }
  if (freshCount) ++historyGen_;

  // Providers (all optional at runtime; the shader is told what is bound).
  const Provider* motion = glue::findProvider(ctx, "motion");
  const Provider* hud = glue::findProvider(ctx, "hud_mask");
  const Provider* cut = glue::findProvider(ctx, "scene_cut");
  const ImageRef* mvImg = motion ? motion->output() : nullptr;
  const ImageRef* confImg = motion ? motion->output2() : nullptr;
  const ImageRef* hudImg = hud ? hud->output() : nullptr;
  if (!usable(mvImg)) { mvImg = nullptr; confImg = nullptr; }
  if (!usable(confImg)) confImg = nullptr;
  if (!usable(hudImg)) hudImg = nullptr;
  const bool sceneCut = cut && cut->scalar() >= 0.5f;

  const auto d = tracker_.begin({ctx.frameIndex, ext.width, ext.height, historyGen_, sceneCut});
  const ImageRef& hIn = *hist[d.readIdx];
  const ImageRef& hOut = *hist[d.writeIdx];

  TemporalPush pc{};
  pc.size[0] = float(ext.width); pc.size[1] = float(ext.height);
  pc.invSize[0] = 1.0f / pc.size[0]; pc.invSize[1] = 1.0f / pc.size[1];
  pc.frame = uint32_t(ctx.frameIndex);
  params_.setProfile(profileForSource(motionSourceOf(motion)));
  if (params_.profile() != lastProfile_) {
    glue::info("temporal/%s: motion profile %s", info_.name.c_str(),
               params_.profile() == MotionProfile::Exact ? "exact (engine motion)" : "estimated (optical flow)");
    lastProfile_ = params_.profile();
  }
  pc.flags = params_.pack(pc.p);
  if (d.reset) pc.flags |= kFlagReset;
  if (mvImg) pc.flags |= kFlagHasMotion;
  if (confImg) pc.flags |= kFlagHasConf;
  if (hudImg) pc.flags |= kFlagHasHud;
  // Depth is optional (not in `needs`: taa must not start the depth daemon by itself).
  const Provider* depthP = mvImg ? glue::findProvider(ctx, "depth") : nullptr;
  const ImageRef* depthImg = depthP ? depthP->output() : nullptr;
  if (!usable(depthImg)) depthImg = nullptr;
  static const char* dilateEnv = std::getenv("REFRAKT_TEMPORAL_DEPTH_DILATE");
  if (depthDilateOn(params_.get("depth_dilate"), dilateEnv, depthImg != nullptr))
    pc.flags |= kFlagDepthDilate;
  else
    depthImg = nullptr;

  // Descriptors (ring so we never touch a set still used by an in-flight frame).
  const uint32_t slot = ring_;
  ring_ = (ring_ + 1) % kRing;
  const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;
  VkDescriptorImageInfo ii[7] = {
    imgInfo(VK_NULL_HANDLE, ctx.color, G),
    imgInfo(sampler_, hIn, G),
    imgInfo(VK_NULL_HANDLE, hOut, G),
    mvImg ? imgInfo(sampler_, *mvImg, samplingLayout(*mvImg)) : imgInfo(sampler_, hIn, G),
    confImg ? imgInfo(sampler_, *confImg, samplingLayout(*confImg)) : imgInfo(sampler_, hIn, G),
    hudImg ? imgInfo(sampler_, *hudImg, samplingLayout(*hudImg)) : imgInfo(sampler_, hIn, G),
    depthImg ? imgInfo(sampler_, *depthImg, samplingLayout(*depthImg)) : imgInfo(sampler_, hIn, G),
  };
  VkDescriptorImageInfo ri[2] = {imgInfo(VK_NULL_HANDLE, ctx.color, G), imgInfo(sampler_, hOut, G)};
  VkWriteDescriptorSet w[9]{};
  for (uint32_t i = 0; i < 9; ++i) {
    w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[i].descriptorCount = 1;
    const bool main = i < 7;
    const uint32_t b = main ? i : i - 7;
    w[i].dstSet = main ? mainSets_[slot] : resolveSets_[slot];
    w[i].dstBinding = b;
    w[i].descriptorType = (main ? (b == 0 || b == 2) : b == 0) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[i].pImageInfo = main ? &ii[b] : &ri[b];
  }
  REFRAKT_VK(vk_, UpdateDescriptorSets)(device_, 9, w, 0, nullptr);

  VkCommandBuffer cmd = ctx.cmd;
  // Prior writes (earlier effects/providers/copies, last frame's history) -> our reads.
  VkMemoryBarrier mb{};
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  REFRAKT_VK(vk_, CmdPipelineBarrier)(
      cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, freshCount, fresh);

  const uint32_t gx = (ext.width + 7) / 8, gy = (ext.height + 7) / 8;
  REFRAKT_VK(vk_, CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mainPipe_);
  REFRAKT_VK(vk_, CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mainLayout_, 0, 1,
                                         &mainSets_[slot], 0, nullptr);
  REFRAKT_VK(vk_, CmdPushConstants)(cmd, mainLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
  REFRAKT_VK(vk_, CmdDispatch)(cmd, gx, gy, 1);

  // history-out write -> resolve read; colour read (WAR) -> resolve write.
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  REFRAKT_VK(vk_, CmdPipelineBarrier)(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr,
                                      0, nullptr);

  ResolvePush rp{};
  rp.size[0] = pc.size[0]; rp.size[1] = pc.size[1];
  rp.invSize[0] = pc.invSize[0]; rp.invSize[1] = pc.invSize[1];
  rp.sharpen = params_.sharpenAmount();
  rp.flags = params_.sharpenEnabled() && (pc.flags & kDebugMask) == 0 ? kFlagSharpen : 0u;
  if (kind_ == Kind::Taa) rp.flags |= kResolveAlphaWeight;  // taa.comp: history alpha = weight used
  REFRAKT_VK(vk_, CmdBindPipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resolvePipe_);
  REFRAKT_VK(vk_, CmdBindDescriptorSets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resolveLayout_, 0, 1,
                                         &resolveSets_[slot], 0, nullptr);
  REFRAKT_VK(vk_, CmdPushConstants)(cmd, resolveLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rp), &rp);
  REFRAKT_VK(vk_, CmdDispatch)(cmd, gx, gy, 1);

  // Make our colour write visible to whatever runs next (compute or transfer).
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                     VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  REFRAKT_VK(vk_, CmdPipelineBarrier)(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                      0, 1, &mb, 0, nullptr, 0, nullptr);
}

// ---- registration ----------------------------------------------------------------
namespace {
struct Registrar {
  Registrar() {
    registerEffect("taa", [] { return std::unique_ptr<Effect>(new TemporalEffect(Kind::Taa)); });
    registerEffect("stabilize",
                   [] { return std::unique_ptr<Effect>(new TemporalEffect(Kind::Stabilize)); });
  }
};
const Registrar kRegistrar;
}  // namespace

// Referencing this from the layer forces this object file (and so the static
// registrar above) to be linked even without link_whole.
void registerTemporalEffects() {}

}  // namespace refrakt::temporal
