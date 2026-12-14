// SPDX-License-Identifier: MIT-0
// Effect "dlss_dlaa" (Stage::Temporal): the driver's built-in DLSS Ray
// Reconstruction ("dlssd") or, if a Linux DLSS-SR snippet is available (BYO),
// Super Sampling, run as DLAA (render res == output res, no jitter) on the
// composited frame. Inputs: working colour, motion provider ("motion", px
// current -> previous), depth provider ("depth", inverse depth) or a flat
// dummy, and the RR guides dlssd needs (it outputs black without normals):
// view-space normals reconstructed from depth (refrakt_gtao's XeGTAO helper,
// shaders/dlss_normals.comp; flat when there is no depth), an identity
// WorldToView and a reversed-Z perspective ViewToClip for an assumed vertical
// FOV (dlss_logic.h).
#include "dlss_logic.h"
#include "ngx_feature.h"
#include "ngx_runtime.h"

#include "dlss_normals_spv.h"
#include "dlss_bias_spv.h"

#include <refrakt_dlss/dlss_layer.h>

#include <refrakt/dispatch.h>
#include <refrakt/effect.h>
#include <refrakt/log.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <span>

namespace refrakt::dlss {

namespace {

struct DeviceCtx {
  VkPhysicalDevice phys = VK_NULL_HANDLE;
  VkInstance inst = VK_NULL_HANDLE;
  PFN_vkGetInstanceProcAddr gipa = nullptr;
  PFN_vkGetDeviceProcAddr gdpa = nullptr;
  bool extsOk = false;
  bool ngxTried = false, ngxOk = false;
};

std::mutex g_mtx;
std::map<VkDevice, DeviceCtx> g_devices;
std::vector<std::string> g_extStorage;  // backing store for appended names

bool envFlag(const char* name, bool def) {
  const char* v = std::getenv(name);
  if (!v || !*v) return def;
  return !(v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F');
}

bool wanted(const std::vector<std::string>& chain) {
  const char* e = std::getenv("REFRAKT_DLSS");
  if (e && *e) return envFlag("REFRAKT_DLSS", false);
  return std::find(chain.begin(), chain.end(), "dlss_dlaa") != chain.end();
}

bool initNgxFor(VkDevice dev, DeviceCtx& d) {
  if (d.ngxTried) return d.ngxOk;
  d.ngxTried = true;
  if (!d.extsOk) {
    log(Level::Warn, "dlss_dlaa: NGX device extensions were not enabled at vkCreateDevice "
                     "(add dlss_dlaa to the chain or set REFRAKT_DLSS=1, then restart)");
    return false;
  }
  NgxCore& c = core();
  if (!c.load()) {
    log(Level::Warn, "dlss_dlaa: libnvidia-ngx.so.1 not found");
    return false;
  }
  const char* how = std::getenv("REFRAKT_NGX_INIT");
  log(Level::Info, "dlss_dlaa: NGX init via %s (%s) ...", c.path.c_str(), how && *how ? how : "ext2");
  NVSDK_NGX_Result r = c.init(d.inst, d.phys, dev, d.gipa, d.gdpa, how && *how ? how : "ext2");
  log(succeeded(r) ? Level::Info : Level::Warn, "dlss_dlaa: NGX init via %s: 0x%x %s; %s",
      c.path.c_str(), r, resultName(r), succeeded(r) ? capabilitySummary().c_str() : "");
  if (!c.modelDir.empty()) log(Level::Info, "dlss_dlaa: NGX model dir %s", c.modelDir.c_str());
  d.ngxOk = succeeded(r);
  return d.ngxOk;
}

}  // namespace

void appendDeviceExtensions(const std::vector<std::string>& chain,
                            const std::vector<VkExtensionProperties>& avail,
                            std::vector<const char*>& names, bool& modified) {
  if (!wanted(chain)) return;
  NgxCore& c = core();
  if (!c.load()) {
    log(Level::Warn, "dlss_dlaa wanted but libnvidia-ngx.so.1 could not be loaded");
    return;
  }
  std::lock_guard lk(g_mtx);
  if (g_extStorage.empty()) g_extStorage = c.requiredDeviceExtensions();
  for (const auto& e : g_extStorage) {
    bool have = false, already = false;
    for (auto& a : avail) have = have || e == a.extensionName;
    for (auto* n : names) already = already || e == n;
    if (!have) {
      log(Level::Warn, "dlss_dlaa: device extension %s not available", e.c_str());
      continue;
    }
    if (!already) {
      names.push_back(e.c_str());
      modified = true;
    }
  }
}

void onDeviceCreated(VkDevice dev, VkPhysicalDevice phys, VkInstance inst,
                     PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa,
                     const VkDeviceCreateInfo& ci) {
  std::lock_guard lk(g_mtx);
  DeviceCtx d;
  d.phys = phys;
  d.inst = inst;
  d.gipa = gipa;
  d.gdpa = gdpa;
  d.extsOk = !g_extStorage.empty();
  for (const auto& e : g_extStorage) {
    bool found = false;
    for (uint32_t i = 0; i < ci.enabledExtensionCount; ++i)
      found = found || e == ci.ppEnabledExtensionNames[i];
    d.extsOk = d.extsOk && found;
  }
  g_devices[dev] = d;
}

void onDeviceDestroyed(VkDevice dev) {
  std::lock_guard lk(g_mtx);
  auto it = g_devices.find(dev);
  if (it == g_devices.end()) return;
  const bool hadNgx = it->second.ngxOk;
  g_devices.erase(it);
  if (!hadNgx) return;
  // Called by the layer before the down-chain vkDestroyDevice, after every
  // effect (and so every NGX feature) of the device is gone. Shutdown1 crashes
  // on the driver core; the no-argument Shutdown works and makes a later init
  // on a new device (gamescope device recreation) possible.
  int left = 0;
  for (auto& [d, ctx] : g_devices) left += ctx.ngxOk ? 1 : 0;
  NgxCore& c = core();
  if (shutdownAction(left, c.Shutdown0 != nullptr, std::getenv("REFRAKT_NGX_SHUTDOWN")) ==
      ShutdownAction::Shutdown) {
    const bool ok = c.shutdown();
    log(ok ? Level::Info : Level::Warn, "dlss_dlaa: NGX shutdown %s", ok ? "ok" : "failed");
  } else {
    log(Level::Info, "dlss_dlaa: NGX kept alive (%d device(s) left)", left);
  }
}

namespace {

constexpr const char* kOwnerPrefix = "dlss_dlaa";
// Sign applied to FrameContext::jitter before it goes to NGX Jitter_Offset (set from the GMod A/B test).
constexpr float kJitterSignDefault = 1.0f;

class DlaaEffect final : public Effect {
public:
  DlaaEffect() {
    info_.name = "dlss_dlaa";
    info_.stage = Stage::Temporal;
    info_.needs = {"motion"};  // depth is used when present, else a flat dummy
    // Depth feeds NGX's depth input and the normals guide: requested, never flagged.
    // scene_cut: NGX history reset on camera cuts (2 frames late; without it only a resize resets).
    info_.optionalNeeds = {{"depth", ""}, {"scene_cut", ""}};
    info_.before = {"taa", "stabilize"};
    info_.params = {
        {"use_depth", ParamDesc::Bool, 1, 0, 1, "Use depth provider"},
        {"mv_invert", ParamDesc::Bool, 0, 0, 1, "Invert motion vectors"},
        {"mv_scale", ParamDesc::Float, 1, 0, 4, "Motion vector scale"},
        {"feature", ParamDesc::Int, 0, 0, 1, "0 = RR (dlssd), 1 = SR (needs BYO snippet)"},
        {"normals", ParamDesc::Int, 1, 0, 1, "RR normals: 0 flat (0,0,1), 1 from depth"},
        {"matrices", ParamDesc::Bool, 1, 0, 1, "Pass WorldToView / ViewToClip"},
        {"fov", ParamDesc::Float, 70, 20, 140, "Assumed vertical FOV (deg)"},
        {"depth_ratio", ParamDesc::Float, 40, 2, 1000, "Scene depth ratio far/near"},
        {"sky_cutoff", ParamDesc::Float, 0.02f, 0, 0.2f, "Sky cutoff (inverse depth)"},
        {"debug", ParamDesc::Int, 0, 0, 1, "1 = show the normals guide instead of DLSS"},
        {"jitter_sign", ParamDesc::Float, kJitterSignDefault, -1, 1, "Engine jitter sign for NGX (+1 / -1)"},
        {"bias_mask", ParamDesc::Int, 1, 0, 2,
         "Trust-current-frame mask on pixels without reliable motion: 0 off, 1 engine motion only, 2 any motion"},
        {"bias_threshold", ParamDesc::Float, 0.5f, 0, 1, "Motion confidence below which a pixel gets the mask"},
    };
    std::snprintf(owner_, sizeof owner_, "%s@%p", kOwnerPrefix, static_cast<void*>(this));
  }
  ~DlaaEffect() override {
    if (feature_.valid() && vk_ && vk_->DeviceWaitIdle) vk_->DeviceWaitIdle(device_);
    feature_.release();
    if (nPool_ && vk_) vk_->DestroyDescriptorPool(device_, nPool_, nullptr);
  }

  const EffectInfo& info() const override { return info_; }

  bool init(FrameContext& ctx) override {
    device_ = ctx.device;
    vk_ = ctx.vk;
    if (!ctx.pool || !vk_ || !vk_->CmdCopyImage || !vk_->CmdPipelineBarrier ||
        !vk_->CmdClearColorImage || !vk_->CmdBlitImage)
      return false;
    initNormalsPass(ctx);
    std::lock_guard lk(g_mtx);
    auto it = g_devices.find(ctx.device);
    if (it == g_devices.end()) {
      log(Level::Warn, "dlss_dlaa: device not registered by the layer");
      return false;
    }
    return initNgxFor(ctx.device, it->second);
  }

  void setParam(std::string_view n, float v) override {
    if (n == "use_depth") useDepth_ = v > 0.5f;
    else if (n == "mv_invert") mvInvert_ = v > 0.5f;
    else if (n == "mv_scale") mvScale_ = v;
    else if (n == "normals") normalsMode_ = static_cast<int>(v + 0.5f);
    else if (n == "matrices") matrices_ = v > 0.5f;
    else if (n == "fov") fov_ = v;
    else if (n == "depth_ratio") depthRatio_ = v;
    else if (n == "sky_cutoff") skyCutoff_ = v;
    else if (n == "debug") debug_ = v > 0.5f;
    else if (n == "jitter_sign") jitterSign_ = v < 0.f ? -1.f : 1.f;
    else if (n == "bias_mask") biasMode_ = static_cast<int>(v + 0.5f);
    else if (n == "bias_threshold") biasThreshold_ = v;
    else if (n == "feature") {
      FeatureKind k = v > 0.5f ? FeatureKind::SuperSampling : FeatureKind::RayReconstruction;
      if (k != kind_) {
        kind_ = k;
        recreate_ = true;
      }
    }
  }

  void resize(VkExtent2D) override { recreate_ = true; }

  void record(FrameContext& ctx) override {
    const VkExtent2D ext = ctx.color.extent;
    VkCommandBuffer cmd = ctx.cmd;
    if (debug_) {  // the normals guide as colour (n * 0.5 + 0.5), no NGX
      const ImageRef* d = ctx.providers ? ctx.providers->image("depth") : nullptr;
      if (d && d->layout == VK_IMAGE_LAYOUT_GENERAL) recordNormals(ctx, *d, ctx.color, true);
      return;
    }
    if (failed_) return;

    if (recreate_ || !feature_.valid() || ext.width != w_ || ext.height != h_) {
      // (Re)create this frame, evaluate from the next one.
      if (feature_.valid() && vk_->DeviceWaitIdle) vk_->DeviceWaitIdle(device_);
      feature_.release();
      NVSDK_NGX_Result r = feature_.create(device_, cmd, kind_, ext.width, ext.height,
                                           /*depthInverted*/ true, /*hwDepth*/ true);
      log(succeeded(r) ? Level::Info : Level::Warn, "dlss_dlaa: create %s %ux%u: 0x%x %s",
          featureKindName(kind_), ext.width, ext.height, r, resultName(r));
      w_ = ext.width;
      h_ = ext.height;
      recreate_ = false;
      reset_ = true;
      fresh_ = true;
      if (!succeeded(r)) {
        if (++createFailures_ >= 3) failed_ = true;
        recreate_ = true;
      }
      return;
    }

    // --- per-frame images
    ImageRef* in = ctx.pool->image(owner_, "in", ext, VK_FORMAT_R16G16B16A16_SFLOAT);
    ImageRef* nrm = ctx.pool->image(owner_, "normals", ext, VK_FORMAT_R16G16B16A16_SFLOAT);
    ImageRef* flatDepth = ctx.pool->image(owner_, "depth_flat", ext, VK_FORMAT_R16_SFLOAT);
    ImageRef* zeroMv = ctx.pool->image(owner_, "mv_zero", ext, VK_FORMAT_R16G16_SFLOAT);
    if (!in || !nrm || !flatDepth || !zeroMv) return;

    std::vector<VkImageMemoryBarrier> pre;
    auto toGeneral = [&](ImageRef* r, VkAccessFlags dst) {
      VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
      b.dstAccessMask = dst;
      b.oldLayout = r->layout;
      b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.image = r->image;
      b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      pre.push_back(b);
      r->layout = VK_IMAGE_LAYOUT_GENERAL;
    };
    // Constant images: (re)initialise when the pool hands out a new one.
    const bool constNew = nrm->layout == VK_IMAGE_LAYOUT_UNDEFINED ||
                          flatDepth->layout == VK_IMAGE_LAYOUT_UNDEFINED ||
                          zeroMv->layout == VK_IMAGE_LAYOUT_UNDEFINED;
    if (constNew) {
      for (ImageRef* r : {nrm, flatDepth, zeroMv}) {
        r->layout = VK_IMAGE_LAYOUT_UNDEFINED;
        toGeneral(r, VK_ACCESS_TRANSFER_WRITE_BIT);
      }
    }
    toGeneral(in, VK_ACCESS_TRANSFER_WRITE_BIT);
    pre.back().oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;  // overwritten entirely
    vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                            0, nullptr, 0, nullptr, static_cast<uint32_t>(pre.size()), pre.data());
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (constNew) {
      VkClearColorValue d{}, z{};
      d.float32[0] = 0.5f;
      vk_->CmdClearColorImage(cmd, flatDepth->image, VK_IMAGE_LAYOUT_GENERAL, &d, 1, &range);
      vk_->CmdClearColorImage(cmd, zeroMv->image, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &range);
      nrmState_ = NrmState::Unknown;
    }

    // colour -> in (NGX output is ctx.color itself)
    VkImageCopy cp{};
    cp.srcSubresource = cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cp.extent = {ext.width, ext.height, 1};
    vk_->CmdCopyImage(cmd, ctx.color.image, VK_IMAGE_LAYOUT_GENERAL, in->image, VK_IMAGE_LAYOUT_GENERAL, 1,
                      &cp);

    // Provider images: same extent -> used directly; different -> blit to full res.
    float mvRes = 1.f;
    const ImageRef* motion = ctx.providers ? ctx.providers->image("motion") : nullptr;
    const ImageRef* depthSrc = ctx.providers ? ctx.providers->image("depth") : nullptr;
    const ImageRef* depth = useDepth_ ? depthSrc : nullptr;
    // RR normals guide: from depth when there is depth, else flat.
    const bool fromDepth = normalsMode_ == 1 && depthSrc && depthSrc->image &&
                           depthSrc->layout == VK_IMAGE_LAYOUT_GENERAL &&
                           recordNormals(ctx, *depthSrc, *nrm);
    if (!fromDepth) {
      // Legacy flat guide (normals = 0): +Z. Fallback with depth normals on:
      // facing the camera in the view space of the matrices (-Z).
      const NrmState want = normalsMode_ == 1 ? NrmState::FlatCamera : NrmState::FlatLegacy;
      if (nrmState_ != want) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = nrm->image;
        b.subresourceRange = range;
        vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                nullptr, 0, nullptr, 1, &b);
        VkClearColorValue n{};
        n.float32[2] = want == NrmState::FlatCamera ? -1.f : 1.f;
        vk_->CmdClearColorImage(cmd, nrm->image, VK_IMAGE_LAYOUT_GENERAL, &n, 1, &range);
        nrmState_ = want;
        if (normalsMode_ == 1 && !warnedNrm_) {
          log(Level::Info, "dlss_dlaa: no depth for the normals guide yet; flat normals");
          warnedNrm_ = true;
        }
      }
    } else {
      nrmState_ = NrmState::FromDepth;
    }
    auto fitted = [&](const ImageRef* src, const char* name, VkFormat fmt) -> const ImageRef* {
      if (!src || !src->image) return nullptr;
      if (src->layout != VK_IMAGE_LAYOUT_GENERAL) return nullptr;  // providers keep GENERAL
      if (src->extent.width == ext.width && src->extent.height == ext.height) return src;
      ImageRef* dst = ctx.pool->image(owner_, name, ext, fmt);
      if (!dst) return nullptr;
      VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
      b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.image = dst->image;
      b.subresourceRange = range;
      vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                              0, nullptr, 0, nullptr, 1, &b);
      dst->layout = VK_IMAGE_LAYOUT_GENERAL;
      VkImageBlit bl{};
      bl.srcSubresource = bl.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      bl.srcOffsets[1] = {static_cast<int32_t>(src->extent.width), static_cast<int32_t>(src->extent.height), 1};
      bl.dstOffsets[1] = {static_cast<int32_t>(ext.width), static_cast<int32_t>(ext.height), 1};
      vk_->CmdBlitImage(cmd, src->image, VK_IMAGE_LAYOUT_GENERAL, dst->image, VK_IMAGE_LAYOUT_GENERAL, 1, &bl,
                        VK_FILTER_LINEAR);
      return dst;
    };
    const ImageRef* mvImg = fitted(motion, "mv_full", VK_FORMAT_R16G16_SFLOAT);
    if (mvImg && mvImg != motion && motion)
      mvRes = static_cast<float>(ext.width) / static_cast<float>(motion->extent.width);
    const ImageRef* dImg = fitted(depth, "depth_full", VK_FORMAT_R16_SFLOAT);
    if (!mvImg) {
      mvImg = zeroMv;
      if (!warnedMv_) log(Level::Warn, "dlss_dlaa: no motion provider output, using zero motion");
      warnedMv_ = true;
    }
    if (!dImg) dImg = flatDepth;

    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                            &mb, 0, nullptr, 0, nullptr);

    auto ngx = [](const ImageRef& r, bool rw) {
      NgxImage n;
      n.image = r.image;
      n.view = r.view;
      n.format = r.format;
      n.width = r.extent.width;
      n.height = r.extent.height;
      n.readWrite = rw;
      return n;
    };
    NgxImage nColor = ngx(*in, false), nOut = ngx(ctx.color, true), nDepth = ngx(*dImg, false),
             nMv = ngx(*mvImg, false), nNrm = ngx(*nrm, false);
    GuideImages g;
    g.normals = &nNrm;
    // Dynamic pixels engine-reproject could not explain (characters, props, viewmodel): bias to the
    // current frame there (no object motion vectors in Source; docs/injector.md "Camera jitter").
    NgxImage nBias;
    if (const ImageRef* bias = recordBias(ctx, ext)) {
      nBias = ngx(*bias, false);
      g.biasMask = &nBias;
    }
    if (matrices_) {
      identityMatrix(worldToView_);
      viewToClipMatrix(fov_, static_cast<float>(ext.width) / static_cast<float>(ext.height), 1.f, depthRatio_,
                       viewToClip_);
      g.worldToView = worldToView_;
      g.viewToClip = viewToClip_;
    }
    MvScale s = mvScale(mvInvert_);
    s.x *= mvScale_ * mvRes;
    s.y *= mvScale_ * mvRes;
    bool reset = reset_ || (ctx.providers && ctx.providers->scalar("scene_cut") > 0.5f);
    // injector engine_jitter: NGX takes the projection jitter in render px (DLAA: = output px).
    // ctx.jitter: pixel p shows the unjittered image at p - j (docs/contracts.md).
    // jitter_sign param; REFRAKT_DLSS_JITTER_SIGN=+1/-1 overrides it (A/B tests).
    static const float envSign = [] {
      const char* e = std::getenv("REFRAKT_DLSS_JITTER_SIGN");
      return e && *e ? (std::atof(e) < 0 ? -1.0f : 1.0f) : 0.0f;
    }();
    const float jsign = envSign != 0.f ? envSign : jitterSign_;
    feature_.jitterX = jsign * ctx.jitter[0];
    feature_.jitterY = jsign * ctx.jitter[1];
    NVSDK_NGX_Result r = feature_.evaluate(cmd, nColor, nOut, nDepth, nMv, s, reset,
                                           static_cast<float>(ctx.deltaSeconds * 1000.0), &g);
    reset_ = false;
    if (!succeeded(r)) {
      log(Level::Warn, "dlss_dlaa: evaluate failed 0x%x %s; disabling", r, resultName(r));
      failed_ = true;
    } else if (fresh_) {
      log(Level::Info, "dlss_dlaa: first evaluate ok (%s)", featureKindName(kind_));
      fresh_ = false;
    }
    // NGX wrote ctx.color with compute; make it visible to the next effect.
    vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                            &mb, 0, nullptr, 0, nullptr);
  }

private:
  enum class NrmState { Unknown, FlatLegacy, FlatCamera, FromDepth };
  static constexpr uint32_t kRing = 8;  // >= frames in flight

  // Normals-from-depth compute pass (pipeline owned by the ShaderCache).
  void initNormalsPass(FrameContext& ctx) {
    if (!ctx.shaders || !vk_->CreateDescriptorPool || nPipe_) return;
    const VkDescriptorSetLayoutBinding b[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    nDsl_ = ctx.shaders->setLayout(b);
    if (!nDsl_) return;
    VkDescriptorSetLayout l[] = {nDsl_};
    nPl_ = ctx.shaders->pipelineLayout(l, sizeof(NormalsPush));
    if (!nPl_) return;
    nPipe_ = ctx.shaders->computePipeline(
        std::span<const uint32_t>(rdlss_normals_spv, sizeof(rdlss_normals_spv) / 4), nPl_);
    sampler_ = ctx.shaders->linearSampler();
    if (!nPipe_ || !sampler_) {
      nPipe_ = VK_NULL_HANDLE;
      return;
    }
    bPipe_ = ctx.shaders->computePipeline(std::span<const uint32_t>(rdlss_bias_spv, sizeof(rdlss_bias_spv) / 4), nPl_);
    VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4 * kRing},
                                  {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * kRing}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 2 * kRing;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = ps;
    if (vk_->CreateDescriptorPool(device_, &dpi, nullptr, &nPool_) != VK_SUCCESS) {
      nPool_ = VK_NULL_HANDLE;
      nPipe_ = VK_NULL_HANDLE;
      return;
    }
    VkDescriptorSetLayout ls[kRing];
    for (auto& x : ls) x = nDsl_;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = nPool_;
    ai.descriptorSetCount = kRing;
    ai.pSetLayouts = ls;
    if (vk_->AllocateDescriptorSets(device_, &ai, nSets_) != VK_SUCCESS) nPipe_ = VK_NULL_HANDLE;
    if (bPipe_ && vk_->AllocateDescriptorSets(device_, &ai, bSets_) != VK_SUCCESS) bPipe_ = VK_NULL_HANDLE;
  }

  // Bias mask from the motion confidence (dlss_bias.comp, normals pipeline layout).
  const ImageRef* recordBias(FrameContext& ctx, VkExtent2D ext) {
    if (biasMode_ == 0 || !bPipe_ || !ctx.providers) return nullptr;
    if (biasMode_ == 1 && ctx.providers->scalar("motion") != float(kMotionEngine)) return nullptr;
    const ImageRef* conf = ctx.providers->image("motion.2");
    if (!conf || !conf->image || !conf->view || conf->layout != VK_IMAGE_LAYOUT_GENERAL) return nullptr;
    ImageRef* out = ctx.pool->image(owner_, "bias", ext, VK_FORMAT_R16G16B16A16_SFLOAT);
    if (!out) return nullptr;
    VkCommandBuffer cmd = ctx.cmd;
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;  // overwritten entirely
    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = out->image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                            0, nullptr, 1, &b);
    out->layout = VK_IMAGE_LAYOUT_GENERAL;
    const uint32_t ring = std::min(kRing, frameRingSize(ctx, 2));
    VkDescriptorSet set = bSets_[ctx.frameIndex % ring];
    VkDescriptorImageInfo ci{sampler_, conf->view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo oi{VK_NULL_HANDLE, out->view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[3] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                 {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    w[0].dstSet = w[1].dstSet = w[2].dstSet = set;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[0].pImageInfo = &ci;
    w[1].dstBinding = 1;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[1].pImageInfo = &oi;
    w[2].dstBinding = 2;
    w[2].descriptorCount = 1;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[2].pImageInfo = &ci;
    vk_->UpdateDescriptorSets(device_, 3, w, 0, nullptr);
    struct {
      float size[2];
      float threshold, strength, pad[3];
    } pc{{static_cast<float>(ext.width), static_cast<float>(ext.height)}, biasThreshold_, 1.f, {0, 0, 0}};
    static_assert(sizeof(pc) == sizeof(NormalsPush));
    vk_->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bPipe_);
    vk_->CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nPl_, 0, 1, &set, 0, nullptr);
    vk_->CmdPushConstants(cmd, nPl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vk_->CmdDispatch(cmd, (ext.width + 7) / 8, (ext.height + 7) / 8, 1);
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb,
                            0, nullptr, 0, nullptr);
    if (!loggedBias_) {
      log(Level::Info, "dlss_dlaa: bias-current-colour mask from the motion confidence (< %.2f) on",
          static_cast<double>(biasThreshold_));
      loggedBias_ = true;
    }
    return out;
  }

  struct NormalsPush {
    float size[2];
    float vfovDeg, depthRatio, skyCutoff, encode;
    float hasUncert;  // depth.2 bound at binding 2
  };

  // AI depth's uncertainty (depth.2), if the provider has one, else depth is bound
  // there and ignored.
  static const ImageRef* uncertainty(const FrameContext& ctx) {
    const ImageRef* u = ctx.providers ? ctx.providers->image("depth.2") : nullptr;
    return u && u->image && u->view && u->layout == VK_IMAGE_LAYOUT_GENERAL ? u : nullptr;
  }

  bool recordNormals(FrameContext& ctx, const ImageRef& depth, const ImageRef& nrm, bool encode = false) {
    if (!nPipe_) return false;
    VkCommandBuffer cmd = ctx.cmd;
    const uint32_t ring = std::min(kRing, frameRingSize(ctx, 2));
    VkDescriptorSet set = nSets_[ctx.frameIndex % ring];
    VkDescriptorImageInfo di{sampler_, depth.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo oi{VK_NULL_HANDLE, nrm.view, VK_IMAGE_LAYOUT_GENERAL};
    const ImageRef* unc = uncertainty(ctx);
    VkDescriptorImageInfo ui{sampler_, unc ? unc->view : depth.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[3] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET},
                                 {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    w[0].dstSet = w[1].dstSet = w[2].dstSet = set;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[0].pImageInfo = &di;
    w[1].dstBinding = 1;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[1].pImageInfo = &oi;
    w[2].dstBinding = 2;
    w[2].descriptorCount = 1;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[2].pImageInfo = &ui;
    vk_->UpdateDescriptorSets(device_, 3, w, 0, nullptr);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                            0, nullptr, 0, nullptr);
    NormalsPush pc{{static_cast<float>(nrm.extent.width), static_cast<float>(nrm.extent.height)},
                   fov_, depthRatio_, skyCutoff_, encode ? 1.f : 0.f, unc ? 1.f : 0.f};
    vk_->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nPipe_);
    vk_->CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, nPl_, 0, 1, &set, 0, nullptr);
    vk_->CmdPushConstants(cmd, nPl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vk_->CmdDispatch(cmd, (nrm.extent.width + 7) / 8, (nrm.extent.height + 7) / 8, 1);
    if (!loggedNrm_ && !encode) {
      log(Level::Info, "dlss_dlaa: normals guide from depth (fov %.0f, depth ratio %.0f)%s",
          static_cast<double>(fov_), static_cast<double>(depthRatio_), matrices_ ? ", camera matrices passed" : "");
      loggedNrm_ = true;
    }
    return true;
  }

  EffectInfo info_;
  char owner_[48];
  VkDevice device_ = VK_NULL_HANDLE;
  const DeviceDispatch* vk_ = nullptr;
  DlaaFeature feature_;
  FeatureKind kind_ = FeatureKind::RayReconstruction;
  uint32_t w_ = 0, h_ = 0;
  bool useDepth_ = true, mvInvert_ = false, recreate_ = false, reset_ = true, fresh_ = true;
  bool failed_ = false, warnedMv_ = false, warnedNrm_ = false, loggedNrm_ = false, debug_ = false;
  int normalsMode_ = 1;
  bool matrices_ = true;
  float fov_ = 70.f, depthRatio_ = 40.f, skyCutoff_ = 0.02f;
  float worldToView_[16]{}, viewToClip_[16]{};
  NrmState nrmState_ = NrmState::Unknown;
  VkDescriptorSetLayout nDsl_ = VK_NULL_HANDLE;
  VkPipelineLayout nPl_ = VK_NULL_HANDLE;
  VkPipeline nPipe_ = VK_NULL_HANDLE;
  VkSampler sampler_ = VK_NULL_HANDLE;
  VkDescriptorPool nPool_ = VK_NULL_HANDLE;
  VkDescriptorSet nSets_[kRing]{};
  VkPipeline bPipe_ = VK_NULL_HANDLE;  // dlss_bias.comp
  VkDescriptorSet bSets_[kRing]{};
  int biasMode_ = 1;
  float biasThreshold_ = 0.5f;
  bool loggedBias_ = false;
  int createFailures_ = 0;
  float mvScale_ = 1.f;
  float jitterSign_ = kJitterSignDefault;
};

const bool g_registered = [] {
  registerEffect("dlss_dlaa", [] { return std::unique_ptr<Effect>(new DlaaEffect()); });
  return true;
}();

}  // namespace

}  // namespace refrakt::dlss
