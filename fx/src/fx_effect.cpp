// SPDX-License-Identifier: MIT-0
// Runs one technique of a ReShade .fx effect on the frame (FrameContext::color).
//
// Frame flow (all refrakt-owned images stay in VK_IMAGE_LAYOUT_GENERAL):
//   1. upload uniforms (vkCmdUpdateBuffer)
//   2. CopyIn  (compute): ctx.color (storage, RGBA16F) -> bb_[0]
//      Depth   (compute): depth provider (inverse depth) -> depth_ (R32F, ReShade raw depth)
//   3. technique passes. A pass that renders to the back buffer samples bb_[cur]
//      and renders into bb_[1-cur] (after copying cur -> other, so discard/blend
//      behave like rendering in place), then cur flips. Parity is static, so all
//      pass descriptor sets are written once at build time.
//   4. CopyOut (compute): bb_[final] -> ctx.color
//
// Building (compile + images + ~1 pipeline per pass) runs on a worker thread
// (startBuild): CRCGI's 55 passes take 20-80 s of driver compiles the first
// time, ~4 s from the pipeline cache. Until it finishes, ready() is false and
// record() passes the frame through; the chain swaps a new chain in only when
// every effect is ready (core/chain.cpp). $REFRAKT_SYNC_BUILD=1 builds inline.
#include <charconv>
#include "refrakt_fx/fx_effect.h"

#include "refrakt_fx/compiler.h"
#include "vk_bridge.h"
#include <refrakt/resources.h>  // ShaderCache::vkCache (shared on-disk pipeline cache)

#include "effect_module.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cmath>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <tuple>

namespace fs = std::filesystem;
namespace rfx = reshadefx::effect;

namespace refrakt::fx {

std::vector<std::pair<fs::path, bool>> registeredRoots();  // register.cpp

static std::mutex g_defMutex;
static std::map<std::string, std::string> g_defines;
static std::atomic<uint64_t> g_defGeneration{0};

void setGlobalDefines(std::map<std::string, std::string> d) {
  std::lock_guard<std::mutex> l(g_defMutex);
  if (d == g_defines) return;
  g_defines = std::move(d);
  g_defGeneration.fetch_add(1);
}
[[maybe_unused]] static std::map<std::string, std::string> globalDefines() {
  std::lock_guard<std::mutex> l(g_defMutex);
  return g_defines;
}
uint64_t globalDefinesGeneration() { return g_defGeneration.load(); }

static std::map<std::string, std::map<std::string, std::string>> g_fileDefines;  // spec -> defines
static std::vector<SearchPath> g_texturePaths;

static void setFileDefines(std::map<std::string, std::map<std::string, std::string>> d) {
  std::lock_guard<std::mutex> l(g_defMutex);
  if (d == g_fileDefines) return;
  g_fileDefines = std::move(d);
  g_defGeneration.fetch_add(1);
}
// Global defines with the per-file ones (`[fx] defines.<file>`) for relFile on top.
static std::map<std::string, std::string> definesFor(const std::string& relFile) {
  std::lock_guard<std::mutex> l(g_defMutex);
  auto out = g_defines;
  for (const auto& [spec, d] : g_fileDefines)
    if (fileSpecMatches(spec, relFile))
      for (const auto& [k, v] : d) out[k] = v;
  return out;
}
static void setTexturePaths(std::vector<SearchPath> p) {
  std::lock_guard<std::mutex> l(g_defMutex);
  if (p == g_texturePaths) return;
  g_texturePaths = std::move(p);
  g_defGeneration.fetch_add(1);
}
static std::vector<SearchPath> texturePaths() {
  std::lock_guard<std::mutex> l(g_defMutex);
  return g_texturePaths;
}

static std::atomic<uint32_t> g_spirvVersion{0};
static std::atomic<float> g_depthRatio{0.0f};  // [fx] depth_ratio (0 = 1 - inverse depth)

void setSpirvTarget(uint32_t version) {
  if (g_spirvVersion.exchange(version) != version) g_defGeneration.fetch_add(1);
}

// $REFRAKT_FX_SPIRV wins over the [fx] spirv key; both take 1.0..1.3 or auto.
static uint32_t spirvTarget() {
  if (const char* e = std::getenv("REFRAKT_FX_SPIRV"); e && *e) {
    if (auto v = parseSpirvVersion(e)) return *v;
  }
  return g_spirvVersion.load();
}

bool applyFxConfig(const std::map<std::string, std::string>& fxSection) {
  const uint64_t before = globalDefinesGeneration();
  setGlobalDefines(definesFromFxSection(fxSection));
  uint32_t spirv = 0;
  if (auto it = fxSection.find("spirv"); it != fxSection.end()) {
    if (auto v = parseSpirvVersion(it->second)) spirv = *v;
    else logf(LogLevel::Warn, "fx: [fx] spirv = %s: expected 1.0..1.3 or auto", it->second.c_str());
  }
  setSpirvTarget(spirv);
  setFileDefines(fileDefinesFromFxSection(fxSection));
  float ratio = 0.0f;
  if (auto it = fxSection.find("depth_ratio"); it != fxSection.end()) {
    const std::string& s = it->second;
    const char* b = s.c_str();
    while (*b == ' ') ++b;
    if (std::from_chars(b, s.c_str() + s.size(), ratio).ec != std::errc()) {  // locale-independent
      logf(LogLevel::Warn, "fx: [fx] depth_ratio = %s: expected a number", it->second.c_str());
    }
  }
  if (g_depthRatio.exchange(ratio) != ratio) g_defGeneration.fetch_add(1);
  if (auto it = fxSection.find("shader_dir"); it != fxSection.end() && !it->second.empty())
    registerEffects(fs::path(it->second));
  // ReShade.ini-style EffectSearchPaths (`refrakt preset import --reshade-ini`
  // writes them): "dir" = that directory only, "dir/**" = recursive.
  if (auto it = fxSection.find("search_paths"); it != fxSection.end())
    for (const auto& sp : parseSearchPaths(it->second)) registerEffects(sp.dir, sp.recursive);
  std::vector<SearchPath> tex;
  if (auto it = fxSection.find("texture_paths"); it != fxSection.end()) tex = parseSearchPaths(it->second);
  setTexturePaths(std::move(tex));
  return globalDefinesGeneration() != before;
}

namespace {

constexpr VkFormat kWorkFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kDepthFormat = VK_FORMAT_R32_SFLOAT;
constexpr VkFormat kStencilFormat = VK_FORMAT_D32_SFLOAT_S8_UINT;

VkFormat toVkFormat(rfx::texture_format f) {
  using F = rfx::texture_format;
  switch (f) {
    case F::r8: return VK_FORMAT_R8_UNORM;
    case F::r16f: return VK_FORMAT_R16_SFLOAT;
    case F::r16: return VK_FORMAT_R16_UNORM;
    case F::r32f: return VK_FORMAT_R32_SFLOAT;
    case F::r32u: return VK_FORMAT_R32_UINT;
    case F::r32i: return VK_FORMAT_R32_SINT;
    case F::rg8: return VK_FORMAT_R8G8_UNORM;
    case F::rg16f: return VK_FORMAT_R16G16_SFLOAT;
    case F::rg16: return VK_FORMAT_R16G16_UNORM;
    case F::rg32f: return VK_FORMAT_R32G32_SFLOAT;
    case F::rgba8: return VK_FORMAT_R8G8B8A8_UNORM;
    case F::rgba16f: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case F::rgba16: return VK_FORMAT_R16G16B16A16_UNORM;
    case F::rgba32f: return VK_FORMAT_R32G32B32A32_SFLOAT;
    case F::rgba32u: return VK_FORMAT_R32G32B32A32_UINT;
    case F::rgba32i: return VK_FORMAT_R32G32B32A32_SINT;
    case F::rgb10a2: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case F::rg11b10f: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    default: return VK_FORMAT_R8G8B8A8_UNORM;
  }
}
bool isIntFormat(VkFormat f) {
  return f == VK_FORMAT_R32_UINT || f == VK_FORMAT_R32_SINT || f == VK_FORMAT_R32G32B32A32_UINT ||
         f == VK_FORMAT_R32G32B32A32_SINT;
}
VkBlendFactor toVk(rfx::blend_factor f) {
  using B = rfx::blend_factor;
  switch (f) {
    case B::zero: return VK_BLEND_FACTOR_ZERO;
    case B::one: return VK_BLEND_FACTOR_ONE;
    case B::source_color: return VK_BLEND_FACTOR_SRC_COLOR;
    case B::one_minus_source_color: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case B::dest_color: return VK_BLEND_FACTOR_DST_COLOR;
    case B::one_minus_dest_color: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case B::source_alpha: return VK_BLEND_FACTOR_SRC_ALPHA;
    case B::one_minus_source_alpha: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case B::dest_alpha: return VK_BLEND_FACTOR_DST_ALPHA;
    case B::one_minus_dest_alpha: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
  }
  return VK_BLEND_FACTOR_ONE;
}
VkBlendOp toVk(rfx::blend_op o) {
  using O = rfx::blend_op;
  switch (o) {
    case O::add: return VK_BLEND_OP_ADD;
    case O::subtract: return VK_BLEND_OP_SUBTRACT;
    case O::reverse_subtract: return VK_BLEND_OP_REVERSE_SUBTRACT;
    case O::min: return VK_BLEND_OP_MIN;
    case O::max: return VK_BLEND_OP_MAX;
  }
  return VK_BLEND_OP_ADD;
}
VkStencilOp toVk(rfx::stencil_op o) {
  using S = rfx::stencil_op;
  switch (o) {
    case S::zero: return VK_STENCIL_OP_ZERO;
    case S::keep: return VK_STENCIL_OP_KEEP;
    case S::replace: return VK_STENCIL_OP_REPLACE;
    case S::increment_saturate: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    case S::decrement_saturate: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
    case S::invert: return VK_STENCIL_OP_INVERT;
    case S::increment: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
    case S::decrement: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
  }
  return VK_STENCIL_OP_KEEP;
}
VkCompareOp toVk(rfx::stencil_func f) {
  using S = rfx::stencil_func;
  switch (f) {
    case S::never: return VK_COMPARE_OP_NEVER;
    case S::less: return VK_COMPARE_OP_LESS;
    case S::equal: return VK_COMPARE_OP_EQUAL;
    case S::less_equal: return VK_COMPARE_OP_LESS_OR_EQUAL;
    case S::greater: return VK_COMPARE_OP_GREATER;
    case S::not_equal: return VK_COMPARE_OP_NOT_EQUAL;
    case S::greater_equal: return VK_COMPARE_OP_GREATER_OR_EQUAL;
    case S::always: return VK_COMPARE_OP_ALWAYS;
  }
  return VK_COMPARE_OP_ALWAYS;
}
VkPrimitiveTopology toVk(rfx::primitive_topology t) {
  using P = rfx::primitive_topology;
  switch (t) {
    case P::point_list: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case P::line_list: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case P::line_strip: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case P::triangle_list: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    case P::triangle_strip: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
  }
  return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}
VkSamplerAddressMode toVk(rfx::texture_address_mode m) {
  using A = rfx::texture_address_mode;
  switch (m) {
    case A::wrap: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case A::mirror: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case A::clamp: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case A::border: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
  }
  return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
}

struct GpuImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE, viewSrgb = VK_NULL_HANDLE;      // all mips (sampling)
  VkImageView rtView = VK_NULL_HANDLE, rtViewSrgb = VK_NULL_HANDLE;  // mip 0 (attachment)
  std::map<uint32_t, VkImageView> storageViews;                      // per mip level
  VkFormat format = VK_FORMAT_UNDEFINED;
  VkExtent2D extent{};
  uint32_t depth = 1;
  VkImageType type = VK_IMAGE_TYPE_2D;
  uint32_t levels = 1;
  VkImageUsageFlags usage = 0;
  bool stencil = false;
};

struct PendingUpload {
  int tex = -1;
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  uint64_t recordedFrame = 0;
  bool recorded = false;
};

VkImageViewType viewTypeOf(VkImageType t) {
  return t == VK_IMAGE_TYPE_1D ? VK_IMAGE_VIEW_TYPE_1D : t == VK_IMAGE_TYPE_3D ? VK_IMAGE_VIEW_TYPE_3D
                                                                               : VK_IMAGE_VIEW_TYPE_2D;
}

struct PassGpu {
  bool compute = false;
  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkDescriptorSetLayout setLayouts[3]{};
  VkDescriptorSet sets[3]{};
  bool hasSet[3]{};
  // graphics
  VkRenderPass rp = VK_NULL_HANDLE;
  VkFramebuffer fb = VK_NULL_HANDLE;
  VkExtent2D fbExtent{}, viewport{};
  uint32_t numAttachments = 0;
  uint32_t vertexCount = 3;
  bool writesBB = false, copyBefore = false;
  int srcBB = 0, dstBB = 0;
  std::vector<int> mipTargets;  // texture indices to regenerate mips for after the pass
  // compute
  uint32_t gx = 1, gy = 1, gz = 1;
};

// Textures are shared between effects by name, like in ReShade: every effect
// (and every technique of one file) that declares a texture with the same
// unique name and description uses one image. Suites rely on it: a "Kernel" /
// "Launchpad" effect writes normals or motion into a texture that the other
// effects of the suite declare and read. Image-file textures stay private.
// All refrakt images live in VK_IMAGE_LAYOUT_GENERAL, so no layout hand-off.
struct SharedTexture {
  GpuImage img;
  VkFormat fmt = VK_FORMAT_UNDEFINED;
  VkExtent2D ext{};
  uint32_t requestedLevels = 1, depth = 1;
  VkImageType type = VK_IMAGE_TYPE_2D;
  uint32_t refs = 0;
};
static std::mutex g_sharedMtx;
static std::map<std::pair<VkDevice, std::string>, SharedTexture> g_shared;

// Shared motion vectors. Temporal .fx effects read motion from a texture that a
// separate "motion" effect writes; the de-facto names (all RG16F, full
// resolution, delta UV with prev_uv = uv + mv):
//   texMotionVectors            (global; motion-estimation effects, NiceGuy, vort V_MV_MODE=3)
//   Deferred::MotionVectorsTex  (iMMERSE Launchpad's deferred include; vort V_MV_MODE=2)
//   MotVectTexVort              (global; vort V_MV_MODE=1)
// When a technique samples one of them and no live FxEffect writes it, refrakt
// fills it from its own motion provider each frame (Motion helper pass: px ->
// delta UV), so these effects work without a motion-estimation .fx. A writer
// in the chain (e.g. a Launchpad-style effect) always wins: refrakt then leaves
// the texture alone. Only the names / semantics are implemented, no code from
// those projects.
static bool isMotionConvention(const rfx::texture& t) {
  if (t.format != rfx::texture_format::rg16f || t.type != rfx::texture_type::texture_2d || !t.semantic.empty())
    return false;
  // reshadefx unique names: 'V' + scope ("::" -> "__") + name
  return t.unique_name == "V__texMotionVectors" || t.unique_name == "V__MotVectTexVort" ||
         t.unique_name == "V__Deferred__MotionVectorsTex";
}
// Live FxEffect instances whose technique writes a motion texture, per unique name.
static std::map<std::string, int> g_motionWriters;
// (device, unique name) -> 1 + frame index it was last filled, 0 = cleared
// (several readers of one shared texture: one fill per frame).
static std::map<std::pair<VkDevice, std::string>, uint64_t> g_motionFilled;

struct MotionUse {
  std::set<std::string> read, written;  // unique names of convention textures
};
static MotionUse techniqueMotionUse(const rfx::effect_module& m, const std::string& technique) {
  MotionUse u;
  auto conv = [&](const std::string& uniqueName) -> bool {
    for (const auto& t : m.textures)
      if (t.unique_name == uniqueName) return isMotionConvention(t);
    return false;
  };
  for (const auto& tech : m.techniques) {
    if (tech.name != technique) continue;
    for (const auto& p : tech.passes) {
      for (const auto& b : p.texture_bindings)
        if (b.index < m.samplers.size() && conv(m.samplers[b.index].texture_name))
          u.read.insert(m.samplers[b.index].texture_name);
      for (const auto& rt : p.render_target_names)
        if (!rt.empty() && conv(rt)) u.written.insert(rt);
      for (const auto& b : p.storage_bindings)
        if (b.index < m.storages.size() && conv(m.storages[b.index].texture_name))
          u.written.insert(m.storages[b.index].texture_name);
    }
  }
  return u;
}

class FxEffect final : public Effect {
 public:
  FxEffect(TechniqueRef ref, fs::path root) : ref_(std::move(ref)), root_(std::move(root)) {
    info_.name = ref_.effectName();
    info_.stage = Stage::FinalLook;
    CompileOptions o = options({1920, 1080});
    std::string err;
    auto c = compileFile(ref_.file, o, &err);
    if (!c) {
      logf(LogLevel::Warn, "fx: %s failed to compile: %s", info_.name.c_str(), err.c_str());
      return;
    }
    if (!findTechnique(*c->module)) {
      // #if'd out with the default defines (e.g. an HDR-only variant): checked
      // again at build time with the real colour space / [fx] defines; if it is
      // still missing then, the entry passes the frame through unchanged.
      logf(LogLevel::Info, "fx: %s: technique not present with the default defines (conditional)",
           info_.name.c_str());
      reflectOk_ = true;
      return;
    }
    UniformBlock ub;
    ub.build(*c->module, ref_.technique);
    for (const auto& p : ub.params()) {
      ParamDesc d;
      d.name = p.name;
      d.type = p.kind == FxParam::Bool ? ParamDesc::Bool
             : p.kind == FxParam::Int ? ParamDesc::Int
             : p.kind == FxParam::Color ? ParamDesc::Color : ParamDesc::Float;
      d.def = p.def; d.min = p.min; d.max = p.max; d.label = p.label;
      info_.params.push_back(std::move(d));
    }
    if (techniqueUsesDepth(*c->module, ref_.technique)) {
      info_.needs.push_back("depth");
      info_.stage = Stage::Scene;
    }
    const MotionUse mu = techniqueMotionUse(*c->module, ref_.technique);
    if (!mu.written.empty()) {
      std::lock_guard<std::mutex> l(g_sharedMtx);
      for (const auto& n : mu.written) ++g_motionWriters[n];
      motionWrites_.assign(mu.written.begin(), mu.written.end());
    }
    // Optional: the effect still runs (reading zero motion) without the provider.
    for (const auto& n : mu.read)
      if (!mu.written.count(n)) {
        info_.optionalNeeds.emplace_back("motion", "");
        break;
      }
    reflectOk_ = true;
  }

  ~FxEffect() override {
    // A build in flight stops after its current pipeline compile.
    cancel_.store(true);
    if (buildThread_.joinable()) buildThread_.join();
    if (dev_ && vk_.DeviceWaitIdle && built_.width && everRecorded_) vk_.DeviceWaitIdle(dev_);
    destroyAll();
    std::lock_guard<std::mutex> l(g_sharedMtx);
    for (const auto& n : motionWrites_)
      if (auto it = g_motionWriters.find(n); it != g_motionWriters.end() && --it->second <= 0) g_motionWriters.erase(it);
  }

  const EffectInfo& info() const override { return info_; }

  bool init(FrameContext& ctx) override {
    if (!reflectOk_) return false;
    // ReShade passes are render passes + draws (and mipmaps use vkCmdBlitImage):
    // graphics queues only. On gamescope's compute-only composite queue they
    // raise Xid 13 (class/subchannel mismatch) and fault the GPU channel.
    if (!ctx.graphicsQueue) {
      logf(LogLevel::Warn, "fx: %s: ReShade effects need a graphics queue; this host records on a compute-only "
           "queue (post mode / gamescope hook), effect skipped", info_.name.c_str());
      return false;
    }
    dev_ = ctx.device;
    shaderCache_ = ctx.shaders;
    pcache_ = ctx.shaders ? ctx.shaders->vkCache() : VK_NULL_HANDLE;
    if (!loadVk(ctx, vk_)) {
      logf(LogLevel::Error, "fx: %s: cannot load Vulkan functions", info_.name.c_str());
      return false;
    }
    vk_.GetPhysicalDeviceMemoryProperties(ctx.phys, &memProps_);
    vkReady_ = true;
    colorSpace_ = ctx.workingSpace == WorkingSpace::LinearScRGB ? 2u : 1u;
    if (ctx.color.extent.width && ctx.color.extent.height) {
      if (syncBuildRequested()) {
        if (!build(ctx.color.extent)) { failedExtent_ = ctx.color.extent; return false; }
      } else {
        startBuild(ctx.color.extent);
      }
    }
    return true;
  }

  bool ready() override { return !building_ || finishBuild(); }

  void setParam(std::string_view name, float v) override {
    std::lock_guard<std::mutex> l(paramMtx_);
    paramValues_[std::string(name)] = v;
    if (!building_) ub_.setParam(name, v);  // else applied when the build finishes
  }

  void resize(VkExtent2D) override { dropDynamic_ = true; }

  void record(FrameContext& ctx) override {
    if (!vkReady_ || !ctx.cmd) return;
    // Building on the worker: pass the frame through (never wait here).
    if (building_ && !finishBuild()) return;
    const VkExtent2D ext = ctx.color.extent;
    if (!ext.width || !ext.height) return;
    const uint32_t space = ctx.workingSpace == WorkingSpace::LinearScRGB ? 2u : 1u;
    if (space != colorSpace_) {  // BUFFER_COLOR_SPACE changes: recompile
      colorSpace_ = space;
      if (built_.width) {
        vk_.DeviceWaitIdle(dev_);
        destroyAll();
      }
      failedExtent_ = {0, 0};
    }
    if (built_.width && builtGeneration_ != globalDefinesGeneration()) {  // [fx] defines changed
      vk_.DeviceWaitIdle(dev_);
      destroyAll();
      failedExtent_ = {0, 0};
    }
    if (ext.width != built_.width || ext.height != built_.height) {
      if (ext.width == failedExtent_.width && ext.height == failedExtent_.height) return;
      if (built_.width) vk_.DeviceWaitIdle(dev_);
      destroyAll();
      if (syncBuildRequested()) {
        if (!build(ext)) { failedExtent_ = ext; return; }
      } else {
        startBuild(ext);  // pass-through until it is done
        return;
      }
    }
    if (dropDynamic_) { retireDynamic(); dropDynamic_ = false; }
    if (passthrough_) return;
    everRecorded_ = true;

    VkCommandBuffer cmd = ctx.cmd;
    if (needClear_) { clearAll(cmd); needClear_ = false; }
    uploadTextures(cmd, ctx.frameIndex);

    // Uniforms.
    const InputState input = inputState(ctx.frameIndex);
    FrameInputs in;
    in.timeSeconds = ctx.timeSeconds;
    in.deltaSeconds = ctx.deltaSeconds;
    in.frameIndex = ctx.frameIndex;
    in.input = &input;
    const ImageRef* depth = usesDepth_ ? findDepth(ctx) : nullptr;
    in.depthAvailable = depth != nullptr;
    ub_.update(in);
    barrier(cmd);
    for (size_t off = 0; off < ub_.size(); off += 65536) {
      const size_t n = std::min<size_t>(65536, ub_.size() - off);
      vk_.CmdUpdateBuffer(cmd, ubo_, off, n, ub_.data().data() + off);
    }

    // Copy in + depth.
    const uint32_t gx = (ext.width + 7) / 8, gy = (ext.height + 7) / 8;
    barrier(cmd);
    if (!runHelper(cmd, kCopyIn, ctx.color.view, bb_[0].storageViews[0], VK_IMAGE_LAYOUT_GENERAL, gx, gy)) return;
    if (usesDepth_) {
      if (depth) {
        runHelper(cmd, kDepth, depth->view, depth_.storageViews[0], depth->layout, gx, gy);
        depthCleared_ = false;
      } else if (!depthCleared_) {
        clearColor(cmd, depth_);
        depthCleared_ = true;
      }
    }
    if (!motionTex_.empty()) fillMotion(ctx, cmd);
    if (stencil_.image) {
      barrier(cmd);
      VkClearDepthStencilValue z{0.0f, 0};
      VkImageSubresourceRange r{VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
      vk_.CmdClearDepthStencilImage(cmd, stencil_.image, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &r);
    }

    for (const auto& p : passes_) {
      barrier(cmd);
      if (p.copyBefore) {
        VkImageCopy c{};
        c.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.dstSubresource = c.srcSubresource;
        c.extent = {ext.width, ext.height, 1};
        vk_.CmdCopyImage(cmd, bb_[p.srcBB].image, VK_IMAGE_LAYOUT_GENERAL, bb_[p.dstBB].image,
                         VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        barrier(cmd);
      }
      const VkPipelineBindPoint bp = p.compute ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS;
      vk_.CmdBindPipeline(cmd, bp, p.pipeline);
      for (uint32_t s = 0; s < 3; ++s)
        if (p.hasSet[s]) vk_.CmdBindDescriptorSets(cmd, bp, p.layout, s, 1, &p.sets[s], 0, nullptr);
      if (p.compute) {
        vk_.CmdDispatch(cmd, p.gx, p.gy, p.gz);
      } else {
        std::vector<VkClearValue> clears(p.numAttachments);
        for (auto& c : clears) c = VkClearValue{};
        VkRenderPassBeginInfo rb{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rb.renderPass = p.rp;
        rb.framebuffer = p.fb;
        rb.renderArea = {{0, 0}, p.fbExtent};
        rb.clearValueCount = p.numAttachments;
        rb.pClearValues = clears.data();
        vk_.CmdBeginRenderPass(cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
        VkViewport vp{0, 0, float(p.viewport.width), float(p.viewport.height), 0, 1};
        VkRect2D sc{{0, 0}, p.viewport};
        vk_.CmdSetViewport(cmd, 0, 1, &vp);
        vk_.CmdSetScissor(cmd, 0, 1, &sc);
        vk_.CmdDraw(cmd, p.vertexCount, 1, 0, 0);
        vk_.CmdEndRenderPass(cmd);
      }
      for (int t : p.mipTargets) genMips(cmd, textures_[size_t(t)]);
    }

    barrier(cmd);
    runHelper(cmd, kCopyOut, ctx.color.view, bb_[finalBB_].storageViews[0], VK_IMAGE_LAYOUT_GENERAL, gx, gy);
    barrier(cmd);
  }

 private:
  enum { kCopyIn = 0, kCopyOut = 1, kDepth = 2, kMotion = 3, kHelperCount = 4 };

  // Shared motion textures this technique reads and nobody writes: fill them
  // from the motion provider (once per frame per texture), or clear once to
  // zero motion while the provider is not live.
  void fillMotion(FrameContext& ctx, VkCommandBuffer cmd) {
    const ImageRef* mv = findMotion(ctx);
    bool any = false;
    for (int ti : motionTex_) {
      const std::string& name = fx_->module->textures[size_t(ti)].unique_name;
      const GpuImage& img = textures_[size_t(ti)];
      if (img.storageViews.empty()) continue;
      {
        std::lock_guard<std::mutex> l(g_sharedMtx);
        if (g_motionWriters.count(name)) continue;  // an effect in the chain writes it
        auto key = std::make_pair(dev_, name);
        auto it = g_motionFilled.find(key);
        if (it != g_motionFilled.end() && it->second == ctx.frameIndex + 1) continue;
        if (!mv && it != g_motionFilled.end() && it->second == 0) continue;  // already cleared
        g_motionFilled[key] = mv ? ctx.frameIndex + 1 : 0;
      }
      if (!any) barrier(cmd);
      any = true;
      if (mv) {
        runHelper(cmd, kMotion, mv->view, img.storageViews.at(0), mv->layout, (img.extent.width + 7) / 8,
                  (img.extent.height + 7) / 8);
      } else {
        clearColor(cmd, img);
      }
    }
    if (any && !motionLogged_) {
      motionLogged_ = true;
      logf(LogLevel::Info, "fx: %s: shared motion vectors %s", info_.name.c_str(),
           mv ? "filled from refrakt's motion provider" : "zero (motion provider not running)");
    }
  }

  // ---- async build -------------------------------------------------------
  // The worker owns every build-time member (fx_, ub_, images, passes, ...)
  // until finishBuild() joins it; record() and destroyAll() do not touch them
  // meanwhile (building_), setParam() only stores values (paramMtx_).
  void startBuild(VkExtent2D ext) {
    buildExt_ = ext;
    buildDone_.store(false);
    building_ = true;
    try {
      buildThread_ = std::thread([this, ext] {
        buildOk_ = build(ext);
        buildDone_.store(true, std::memory_order_release);
      });
    } catch (...) {  // no threads: build inline
      buildOk_ = build(ext);
      buildDone_.store(true);
    }
  }

  // True once no build is in flight (joins a finished one).
  bool finishBuild() {
    if (!building_) return true;
    if (!buildDone_.load(std::memory_order_acquire)) return false;
    if (buildThread_.joinable()) buildThread_.join();
    std::lock_guard<std::mutex> l(paramMtx_);
    building_ = false;
    if (!buildOk_) {
      failedExtent_ = buildExt_;
    } else {
      for (const auto& [k, v] : paramValues_) ub_.setParam(k, v);
    }
    return true;
  }

  CompileOptions options(VkExtent2D e) const {
    CompileOptions o;
    o.width = e.width;
    o.height = e.height;
    o.colorSpace = colorSpace_;
    o.colorBitDepth = colorSpace_ == 2 ? 16 : 8;
    // Own root first, then every other registered root (a BYO folder without
    // ReShade.fxh finds the bundled one).
    o.includePaths = includePathsFor(root_);
    for (const auto& [r, rec] : registeredRoots())
      if (r != root_)
        for (auto& pth : includePathsFor(r, rec)) o.includePaths.push_back(std::move(pth));
    o.defines = definesFor(ref_.relFile);
    o.spirvVersion = spirvTarget();
    return o;
  }

  const rfx::technique* findTechnique(const rfx::effect_module& m) const {
    for (const auto& t : m.techniques)
      if (t.name == ref_.technique) return &t;
    return nullptr;
  }

  // ---- Vulkan helpers ----------------------------------------------------

  void barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &b, 0,
                           nullptr, 0, nullptr);
  }

  uint32_t memType(uint32_t bits, VkMemoryPropertyFlags want) const {
    for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i)
      if ((bits & (1u << i)) && (memProps_.memoryTypes[i].propertyFlags & want) == want) return i;
    for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i)
      if (bits & (1u << i)) return i;
    return 0;
  }

  VkImageView makeView(VkImage img, VkFormat fmt, uint32_t base, uint32_t count, VkImageAspectFlags aspect,
                       VkImageUsageFlags restrictUsage = 0, VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_2D) {
    VkImageViewUsageCreateInfo uci{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    uci.usage = restrictUsage;
    VkImageViewCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ci.pNext = restrictUsage ? &uci : nullptr;
    ci.image = img;
    ci.viewType = viewType;
    ci.format = fmt;
    ci.subresourceRange = {aspect, base, count, 0, 1};
    VkImageView v = VK_NULL_HANDLE;
    if (vk_.CreateImageView(dev_, &ci, nullptr, &v) != VK_SUCCESS) return VK_NULL_HANDLE;
    return v;
  }

  bool createImage(GpuImage& g, VkFormat fmt, VkExtent2D ext, uint32_t levels, VkImageUsageFlags usage,
                   bool srgbVariant, bool stencil = false, VkImageType type = VK_IMAGE_TYPE_2D,
                   uint32_t depth = 1) {
    if (type != VK_IMAGE_TYPE_3D) depth = 1;
    if (type == VK_IMAGE_TYPE_1D) ext.height = 1;
    const uint32_t maxLevels =
        1u + uint32_t(std::floor(std::log2(double(std::max({ext.width, ext.height, depth})))));
    levels = std::clamp(levels, 1u, maxLevels);
    const VkImageViewType vt = viewTypeOf(type);
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = srgbVariant ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
    ci.imageType = type;
    ci.format = fmt;
    ci.extent = {ext.width, ext.height, depth};
    ci.mipLevels = levels;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vk_.CreateImage(dev_, &ci, nullptr, &g.image) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vk_.GetImageMemoryRequirements(dev_, g.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (vk_.AllocateMemory(dev_, &ai, nullptr, &g.mem) != VK_SUCCESS) return false;
    if (vk_.BindImageMemory(dev_, g.image, g.mem, 0) != VK_SUCCESS) return false;
    g.format = fmt;
    g.extent = ext;
    g.depth = depth;
    g.type = type;
    g.levels = levels;
    g.usage = usage;
    g.stencil = stencil;
    if (stencil) {
      g.rtView = makeView(g.image, fmt, 0, 1, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
      return g.rtView != VK_NULL_HANDLE;
    }
    // The UNORM views support every usage of the image; only the sRGB views of
    // a storage image need VkImageViewUsageCreateInfo (Vulkan 1.1 /
    // VK_KHR_maintenance2), so Vulkan 1.0 apps without storage textures stay valid.
    g.view = makeView(g.image, fmt, 0, levels, VK_IMAGE_ASPECT_COLOR_BIT, 0, vt);
    if ((usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) && type == VK_IMAGE_TYPE_2D)
      g.rtView = makeView(g.image, fmt, 0, 1, VK_IMAGE_ASPECT_COLOR_BIT);
    if (srgbVariant) {
      const VkImageUsageFlags su = (usage & VK_IMAGE_USAGE_STORAGE_BIT)
                                       ? usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
                                       : 0;
      g.viewSrgb = makeView(g.image, VK_FORMAT_R8G8B8A8_SRGB, 0, levels, VK_IMAGE_ASPECT_COLOR_BIT, su, vt);
      if ((usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) && type == VK_IMAGE_TYPE_2D)
        g.rtViewSrgb = makeView(g.image, VK_FORMAT_R8G8B8A8_SRGB, 0, 1, VK_IMAGE_ASPECT_COLOR_BIT, su);
    }
    if (usage & VK_IMAGE_USAGE_STORAGE_BIT)
      for (uint32_t l = 0; l < levels; ++l)
        g.storageViews[l] = makeView(g.image, fmt, l, 1, VK_IMAGE_ASPECT_COLOR_BIT, 0, vt);
    return g.view != VK_NULL_HANDLE;
  }

  void destroyImage(GpuImage& g) {
    for (VkImageView v : {g.view, g.viewSrgb, g.rtView, g.rtViewSrgb})
      if (v) vk_.DestroyImageView(dev_, v, nullptr);
    for (auto& [l, v] : g.storageViews)
      if (v) vk_.DestroyImageView(dev_, v, nullptr);
    if (g.image) vk_.DestroyImage(dev_, g.image, nullptr);
    if (g.mem) vk_.FreeMemory(dev_, g.mem, nullptr);
    g = GpuImage{};
  }

  void clearColor(VkCommandBuffer cmd, const GpuImage& g) {
    if (!g.image || g.stencil) return;
    VkClearColorValue z{};
    VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, g.levels, 0, 1};
    vk_.CmdClearColorImage(cmd, g.image, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &r);
  }

  void clearAll(VkCommandBuffer cmd) {
    std::vector<VkImageMemoryBarrier> bs;
    auto add = [&](const GpuImage& g) {
      if (!g.image) return;
      VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      b.srcAccessMask = 0;
      b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
      b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.image = g.image;
      b.subresourceRange = {g.stencil ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
                                      : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT),
                            0, g.levels, 0, 1};
      bs.push_back(b);
    };
    for (auto& t : textures_) add(t);
    add(bb_[0]); add(bb_[1]); add(depth_); add(stencil_);
    if (bs.empty()) return;
    vk_.CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                           nullptr, uint32_t(bs.size()), bs.data());
    for (auto& t : textures_) clearColor(cmd, t);
    clearColor(cmd, bb_[0]); clearColor(cmd, bb_[1]); clearColor(cmd, depth_);
    depthCleared_ = true;
  }

  void genMips(VkCommandBuffer cmd, const GpuImage& g) {
    if (g.levels <= 1) return;
    const VkFilter filter = isIntFormat(g.format) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    for (uint32_t l = 1; l < g.levels; ++l) {
      barrier(cmd);
      VkImageBlit b{};
      b.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l - 1, 0, 1};
      b.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1};
      b.srcOffsets[1] = {int32_t(std::max(1u, g.extent.width >> (l - 1))), int32_t(std::max(1u, g.extent.height >> (l - 1))),
                         int32_t(std::max(1u, g.depth >> (l - 1)))};
      b.dstOffsets[1] = {int32_t(std::max(1u, g.extent.width >> l)), int32_t(std::max(1u, g.extent.height >> l)),
                         int32_t(std::max(1u, g.depth >> l))};
      vk_.CmdBlitImage(cmd, g.image, VK_IMAGE_LAYOUT_GENERAL, g.image, VK_IMAGE_LAYOUT_GENERAL, 1, &b, filter);
    }
  }

  // ---- image-file textures ------------------------------------------------

  void queueImageFile(int texIdx, const rfx::texture& t, const std::string& source) {
    auto file = findTextureFile(root_, ref_.file, source, texturePaths());
    TextureData data;
    std::string err;
    if (!file || !loadTextureFile(*file, t, data, &err)) {
      // Missing / unreadable image: neutral stand-in (identity LUT, white mask,
      // else black) so the effect still runs. Warned once per effect + texture.
      static std::mutex warnMtx;
      static std::set<std::string> warned;
      bool first;
      {
        std::lock_guard<std::mutex> l(warnMtx);
        first = warned.insert(info_.name + "|" + t.name).second;
      }
      if (first) {
        if (!file)
          logf(LogLevel::Warn, "fx: %s: texture %s: image '%s' not found (neutral stand-in; add its folder to [fx] texture_paths)",
               info_.name.c_str(), t.name.c_str(), source.c_str());
        else
          logf(LogLevel::Warn, "fx: %s: texture %s: cannot load %s: %s (neutral stand-in)", info_.name.c_str(),
               t.name.c_str(), file->c_str(), err.c_str());
      }
      data = TextureData{};
      neutralTexture(t, t.name, source, data);
    }
    PendingUpload u;
    u.tex = texIdx;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = std::max<size_t>(4, data.bytes.size());
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (vk_.CreateBuffer(dev_, &bi, nullptr, &u.buf) != VK_SUCCESS) return;
    VkMemoryRequirements req;
    vk_.GetBufferMemoryRequirements(dev_, u.buf, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex =
        memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* ptr = nullptr;
    if (vk_.AllocateMemory(dev_, &ai, nullptr, &u.mem) != VK_SUCCESS ||
        vk_.BindBufferMemory(dev_, u.buf, u.mem, 0) != VK_SUCCESS ||
        vk_.MapMemory(dev_, u.mem, 0, VK_WHOLE_SIZE, 0, &ptr) != VK_SUCCESS || !ptr) {
      destroyUpload(u);
      return;
    }
    std::memcpy(ptr, data.bytes.data(), data.bytes.size());
    vk_.UnmapMemory(dev_, u.mem);
    uploads_.push_back(u);
    logf(LogLevel::Debug, "fx: %s: texture %s <- %s", info_.name.c_str(), t.name.c_str(), file ? file->c_str() : "(neutral stand-in)");
  }

  void destroyUpload(PendingUpload& u) {
    if (u.buf) vk_.DestroyBuffer(dev_, u.buf, nullptr);
    if (u.mem) vk_.FreeMemory(dev_, u.mem, nullptr);
    u = PendingUpload{};
  }

  // Record pending copies once; free staging buffers when they can no longer be
  // in flight (frames-in-flight is assumed <= 8, like the other runners).
  void uploadTextures(VkCommandBuffer cmd, uint64_t frame) {
    if (uploads_.empty()) return;
    bool any = false;
    for (auto& u : uploads_) {
      if (u.recorded) continue;
      if (!any) { barrier(cmd); any = true; }
      const GpuImage& g = textures_[size_t(u.tex)];
      VkBufferImageCopy c{};
      c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      c.imageExtent = {g.extent.width, g.extent.height, g.depth};
      vk_.CmdCopyBufferToImage(cmd, u.buf, g.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
      genMips(cmd, g);
      u.recorded = true;
      u.recordedFrame = frame;
    }
    if (any) barrier(cmd);
    for (auto it = uploads_.begin(); it != uploads_.end();) {
      if (it->recorded && frame >= it->recordedFrame + 8) {
        destroyUpload(*it);
        it = uploads_.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Set layouts + pipeline layout from a pass's reflected bindings.
  bool makeLayouts(const rfx::pass& p, PassGpu& g) {
    std::vector<VkDescriptorSetLayoutBinding> b[3];
    b[0].push_back({0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr});
    for (const auto& t : p.texture_bindings)
      b[1].push_back({t.entry_point_binding, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_ALL, nullptr});
    for (const auto& s : p.storage_bindings)
      b[2].push_back({s.entry_point_binding, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_ALL, nullptr});
    for (int s = 0; s < 3; ++s) {
      VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
      ci.bindingCount = uint32_t(b[s].size());
      ci.pBindings = b[s].data();
      if (vk_.CreateDescriptorSetLayout(dev_, &ci, nullptr, &g.setLayouts[s]) != VK_SUCCESS) return false;
      g.hasSet[s] = !b[s].empty();
    }
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 3;
    pl.pSetLayouts = g.setLayouts;
    return vk_.CreatePipelineLayout(dev_, &pl, nullptr, &g.layout) == VK_SUCCESS;
  }

  VkShaderModule moduleFor(const std::map<std::string, std::vector<uint32_t>>& spirv, const std::string& entry) {
    auto it = shaderModules_.find(entry);
    if (it != shaderModules_.end()) return it->second;
    auto s = spirv.find(entry);
    if (s == spirv.end()) return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = s->second.size() * 4;
    ci.pCode = s->second.data();
    VkShaderModule m = VK_NULL_HANDLE;
    if (vk_.CreateShaderModule(dev_, &ci, nullptr, &m) != VK_SUCCESS) return VK_NULL_HANDLE;
    shaderModules_[entry] = m;
    return m;
  }

  bool makeComputePipeline(const std::map<std::string, std::vector<uint32_t>>& spirv, const std::string& entry,
                           PassGpu& g) {
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = moduleFor(spirv, entry);
    ci.stage.pName = entry.c_str();
    ci.layout = g.layout;
    if (!ci.stage.module) return false;
    return vk_.CreateComputePipelines(dev_, pcache_, 1, &ci, nullptr, &g.pipeline) == VK_SUCCESS;
  }

  int textureIndex(const std::string& uniqueName) const {
    const auto& tx = fx_->module->textures;
    for (size_t i = 0; i < tx.size(); ++i)
      if (tx[i].unique_name == uniqueName) return int(i);
    return -1;
  }

  // Resolve a texture for sampling given the current back buffer parity.
  VkImageView sampleView(int texIdx, bool srgb, int curBB) const {
    if (texIdx < 0) return bb_[curBB].view;
    const auto& t = fx_->module->textures[size_t(texIdx)];
    if (t.semantic == "COLOR") return bb_[curBB].view;
    if (t.semantic == "DEPTH") return depth_.view;
    const GpuImage& g = textures_[size_t(texIdx)];
    return srgb && g.viewSrgb ? g.viewSrgb : g.view;
  }

  bool build(VkExtent2D ext) {
    const auto t0 = std::chrono::steady_clock::now();
    builtGeneration_ = globalDefinesGeneration();
    std::string err;
    auto c = compileFile(ref_.file, options(ext), &err);
    if (!c) {
      logf(LogLevel::Error, "fx: %s: compile failed: %s", info_.name.c_str(), err.c_str());
      return false;
    }
    fx_ = std::move(c);
    const rfx::effect_module& m = *fx_->module;
    const rfx::technique* tech = findTechnique(m);
    passthrough_ = !tech;
    if (!tech) {
      if (!passthroughLogged_)
        logf(LogLevel::Warn, "fx: %s: technique is #if'd out with the current defines/colour space; passing through",
             info_.name.c_str());
      passthroughLogged_ = true;
      built_ = ext;
      return true;
    }
    built_ = ext;
    needClear_ = true;
    usesDepth_ = techniqueUsesDepth(m, ref_.technique);

    {
      std::lock_guard<std::mutex> l(paramMtx_);
      ub_.build(m, ref_.technique);
      for (const auto& [k, v] : paramValues_) ub_.setParam(k, v);
    }

    // Work images, depth, stencil.
    const VkImageUsageFlags bbUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!createImage(bb_[0], kWorkFormat, ext, 1, bbUsage, false) ||
        !createImage(bb_[1], kWorkFormat, ext, 1, bbUsage, false))
      return fail("work images");
    if (!createImage(depth_, kDepthFormat, ext, 1,
                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, false))
      return fail("depth image");
    bool anyStencil = false;
    for (const auto& p : tech->passes) anyStencil |= p.cs_entry_point.empty() && p.stencil_enable;
    if (anyStencil &&
        !createImage(stencil_, kStencilFormat, ext, 1,
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, false, true))
      return fail("stencil image");

    // Effect textures.
    textures_.assign(m.textures.size(), GpuImage{});
    sharedKeys_.assign(m.textures.size(), std::string{});
    for (size_t i = 0; i < m.textures.size(); ++i) {
      const auto& t = m.textures[i];
      if (t.semantic == "COLOR" || t.semantic == "DEPTH") continue;
      const VkImageType type = t.type == rfx::texture_type::texture_1d   ? VK_IMAGE_TYPE_1D
                               : t.type == rfx::texture_type::texture_3d ? VK_IMAGE_TYPE_3D
                                                                         : VK_IMAGE_TYPE_2D;
      const VkFormat fmt = toVkFormat(t.format);
      VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      const std::string* source = nullptr;
      for (const auto& a : t.annotations)
        if (a.name == "source" && a.type.is_string()) source = &a.value.string_data;
      // Shared textures are render-target capable whichever effect creates
      // them first, so a reader built before the writer still shares.
      if ((t.render_target || !source) && type == VK_IMAGE_TYPE_2D) usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
      if (t.storage_access || isMotionConvention(t)) usage |= VK_IMAGE_USAGE_STORAGE_BIT;
      const VkExtent2D ext{std::max(1u, t.width), std::max(1u, t.height)};
      const uint32_t depth = std::max<uint32_t>(1u, t.depth);
      if (!source && !t.unique_name.empty()) {
        std::lock_guard<std::mutex> l(g_sharedMtx);
        auto key = std::make_pair(dev_, t.unique_name);
        auto it = g_shared.find(key);
        if (it == g_shared.end()) {
          SharedTexture st;
          if (!createImage(st.img, fmt, ext, t.levels, usage, fmt == VK_FORMAT_R8G8B8A8_UNORM, false, type, depth)) {
            destroyImage(st.img);
            return fail("texture " + t.name);
          }
          st.fmt = fmt; st.ext = ext; st.requestedLevels = t.levels; st.depth = depth; st.type = type; st.refs = 1;
          textures_[i] = st.img;
          g_shared.emplace(key, std::move(st));
          sharedKeys_[i] = t.unique_name;
          continue;
        }
        SharedTexture& st = it->second;
        if (st.fmt == fmt && st.ext.width == ext.width && st.ext.height == ext.height &&
            st.requestedLevels == t.levels && st.depth == depth && st.type == type && (st.img.usage & usage) == usage) {
          ++st.refs;
          textures_[i] = st.img;
          sharedKeys_[i] = t.unique_name;
          continue;
        }
        logf(LogLevel::Info, "fx: %s: texture %s differs from another effect's texture of that name; not shared",
             info_.name.c_str(), t.name.c_str());
      }
      if (!createImage(textures_[i], fmt, ext, t.levels, usage, fmt == VK_FORMAT_R8G8B8A8_UNORM, false, type, depth))
        return fail("texture " + t.name);
      if (source) queueImageFile(int(i), t, *source);
    }

    // Shared motion textures to fill (read here, written by no pass of this technique).
    motionTex_.clear();
    {
      const MotionUse mu = techniqueMotionUse(m, ref_.technique);
      for (const auto& n : mu.read) {
        if (mu.written.count(n)) continue;
        const int ti = textureIndex(n);
        if (ti >= 0 && textures_[size_t(ti)].image && !textures_[size_t(ti)].storageViews.empty())
          motionTex_.push_back(ti);
      }
    }

    // Uniform buffer.
    {
      VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
      bi.size = std::max<size_t>(16, ub_.size());
      bi.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      if (vk_.CreateBuffer(dev_, &bi, nullptr, &ubo_) != VK_SUCCESS) return fail("uniform buffer");
      VkMemoryRequirements req;
      vk_.GetBufferMemoryRequirements(dev_, ubo_, &req);
      VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
      ai.allocationSize = req.size;
      ai.memoryTypeIndex = memType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      if (vk_.AllocateMemory(dev_, &ai, nullptr, &uboMem_) != VK_SUCCESS ||
          vk_.BindBufferMemory(dev_, ubo_, uboMem_, 0) != VK_SUCCESS)
        return fail("uniform memory");
    }

    // Samplers.
    for (const auto& s : m.samplers) {
      VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
      const unsigned f = unsigned(s.filter);
      ci.minFilter = (f & 0x10) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
      ci.magFilter = (f & 0x04) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
      ci.mipmapMode = (f & 0x01) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
      ci.addressModeU = toVk(s.address_u);
      ci.addressModeV = toVk(s.address_v);
      ci.addressModeW = toVk(s.address_w);
      ci.mipLodBias = std::clamp(s.lod_bias, -15.0f, 15.0f);
      ci.minLod = std::max(0.0f, s.min_lod);
      ci.maxLod = s.max_lod >= 1000.0f ? VK_LOD_CLAMP_NONE : std::max(ci.minLod, s.max_lod);
      ci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
      VkSampler smp = VK_NULL_HANDLE;
      if (vk_.CreateSampler(dev_, &ci, nullptr, &smp) != VK_SUCCESS) return fail("sampler");
      samplers_.push_back(smp);
    }

    // Static descriptor pool for technique passes.
    {
      uint32_t nUbo = 0, nTex = 0, nSto = 0;
      for (const auto& p : tech->passes) {
        ++nUbo;
        nTex += uint32_t(p.texture_bindings.size());
        nSto += uint32_t(p.storage_bindings.size());
      }
      VkDescriptorPoolSize sizes[3] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, std::max(1u, nUbo)},
                                       {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, std::max(1u, nTex)},
                                       {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, std::max(1u, nSto)}};
      VkDescriptorPoolCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
      ci.maxSets = uint32_t(tech->passes.size()) * 3 + 1;
      ci.poolSizeCount = 3;
      ci.pPoolSizes = sizes;
      if (vk_.CreateDescriptorPool(dev_, &ci, nullptr, &pool_) != VK_SUCCESS) return fail("descriptor pool");
    }

    // Passes.
    int cur = 0;
    for (const auto& p : tech->passes) {
      if (cancel_.load()) return fail("pipelines (build cancelled)");
      PassGpu g;
      if (!makeLayouts(p, g)) return fail("layouts for pass " + p.name);
      int samplingBB = cur;
      if (!p.cs_entry_point.empty()) {
        g.compute = true;
        g.gx = std::max(1u, p.viewport_width);
        g.gy = std::max(1u, p.viewport_height);
        g.gz = std::max(1u, p.viewport_dispatch_z);
        if (!makeComputePipeline(fx_->spirv, p.cs_entry_point, g)) return fail("compute pipeline " + p.name);
        for (const auto& sb : p.storage_bindings) {
          const int ti = textureIndex(m.storages[sb.index].texture_name);
          if (ti >= 0 && p.generate_mipmaps && textures_[size_t(ti)].levels > 1) g.mipTargets.push_back(ti);
        }
      } else {
        if (!buildGraphicsPass(p, g, cur)) return fail("graphics pass " + p.name);
        samplingBB = g.writesBB ? g.srcBB : cur;
        if (g.writesBB) cur = g.dstBB;
      }
      if (!writeStaticSets(p, g, samplingBB)) return fail("descriptor sets for pass " + p.name);
      passes_.push_back(std::move(g));
    }
    finalBB_ = cur;

    // Helper effect (copy in/out, depth). The depth pass encodes for the
    // RESHADE_DEPTH_* macros this effect was compiled with.
    const CompileOptions eo = options(ext);
    auto eff = standardDefines(eo);
    for (const auto& [k, v] : eo.defines) eff[k] = v;
    CompileOptions ho;
    ho.spirvVersion = spirvTarget();
    DepthEncoding denc = depthEncodingFromDefines(eff);
    denc.viewRatio = g_depthRatio.load();
    auto h = compileSource(helperEffectSource(denc), "refrakt_helpers.fx", ho, &err);
    if (!h) return fail("helper effect: " + err);
    helper_ = std::move(h);
    const auto& hp = helper_->module->techniques[0].passes;
    for (int i = 0; i < kHelperCount; ++i) {
      if (!makeLayouts(hp[size_t(i)], helpers_[i])) return fail("helper layouts");
      if (!makeComputePipeline(helper_->spirv, hp[size_t(i)].cs_entry_point, helpers_[i])) return fail("helper pipeline");
    }
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = VK_LOD_CLAMP_NONE;
    if (vk_.CreateSampler(dev_, &sci, nullptr, &linearSampler_) != VK_SUCCESS) return fail("helper sampler");

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    logf(LogLevel::Info, "fx: %s built for %ux%u (%zu passes, %.1f s)", info_.name.c_str(), ext.width, ext.height,
         passes_.size(), secs);
    // Big effects (CRCGI: ~80 s of driver pipeline compiles on first use) are
    // only slow once: write the shared pipeline cache now rather than at exit
    // (games are often killed, and the cache would be lost).
    if (shaderCache_) {
      shaderCache_->markDirty();
      if (secs > 2.0) shaderCache_->save();
    }
    return true;
  }

  // Only called from build(): nothing it created has been submitted yet
  // (record() waited for the device before destroying the previous build), so
  // no device wait (which would also be illegal on the build thread).
  bool fail(const std::string& what) {
    if (cancel_.load())
      logf(LogLevel::Info, "fx: %s: build cancelled", info_.name.c_str());
    else
      logf(LogLevel::Error, "fx: %s: failed to create %s", info_.name.c_str(), what.c_str());
    destroyAll();
    return false;
  }

  bool buildGraphicsPass(const rfx::pass& p, PassGpu& g, int cur) {
    const rfx::effect_module& m = *fx_->module;
    struct Att { VkImageView view; VkFormat format; VkExtent2D ext; int tex; };
    std::vector<Att> atts;
    for (int k = 0; k < 8; ++k) {
      const std::string& rt = p.render_target_names[k];
      if (rt.empty()) {
        if (k == 0) {
          g.writesBB = true;
          g.srcBB = cur;
          g.dstBB = 1 - cur;
          g.copyBefore = !p.clear_render_targets;
          atts.push_back({bb_[g.dstBB].view, kWorkFormat, built_, -1});
        }
        break;
      }
      const int ti = textureIndex(rt);
      if (ti < 0) return false;
      const auto& t = m.textures[size_t(ti)];
      if (t.semantic == "COLOR") {
        if (k != 0) return false;
        g.writesBB = true;
        g.srcBB = cur;
        g.dstBB = 1 - cur;
        g.copyBefore = !p.clear_render_targets;
        atts.push_back({bb_[g.dstBB].view, kWorkFormat, built_, -1});
        continue;
      }
      const GpuImage& img = textures_[size_t(ti)];
      const bool srgb = p.srgb_write_enable && img.rtViewSrgb;
      atts.push_back({srgb ? img.rtViewSrgb : img.rtView, srgb ? VK_FORMAT_R8G8B8A8_SRGB : img.format, img.extent, ti});
      if (p.generate_mipmaps && img.levels > 1) g.mipTargets.push_back(ti);
    }
    if (atts.empty() || !atts[0].view) return false;
    for (const auto& a : atts)
      if (a.ext.width != atts[0].ext.width || a.ext.height != atts[0].ext.height || !a.view) return false;

    const bool useStencil = p.stencil_enable && stencil_.image && atts[0].ext.width == built_.width &&
                            atts[0].ext.height == built_.height;
    if (p.stencil_enable && !useStencil)
      logf(LogLevel::Warn, "fx: %s: pass %s: stencil ignored (render target size differs from back buffer)",
           info_.name.c_str(), p.name.c_str());

    std::vector<VkAttachmentDescription> ad;
    std::vector<VkAttachmentReference> refs;
    for (const auto& a : atts) {
      VkAttachmentDescription d{};
      d.format = a.format;
      d.samples = VK_SAMPLE_COUNT_1_BIT;
      d.loadOp = p.clear_render_targets ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
      d.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      d.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      d.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      d.initialLayout = d.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
      refs.push_back({uint32_t(ad.size()), VK_IMAGE_LAYOUT_GENERAL});
      ad.push_back(d);
    }
    VkAttachmentReference dsRef{uint32_t(ad.size()), VK_IMAGE_LAYOUT_GENERAL};
    if (useStencil) {
      VkAttachmentDescription d{};
      d.format = kStencilFormat;
      d.samples = VK_SAMPLE_COUNT_1_BIT;
      d.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      d.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      d.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
      d.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
      d.initialLayout = d.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
      ad.push_back(d);
    }
    VkSubpassDescription sp{};
    sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sp.colorAttachmentCount = uint32_t(refs.size());
    sp.pColorAttachments = refs.data();
    sp.pDepthStencilAttachment = useStencil ? &dsRef : nullptr;
    VkRenderPassCreateInfo rci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rci.attachmentCount = uint32_t(ad.size());
    rci.pAttachments = ad.data();
    rci.subpassCount = 1;
    rci.pSubpasses = &sp;
    if (vk_.CreateRenderPass(dev_, &rci, nullptr, &g.rp) != VK_SUCCESS) return false;
    g.numAttachments = uint32_t(ad.size());

    std::vector<VkImageView> views;
    for (const auto& a : atts) views.push_back(a.view);
    if (useStencil) views.push_back(stencil_.rtView);
    VkFramebufferCreateInfo fci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fci.renderPass = g.rp;
    fci.attachmentCount = uint32_t(views.size());
    fci.pAttachments = views.data();
    fci.width = atts[0].ext.width;
    fci.height = atts[0].ext.height;
    fci.layers = 1;
    if (vk_.CreateFramebuffer(dev_, &fci, nullptr, &g.fb) != VK_SUCCESS) return false;
    g.fbExtent = atts[0].ext;
    g.viewport = {p.viewport_width ? std::min(p.viewport_width, g.fbExtent.width) : g.fbExtent.width,
                  p.viewport_height ? std::min(p.viewport_height, g.fbExtent.height) : g.fbExtent.height};
    g.vertexCount = p.num_vertices;

    // Pipeline.
    VkPipelineShaderStageCreateInfo stages[2]{};
    uint32_t nStages = 0;
    VkShaderModule vs = moduleFor(fx_->spirv, p.vs_entry_point);
    if (!vs) return false;
    stages[nStages++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,
                         vs, p.vs_entry_point.c_str(), nullptr};
    if (!p.ps_entry_point.empty()) {
      VkShaderModule ps = moduleFor(fx_->spirv, p.ps_entry_point);
      if (!ps) return false;
      stages[nStages++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                           VK_SHADER_STAGE_FRAGMENT_BIT, ps, p.ps_entry_point.c_str(), nullptr};
    }
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = toVk(p.topology);
    VkPipelineViewportStateCreateInfo vps{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vps.viewportCount = 1;
    vps.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    if (useStencil) {
      ds.stencilTestEnable = VK_TRUE;
      VkStencilOpState s{};
      s.failOp = toVk(p.stencil_fail_op);
      s.passOp = toVk(p.stencil_pass_op);
      s.depthFailOp = toVk(p.stencil_depth_fail_op);
      s.compareOp = toVk(p.stencil_comparison_func);
      s.compareMask = p.stencil_read_mask;
      s.writeMask = p.stencil_write_mask;
      s.reference = p.stencil_reference_value;
      ds.front = ds.back = s;
    }
    std::vector<VkPipelineColorBlendAttachmentState> cbs;
    for (size_t k = 0; k < atts.size(); ++k) {
      VkPipelineColorBlendAttachmentState c{};
      c.blendEnable = p.blend_enable[k] ? VK_TRUE : VK_FALSE;
      c.srcColorBlendFactor = toVk(p.source_color_blend_factor[k]);
      c.dstColorBlendFactor = toVk(p.dest_color_blend_factor[k]);
      c.colorBlendOp = toVk(p.color_blend_op[k]);
      c.srcAlphaBlendFactor = toVk(p.source_alpha_blend_factor[k]);
      c.dstAlphaBlendFactor = toVk(p.dest_alpha_blend_factor[k]);
      c.alphaBlendOp = toVk(p.alpha_blend_op[k]);
      c.colorWriteMask = p.render_target_write_mask[k] & 0xF;
      if (isIntFormat(atts[k].format)) c.blendEnable = VK_FALSE;
      cbs.push_back(c);
    }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = uint32_t(cbs.size());
    cb.pAttachments = cbs.data();
    VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 2;
    dy.pDynamicStates = dyn;
    VkGraphicsPipelineCreateInfo gp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gp.stageCount = nStages;
    gp.pStages = stages;
    gp.pVertexInputState = &vi;
    gp.pInputAssemblyState = &ia;
    gp.pViewportState = &vps;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pDepthStencilState = &ds;
    gp.pColorBlendState = &cb;
    gp.pDynamicState = &dy;
    gp.layout = g.layout;
    gp.renderPass = g.rp;
    return vk_.CreateGraphicsPipelines(dev_, pcache_, 1, &gp, nullptr, &g.pipeline) == VK_SUCCESS;
  }

  bool writeStaticSets(const rfx::pass& p, PassGpu& g, int samplingBB) {
    const rfx::effect_module& m = *fx_->module;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool_;
    ai.descriptorSetCount = 3;
    ai.pSetLayouts = g.setLayouts;
    if (vk_.AllocateDescriptorSets(dev_, &ai, g.sets) != VK_SUCCESS) return false;

    std::vector<VkWriteDescriptorSet> w;
    std::vector<VkDescriptorImageInfo> imgs;
    imgs.reserve(p.texture_bindings.size() + p.storage_bindings.size());
    VkDescriptorBufferInfo bi{ubo_, 0, VK_WHOLE_SIZE};
    {
      VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      x.dstSet = g.sets[0];
      x.dstBinding = 0;
      x.descriptorCount = 1;
      x.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      x.pBufferInfo = &bi;
      w.push_back(x);
    }
    for (const auto& tb : p.texture_bindings) {
      const auto& smp = m.samplers[tb.index];
      VkImageView v = sampleView(textureIndex(smp.texture_name), tb.srgb, samplingBB);
      if (!v) return false;
      imgs.push_back({samplers_[tb.index], v, VK_IMAGE_LAYOUT_GENERAL});
      VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      x.dstSet = g.sets[1];
      x.dstBinding = tb.entry_point_binding;
      x.descriptorCount = 1;
      x.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      x.pImageInfo = &imgs.back();
      w.push_back(x);
    }
    for (const auto& sb : p.storage_bindings) {
      const auto& st = m.storages[sb.index];
      const int ti = textureIndex(st.texture_name);
      if (ti < 0) return false;
      const auto& t = m.textures[size_t(ti)];
      if (t.semantic == "COLOR" || t.semantic == "DEPTH") return false;
      auto it = textures_[size_t(ti)].storageViews.find(st.level);
      if (it == textures_[size_t(ti)].storageViews.end()) return false;
      imgs.push_back({VK_NULL_HANDLE, it->second, VK_IMAGE_LAYOUT_GENERAL});
      VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
      x.dstSet = g.sets[2];
      x.dstBinding = sb.entry_point_binding;
      x.descriptorCount = 1;
      x.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
      x.pImageInfo = &imgs.back();
      w.push_back(x);
    }
    vk_.UpdateDescriptorSets(dev_, uint32_t(w.size()), w.data(), 0, nullptr);
    return true;
  }

  // ---- helper passes with per-view cached descriptor sets ------------------

  VkDescriptorSet allocDynamic(VkDescriptorSetLayout layout) {
    for (int attempt = 0; attempt < 2; ++attempt) {
      if (!dynPools_.empty()) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = dynPools_.back();
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &layout;
        VkDescriptorSet s = VK_NULL_HANDLE;
        if (vk_.AllocateDescriptorSets(dev_, &ai, &s) == VK_SUCCESS) return s;
      }
      VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64},
                                       {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 128}};
      VkDescriptorPoolCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
      ci.maxSets = 64;
      ci.poolSizeCount = 2;
      ci.pPoolSizes = sizes;
      VkDescriptorPool p = VK_NULL_HANDLE;
      if (vk_.CreateDescriptorPool(dev_, &ci, nullptr, &p) != VK_SUCCESS) return VK_NULL_HANDLE;
      dynPools_.push_back(p);
    }
    return VK_NULL_HANDLE;
  }

  void retireDynamic() {
    // Sets may still be referenced by in-flight command buffers: keep pools alive until destroyAll().
    dynCache_.clear();
    retiredPools_.insert(retiredPools_.end(), dynPools_.begin(), dynPools_.end());
    dynPools_.clear();
  }

  bool runHelper(VkCommandBuffer cmd, int which, VkImageView external, VkImageView own, VkImageLayout extLayout,
                 uint32_t gx, uint32_t gy) {
    if (!external || !own) return false;
    PassGpu& h = helpers_[which];
    const auto key = std::make_tuple(which, external, own);
    VkDescriptorSet sets[3]{};
    auto it = dynCache_.find(key);
    if (it != dynCache_.end()) {
      sets[1] = it->second[0];
      sets[2] = it->second[1];
    } else {
      if (dynCache_.size() > 512) {
        logf(LogLevel::Warn, "fx: %s: descriptor cache overflow, resetting", info_.name.c_str());
        retireDynamic();
      }
      const rfx::pass& p = helper_->module->techniques[0].passes[size_t(which)];
      const rfx::effect_module& m = *helper_->module;
      std::vector<VkWriteDescriptorSet> w;
      std::vector<VkDescriptorImageInfo> imgs;
      imgs.reserve(4);
      if (h.hasSet[1]) sets[1] = allocDynamic(h.setLayouts[1]);
      if (h.hasSet[2]) sets[2] = allocDynamic(h.setLayouts[2]);
      if ((h.hasSet[1] && !sets[1]) || (h.hasSet[2] && !sets[2])) return false;
      for (const auto& tb : p.texture_bindings) {  // only RfDepthSrc / RfMotionSrc
        imgs.push_back({linearSampler_, external, extLayout});
        VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        x.dstSet = sets[1];
        x.dstBinding = tb.entry_point_binding;
        x.descriptorCount = 1;
        x.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        x.pImageInfo = &imgs.back();
        w.push_back(x);
      }
      for (const auto& sb : p.storage_bindings) {
        const std::string& tex = m.storages[sb.index].texture_name;
        const bool isExternal = tex.find("RfColorTex") != std::string::npos;
        imgs.push_back({VK_NULL_HANDLE, isExternal ? external : own, VK_IMAGE_LAYOUT_GENERAL});
        VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        x.dstSet = sets[2];
        x.dstBinding = sb.entry_point_binding;
        x.descriptorCount = 1;
        x.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        x.pImageInfo = &imgs.back();
        w.push_back(x);
      }
      vk_.UpdateDescriptorSets(dev_, uint32_t(w.size()), w.data(), 0, nullptr);
      dynCache_[key] = {sets[1], sets[2]};
    }
    vk_.CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, h.pipeline);
    for (uint32_t s = 1; s < 3; ++s)
      if (h.hasSet[s]) vk_.CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, h.layout, s, 1, &sets[s], 0, nullptr);
    vk_.CmdDispatch(cmd, gx, gy, 1);
    return true;
  }

  void destroyPass(PassGpu& g) {
    if (g.pipeline) vk_.DestroyPipeline(dev_, g.pipeline, nullptr);
    if (g.layout) vk_.DestroyPipelineLayout(dev_, g.layout, nullptr);
    for (auto l : g.setLayouts)
      if (l) vk_.DestroyDescriptorSetLayout(dev_, l, nullptr);
    if (g.fb) vk_.DestroyFramebuffer(dev_, g.fb, nullptr);
    if (g.rp) vk_.DestroyRenderPass(dev_, g.rp, nullptr);
    g = PassGpu{};
  }

  void destroyAll() {
    if (!dev_ || !vkReady_) return;
    for (auto& p : passes_) destroyPass(p);
    passes_.clear();
    for (auto& h : helpers_) destroyPass(h);
    retireDynamic();
    for (auto p : retiredPools_) vk_.DestroyDescriptorPool(dev_, p, nullptr);
    retiredPools_.clear();
    if (pool_) vk_.DestroyDescriptorPool(dev_, pool_, nullptr);
    pool_ = VK_NULL_HANDLE;
    for (auto& [n, m] : shaderModules_) vk_.DestroyShaderModule(dev_, m, nullptr);
    shaderModules_.clear();
    for (auto s : samplers_) vk_.DestroySampler(dev_, s, nullptr);
    samplers_.clear();
    if (linearSampler_) vk_.DestroySampler(dev_, linearSampler_, nullptr);
    linearSampler_ = VK_NULL_HANDLE;
    for (auto& u : uploads_) destroyUpload(u);
    uploads_.clear();
    for (size_t i = 0; i < textures_.size(); ++i) {
      if (i < sharedKeys_.size() && !sharedKeys_[i].empty()) {
        std::lock_guard<std::mutex> l(g_sharedMtx);
        auto it = g_shared.find(std::make_pair(dev_, sharedKeys_[i]));
        if (it != g_shared.end() && --it->second.refs == 0) {
          destroyImage(it->second.img);
          g_shared.erase(it);
        }
        textures_[i] = GpuImage{};
        continue;
      }
      destroyImage(textures_[i]);
    }
    textures_.clear();
    sharedKeys_.clear();
    destroyImage(bb_[0]); destroyImage(bb_[1]); destroyImage(depth_); destroyImage(stencil_);
    if (ubo_) vk_.DestroyBuffer(dev_, ubo_, nullptr);
    if (uboMem_) vk_.FreeMemory(dev_, uboMem_, nullptr);
    ubo_ = VK_NULL_HANDLE;
    uboMem_ = VK_NULL_HANDLE;
    built_ = {0, 0};
  }

  TechniqueRef ref_;
  fs::path root_;
  EffectInfo info_;
  bool reflectOk_ = false;
  bool passthrough_ = false, passthroughLogged_ = false;
  uint32_t colorSpace_ = 1;  // BUFFER_COLOR_SPACE (1 sRGB, 2 scRGB)
  std::map<std::string, float> paramValues_;

  Vk vk_;
  VkDevice dev_ = VK_NULL_HANDLE;
  VkPipelineCache pcache_ = VK_NULL_HANDLE;  // core ShaderCache pipeline cache
  refrakt::ShaderCache* shaderCache_ = nullptr;
  VkPhysicalDeviceMemoryProperties memProps_{};
  bool vkReady_ = false;
  VkExtent2D built_{0, 0}, failedExtent_{0, 0};
  bool needClear_ = true, depthCleared_ = false, usesDepth_ = false, dropDynamic_ = false;
  bool everRecorded_ = false;
  std::vector<int> motionTex_;             // shared motion textures refrakt fills (texture indices)
  std::vector<std::string> motionWrites_;  // convention names this technique writes (g_motionWriters)
  bool motionLogged_ = false;

  // Async build (startBuild / finishBuild).
  std::thread buildThread_;
  std::atomic<bool> buildDone_{false}, cancel_{false};
  std::atomic<bool> building_{false};
  bool buildOk_ = false;
  VkExtent2D buildExt_{0, 0};
  std::mutex paramMtx_;

  std::optional<CompiledEffect> fx_, helper_;
  UniformBlock ub_;
  std::vector<GpuImage> textures_;
  std::vector<std::string> sharedKeys_;  // per texture: g_shared key, "" = own image
  std::vector<PendingUpload> uploads_;
  uint64_t builtGeneration_ = 0;
  GpuImage bb_[2], depth_, stencil_;
  VkBuffer ubo_ = VK_NULL_HANDLE;
  VkDeviceMemory uboMem_ = VK_NULL_HANDLE;
  std::vector<VkSampler> samplers_;
  VkSampler linearSampler_ = VK_NULL_HANDLE;
  std::map<std::string, VkShaderModule> shaderModules_;
  std::vector<PassGpu> passes_;
  PassGpu helpers_[kHelperCount];
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  std::vector<VkDescriptorPool> dynPools_, retiredPools_;
  std::map<std::tuple<int, VkImageView, VkImageView>, std::array<VkDescriptorSet, 2>> dynCache_;
  int finalBB_ = 0;
};

}  // namespace

std::unique_ptr<Effect> createEffect(std::string_view effectName, const fs::path& root) {
  std::string rel, tech;
  if (!parseEffectName(effectName, rel, tech)) return nullptr;
  TechniqueRef r;
  r.file = root / rel;
  r.relFile = rel;
  r.technique = tech;
  std::error_code ec;
  if (!fs::exists(r.file, ec)) {
    for (const auto& [other, rec] : registeredRoots())
      if (fs::exists(other / rel, ec)) return std::make_unique<FxEffect>(TechniqueRef{other / rel, rel, tech}, other);
    return nullptr;
  }
  return std::make_unique<FxEffect>(std::move(r), root);
}

std::unique_ptr<Effect> makeFxEffect(TechniqueRef ref, const fs::path& root) {
  return std::make_unique<FxEffect>(std::move(ref), root);
}

}  // namespace refrakt::fx
