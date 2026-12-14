// SPDX-License-Identifier: MIT-0
// "refrakt_ssr" (Stage::Scene): screen-space reflections built on AMD FidelityFX
// Stochastic Screen Space Reflections 1.5 + the FidelityFX reflections denoiser
// (MIT, third_party/fidelityfx-sssr, FidelityFX-SDK v1.1.4, compiled from the
// SDK's own GLSL passes at build time; local changes listed in its README.refrakt).
//   ssr_prep (ours)   providers -> SSSR inputs at trace res (half by default):
//                     inverse depth, depth-derived normals, roughness +
//                     reflectivity heuristic, hit confidence (HUD / AI-depth
//                     silhouette guard), linear colour, uv motion
//   SSSR              depth hierarchy (SPD) -> classify tiles (ray + denoiser
//                     tile lists) -> blue noise -> indirect args -> intersect
//   denoiser          reproject -> prefilter -> resolve temporal
//   ssr_apply (ours)  depth-aware upsample + Fresnel composite into ctx.color
// The host logic mirrors ffx_sssr.cpp / ffx_denoiser.cpp (resource ping-pong,
// clears, history copies); see src/ssr_logic.h. A post-process has no camera:
// the matrices are a synthetic perspective camera (fov param) whose reversed-Z
// device depth is refrakt's inverse depth (ssr_logic.h).
#include "ssr_logic.h"

#include <refrakt/dispatch.h>
#include <refrakt/effect.h>
#include <refrakt/frame.h>
#include <refrakt/log.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

#include "ssr_apply_spv.h"
#include "ssr_prep_spv.h"
#include "sssr_classify_spv.h"
#include "sssr_depth_spv.h"
#include "sssr_intersect_spv.h"
#include "sssr_noise_spv.h"
#include "sssr_args_spv.h"
#include "dnsr_prefilter_spv.h"
#include "dnsr_reproject_spv.h"
#include "dnsr_resolve_spv.h"

namespace refrakt::ss::ssr {
namespace sdk_noise {
// AMD's Owen-scrambled Sobol sequence + 1 spp scrambling tile (MIT, vendored as is).
#include "samplerBlueNoiseErrorDistribution_128x128_OptimizedFor_2d2d2d2d_1spp.cpp"
}  // namespace sdk_noise

namespace {

constexpr VkDescriptorType S = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr VkDescriptorType I = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
constexpr VkDescriptorType U = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr VkDescriptorType P = VK_DESCRIPTOR_TYPE_SAMPLER;
constexpr VkDescriptorType C = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
constexpr VkDescriptorType B = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr uint32_t kRing = 8;
constexpr uint32_t kUboStride = 1024;  // cbSSSR at +0 (460 B), cbDenoiserReflections at +512 (236 B)
constexpr uint32_t kSpdSlots = 13;     // rw_depth_hierarchy[13]
constexpr VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL;

struct Bind {
    uint32_t binding;
    VkDescriptorType type;
    uint32_t count = 1;
};

enum PassId { kPrep, kDepth, kClassify, kNoise, kArgs, kIntersect, kReproject, kPrefilter, kResolve, kApply, kPassCount };

// = the *_BIND_* defines of the vendored pass files (glslangValidator -q reflection)
// plus refrakt's local changes (classify: colour at 2, intersect: material at 2).
const std::vector<Bind> kBinds[kPassCount] = {
    /* prep */ {{0, C}, {1, C}, {2, C}, {3, C}, {4, C}, {5, C}, {10, I}, {11, I}, {12, I}, {13, I}, {14, I}, {15, I}},
    /* depth */ {{0, S}, {2000, B}, {2001, I, kSpdSlots}},
    /* classify */ {{0, S}, {1, S}, {2, S}, {3, S}, {4, S}, {2000, I}, {2001, B}, {2002, B}, {2003, B}, {2004, I}, {3000, U}},
    /* noise */ {{0, S}, {1, S}, {2000, I}, {3000, U}},
    /* args */ {{2000, B}, {2001, B}},
    /* intersect */ {{0, S}, {1, S}, {2, S}, {3, S}, {4, S}, {5, S}, {2000, I}, {2001, B}, {2002, B}, {3000, U}},
    /* reproject */ {{2, S}, {3, S}, {4, S}, {7, S}, {8, S}, {9, S}, {10, S}, {12, S}, {13, S}, {14, S}, {15, S},
                     {1000, P}, {2001, I}, {2002, I}, {2003, I}, {2005, B}, {2009, I}, {3000, U}},
    /* prefilter */ {{2, S}, {4, S}, {7, S}, {9, S}, {11, S}, {12, S}, {1000, P}, {2000, I}, {2001, I}, {2005, B}, {3000, U}},
    /* resolve */ {{7, S}, {8, S}, {9, S}, {10, S}, {11, S}, {12, S}, {16, S}, {1000, P}, {2000, I}, {2001, I}, {2005, B},
                   {3000, U}},
    /* apply */ {{0, C}, {1, C}, {2, C}, {3, C}, {4, C}, {5, C}, {6, C}, {10, I}},
};

// std140 mirrors of the vendored callbacks' constant buffers.
struct CbSssr {
    float invViewProjection[16], projection[16], invProjection[16], viewMatrix[16], invView[16], prevViewProjection[16];
    uint32_t renderSize[2];
    float inverseRenderSize[2];
    float normalsUnpackMul, normalsUnpackAdd;
    uint32_t roughnessChannel, isRoughnessPerceptual;
    float iblFactor, temporalStabilityFactor, depthBufferThickness, roughnessThreshold, varianceThreshold;
    uint32_t frameIndex, maxTraversalIntersections, minTraversalOccupancy, mostDetailedMip, samplesPerQuad,
        temporalVarianceGuidedTracingEnabled;
};
static_assert(sizeof(CbSssr) == 460 && sizeof(CbSssr) <= 512);
struct CbDenoiser {
    float invProjection[16], invView[16], prevViewProjection[16];
    uint32_t renderSize[2];
    float inverseRenderSize[2];
    float motionVectorScale[2];
    float normalsUnpackMul, normalsUnpackAdd;
    uint32_t isRoughnessPerceptual;
    float temporalStabilityFactor, roughnessThreshold;
};
static_assert(sizeof(CbDenoiser) == 236);

struct SsrPush {  // shaders/ssr_common.glsl
    float full[2], invFull[2], size[2], invSize[2];
    float tx, ty, ca, cb;
    uint32_t flags, frame;
    float p[18];
};
static_assert(sizeof(SsrPush) == 128);
enum : uint32_t {
    kFDepthConf = 1, kFHud = 2, kFMotion = 4, kFNormals = 8, kFMaterial = 16, kFHdr = 32, kFEngine = 64, kFGuard = 128
};

// A descriptor value: one image view (or `views` for arrays), a buffer, or a UBO range.
struct Res {
    uint32_t binding;
    VkImageView view = VK_NULL_HANDLE;
    const BufferRef* buf = nullptr;
    uint32_t off = 0, size = 0;
    const VkImageView* views = nullptr;
};

bool usable(const ImageRef* r) { return r && r->image != VK_NULL_HANDLE && r->view != VK_NULL_HANDLE; }


// SSSR + SPD need Vulkan 1.1 subgroup ops (FFX_WAVE).
const char* unsupported(const FrameContext& ctx)
{
    if (ctx.apiVersion && ctx.apiVersion < VK_API_VERSION_1_1) return "Vulkan 1.0 app (SSSR passes need 1.1)";
    if (!ctx.vk || !ctx.vk->GetPhysicalDeviceProperties2 || !ctx.phys) return ctx.apiVersion ? "no vkGetPhysicalDeviceProperties2" : nullptr;
    VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg};
    ctx.vk->GetPhysicalDeviceProperties2(ctx.phys, &p2);
    if (!(sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT)) return "no subgroup ops in compute shaders";
    const VkSubgroupFeatureFlags need = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                        VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                                        VK_SUBGROUP_FEATURE_QUAD_BIT;
    if ((sg.supportedOperations & need) != need) return "missing subgroup operations";
    if (sg.subgroupSize < 4) return "subgroup size < 4";
    return nullptr;
}

template <size_t N>
std::span<const uint32_t> words(const uint32_t (&a)[N])
{
    return {a, N};
}

class SsrEffect final : public Effect {
public:
    SsrEffect()
    {
        info_.name = "refrakt_ssr";
        info_.stage = Stage::Scene;
        info_.needs = {"depth", "hud_mask", "scene_cut"};
        info_.optionalNeeds = {{"motion", "temporal"}, {"normals", "gbuffer"}, {"material", "gbuffer"}};
        info_.after = {"refrakt_gtao", "refrakt_ssgi", "ssao"};
        info_.before = {"fog_depth", "dof", "bloom", "bloom_lite"};
        info_.minScale = 0.5f;
        info_.importance = 30;
        info_.params = {
            {"strength", ParamDesc::Float, 1.f, 0.f, 2.f, "Strength (reflectivity scale)"},
            {"floor", ParamDesc::Float, 0.7f, 0.f, 1.f, "Floors and flat up-facing surfaces"},
            {"walls", ParamDesc::Float, 0.15f, 0.f, 1.f, "Other flat glossy-looking surfaces"},
            {"f0", ParamDesc::Float, 0.06f, 0.f, 1.f, "Reflectance at normal incidence (Fresnel F0)"},
            {"roughness_bias", ParamDesc::Float, 0.f, -0.5f, 0.5f, "Roughness bias (+ blurrier)"},
            {"roughness_min", ParamDesc::Float, 0.15f, 0.f, 1.f, "Roughness of the smoothest surfaces"},
            {"roughness_max", ParamDesc::Float, 0.4f, 0.f, 1.f, "Roughness of textured surfaces"},
            {"roughness_threshold", ParamDesc::Float, 0.2f, 0.01f, 1.f, "Rays only below this roughness^2 (SSSR)"},
            {"blend", ParamDesc::Int, 0.f, 0.f, 1.f, "Composite (0 mix, energy conserving / 1 add)"},
            {"resolution", ParamDesc::Int, 1.f, 0.f, 1.f, "Trace resolution (full/half)"},
            {"quality", ParamDesc::Int, 4.f, 0.f, 4.f, "Max ray steps (32/48/64/128/auto)"},
            {"temporal", ParamDesc::Bool, 1.f, 0.f, 1.f, "Temporal denoising with motion vectors"},
            {"temporal_stability", ParamDesc::Float, 0.7f, 0.f, 1.f, "Temporal stability (SSSR)"},
            {"thickness", ParamDesc::Float, -1.f, -1.f, 4.f, "Depth thickness (view units; -1 auto)"},
            {"normal_px", ParamDesc::Float, -1.f, -1.f, 8.f, "Normal baseline px (-1 auto: AI 3, engine 1)"},
            {"planar_tolerance", ParamDesc::Float, 1.f, 0.1f, 10.f, "Planarity tolerance (x)"},
            {"confidence", ParamDesc::Float, 1.f, 0.f, 1.f, "Fade where estimated depth is unsure"},
            {"edge_guard", ParamDesc::Int, -1.f, -1.f, 1.f, "Silhouette guard: no hits on unsure depth edges (-1 auto: AI)"},
            {"depth_kind", ParamDesc::Int, 0.f, 0.f, 2.f, "Depth kind (auto/AI/engine)"},
            {"depth_ratio", ParamDesc::Float, 0.f, 0.f, 200.f, "Scene depth ratio far/near (0 = 40)"},
            {"fov", ParamDesc::Float, 70.f, 30.f, 120.f, "Assumed vertical FOV"},
            {"max_depth", ParamDesc::Float, 1.f, 0.05f, 1.f, "Max depth (fraction of scene)"},
            {"sky_cutoff", ParamDesc::Float, 0.02f, 0.f, 0.2f, "Sky cutoff (inverse depth)"},
            {"respect_hud", ParamDesc::Bool, 1.f, 0.f, 1.f, "Skip HUD"},
            {"gbuffer", ParamDesc::Bool, 1.f, 0.f, 1.f, "Use the game's own normals / material (injector G-buffer)"},
            {"debug", ParamDesc::Int, 0.f, 0.f, 7.f,
             "Debug (1 reflection, 2 amount, 3 reflectivity, 4 roughness, 5 normals, 6 hit confidence, 7 raw)"},
        };
        for (const auto& p : info_.params) params_.push_back(p.def);
        std::snprintf(owner_, sizeof owner_, "refrakt_ssr@%p", static_cast<void*>(this));
    }
    ~SsrEffect() override { destroy(); }

    const EffectInfo& info() const override { return info_; }
    bool init(FrameContext& ctx) override;
    void setParam(std::string_view name, float v) override
    {
        for (size_t i = 0; i < info_.params.size(); ++i)
            if (info_.params[i].name == name) {
                params_[i] = std::clamp(v, info_.params[i].min, info_.params[i].max);
                return;
            }
    }
    bool setScaleFactor(float f) override
    {
        factor_ = std::clamp(f, 0.25f, 1.f);
        return true;
    }
    void resize(VkExtent2D) override { needReset_ = true; }
    void record(FrameContext& ctx) override;

private:
    struct Pass {
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;  // owned by ShaderCache
        VkPipelineLayout layout = VK_NULL_HANDLE;    // owned by ShaderCache
        VkPipeline pipe = VK_NULL_HANDLE;            // owned by ShaderCache
        std::array<VkDescriptorSet, kRing> sets{};
    };
    struct Hierarchy {  // own image: needs a mip chain, the pool has single-mip images
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView all = VK_NULL_HANDLE;
        std::array<VkImageView, 7> mip{};
        uint32_t w = 0, h = 0, levels = 0;
    };

    float prm(std::string_view n) const
    {
        for (size_t i = 0; i < info_.params.size(); ++i)
            if (info_.params[i].name == n) return params_[i];
        return 0.f;
    }
    bool makePass(FrameContext& ctx, PassId id, std::span<const uint32_t> spirv, uint32_t push);
    void destroy();
    void destroyHierarchy();
    bool ensureHierarchy(uint32_t w, uint32_t h);
    void write(PassId id, uint32_t slot, std::initializer_list<Res> res);
    void bind(VkCommandBuffer cmd, PassId id, uint32_t slot, const SsrPush* push = nullptr);
    void barrier(VkCommandBuffer cmd, bool indirect = false);

    EffectInfo info_;
    std::vector<float> params_;
    char owner_[48]{};
    VkDevice device_ = VK_NULL_HANDLE;
    const DeviceDispatch* vk_ = nullptr;
    ResourcePool* pool_ = nullptr;
    VkSampler linear_ = VK_NULL_HANDLE;  // owned by ShaderCache
    VkDescriptorPool descPool_ = VK_NULL_HANDLE;
    std::array<Pass, kPassCount> passes_{};
    Hierarchy hz_{};
    BufferRef* ubo_ = nullptr;
    uint32_t ring_ = 0;
    uint32_t sssrFrame_ = 0;
    uint64_t lastRecord_ = ~0ull - 1;
    bool needReset_ = true;
    bool warned_ = false;
    bool lastTemporal_ = false;
    float factor_ = 1.f;
    std::vector<VkImage> lastImages_;
};

void SsrEffect::destroyHierarchy()
{
    if (!vk_ || !device_) return;
    for (VkImageView v : hz_.mip)
        if (v) vk_->DestroyImageView(device_, v, nullptr);
    if (hz_.all) vk_->DestroyImageView(device_, hz_.all, nullptr);
    if (hz_.image) vk_->DestroyImage(device_, hz_.image, nullptr);
    if (hz_.mem) vk_->FreeMemory(device_, hz_.mem, nullptr);
    hz_ = {};
}

void SsrEffect::destroy()
{
    if (!vk_ || device_ == VK_NULL_HANDLE) return;
    destroyHierarchy();
    if (descPool_) vk_->DestroyDescriptorPool(device_, descPool_, nullptr);
    descPool_ = VK_NULL_HANDLE;
    passes_ = {};
    if (pool_ && owner_[0]) pool_->release(owner_);
    ubo_ = nullptr;
    device_ = VK_NULL_HANDLE;
}

bool SsrEffect::makePass(FrameContext& ctx, PassId id, std::span<const uint32_t> spirv, uint32_t push)
{
    Pass& p = passes_[id];
    std::vector<VkDescriptorSetLayoutBinding> lb;
    for (const Bind& b : kBinds[id]) {
        VkDescriptorSetLayoutBinding x{};
        x.binding = b.binding;
        x.descriptorType = b.type;
        x.descriptorCount = b.count;
        x.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        lb.push_back(x);
    }
    p.dsl = ctx.shaders->setLayout(lb);
    if (!p.dsl) return false;
    VkDescriptorSetLayout sl[] = {p.dsl};
    p.layout = ctx.shaders->pipelineLayout(sl, push);
    if (!p.layout) return false;
    p.pipe = ctx.shaders->computePipeline(spirv, p.layout, "main", nullptr);
    if (!p.pipe) return false;
    std::array<VkDescriptorSetLayout, kRing> layouts;
    layouts.fill(p.dsl);
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = descPool_;
    ai.descriptorSetCount = kRing;
    ai.pSetLayouts = layouts.data();
    return vk_->AllocateDescriptorSets(device_, &ai, p.sets.data()) == VK_SUCCESS;
}

bool SsrEffect::init(FrameContext& ctx)
{
    destroy();
    device_ = ctx.device;
    vk_ = ctx.vk;
    pool_ = ctx.pool;
    if (!vk_ || !device_ || !pool_ || !ctx.shaders) return false;
    if (const char* why = unsupported(ctx)) {
        refrakt::log(refrakt::Level::Warn, "refrakt_ssr: %s; skipped", why);
        device_ = VK_NULL_HANDLE;
        return false;
    }
    auto fail = [&](const char* what) {
        refrakt::log(refrakt::Level::Warn, "refrakt_ssr: init failed at %s", what);
        destroy();
        return false;
    };
    linear_ = ctx.shaders->linearSampler();
    if (!linear_) return fail("sampler");

    uint32_t counts[6] = {};  // S I U P C B
    const VkDescriptorType types[6] = {S, I, U, P, C, B};
    for (const auto& t : kBinds)
        for (const Bind& b : t)
            for (int k = 0; k < 6; ++k)
                if (types[k] == b.type) counts[k] += b.count;
    VkDescriptorPoolSize sizes[6];
    for (int i = 0; i < 6; ++i) sizes[i] = {types[i], counts[i] * kRing};
    VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dp.maxSets = kPassCount * kRing;
    dp.poolSizeCount = 6;
    dp.pPoolSizes = sizes;
    if (vk_->CreateDescriptorPool(device_, &dp, nullptr, &descPool_) != VK_SUCCESS) return fail("descriptor pool");

    const uint32_t push = sizeof(SsrPush);
    if (!makePass(ctx, kPrep, words(rfx_ssr_prep), push)) return fail("prep");
    if (!makePass(ctx, kDepth, words(rfx_sssr_depth), 0)) return fail("depth downsample");
    if (!makePass(ctx, kClassify, words(rfx_sssr_classify), 0)) return fail("classify tiles");
    if (!makePass(ctx, kNoise, words(rfx_sssr_noise), 0)) return fail("blue noise");
    if (!makePass(ctx, kArgs, words(rfx_sssr_args), 0)) return fail("indirect args");
    if (!makePass(ctx, kIntersect, words(rfx_sssr_intersect), 0)) return fail("intersect");
    if (!makePass(ctx, kReproject, words(rfx_dnsr_reproject), 0)) return fail("reproject");
    if (!makePass(ctx, kPrefilter, words(rfx_dnsr_prefilter), 0)) return fail("prefilter");
    if (!makePass(ctx, kResolve, words(rfx_dnsr_resolve), 0)) return fail("resolve temporal");
    if (!makePass(ctx, kApply, words(rfx_ssr_apply), push)) return fail("apply");

    ubo_ = pool_->buffer(owner_, "ubo", VkDeviceSize(kUboStride) * kRing, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, true);
    if (!ubo_ || !ubo_->mapped) return fail("uniform buffer");
    needReset_ = true;
    lastImages_.clear();
    return true;
}

bool SsrEffect::ensureHierarchy(uint32_t w, uint32_t h)
{
    if (hz_.image && hz_.w == w && hz_.h == h) return true;
    if (hz_.image) vk_->DeviceWaitIdle(device_);  // resize only: the old image may be in flight
    destroyHierarchy();
    hz_.w = w;
    hz_.h = h;
    hz_.levels = hierarchyMips(w, h);
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R32_SFLOAT;
    ici.extent = {w, h, 1};
    ici.mipLevels = hz_.levels;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vk_->CreateImage(device_, &ici, nullptr, &hz_.image) != VK_SUCCESS) {
        hz_.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements mr{};
    vk_->GetImageMemoryRequirements(device_, hz_.image, &mr);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = pool_->memoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mai.memoryTypeIndex == UINT32_MAX || vk_->AllocateMemory(device_, &mai, nullptr, &hz_.mem) != VK_SUCCESS ||
        vk_->BindImageMemory(device_, hz_.image, hz_.mem, 0) != VK_SUCCESS) {
        destroyHierarchy();
        return false;
    }
    auto view = [&](uint32_t base, uint32_t count, VkImageView* out) {
        VkImageViewCreateInfo v{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        v.image = hz_.image;
        v.viewType = VK_IMAGE_VIEW_TYPE_2D;
        v.format = VK_FORMAT_R32_SFLOAT;
        v.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base, count, 0, 1};
        return vk_->CreateImageView(device_, &v, nullptr, out) == VK_SUCCESS;
    };
    if (!view(0, hz_.levels, &hz_.all)) {
        destroyHierarchy();
        return false;
    }
    for (uint32_t m = 0; m < hz_.levels; ++m)
        if (!view(m, 1, &hz_.mip[m])) {
            destroyHierarchy();
            return false;
        }
    return true;
}

void SsrEffect::write(PassId id, uint32_t slot, std::initializer_list<Res> res)
{
    std::array<VkWriteDescriptorSet, 24> w{};
    std::array<VkDescriptorImageInfo, 48> ii{};
    std::array<VkDescriptorBufferInfo, 24> bi{};
    uint32_t n = 0, ni = 0, nb = 0;
    for (const Res& r : res) {
        const Bind* bd = nullptr;
        for (const Bind& b : kBinds[id])
            if (b.binding == r.binding) bd = &b;
        if (!bd || n >= w.size()) continue;
        VkWriteDescriptorSet& x = w[n++];
        x.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        x.dstSet = passes_[id].sets[slot];
        x.dstBinding = r.binding;
        x.descriptorCount = bd->count;
        x.descriptorType = bd->type;
        if (bd->type == U || bd->type == B) {
            bi[nb] = {r.buf->buffer, r.off, bd->type == U ? r.size : VK_WHOLE_SIZE};
            x.pBufferInfo = &bi[nb++];
        } else {
            x.pImageInfo = &ii[ni];
            for (uint32_t k = 0; k < bd->count; ++k) {
                VkDescriptorImageInfo& d = ii[ni++];
                d.sampler = (bd->type == P || bd->type == C) ? linear_ : VK_NULL_HANDLE;
                d.imageView = bd->type == P ? VK_NULL_HANDLE : (r.views ? r.views[k] : r.view);
                d.imageLayout = bd->type == P ? VK_IMAGE_LAYOUT_UNDEFINED : G;
            }
        }
    }
    vk_->UpdateDescriptorSets(device_, n, w.data(), 0, nullptr);
}

void SsrEffect::bind(VkCommandBuffer cmd, PassId id, uint32_t slot, const SsrPush* push)
{
    const Pass& p = passes_[id];
    vk_->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
    vk_->CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.sets[slot], 0, nullptr);
    if (push) vk_->CmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SsrPush), push);
}

void SsrEffect::barrier(VkCommandBuffer cmd, bool indirect)
{
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                       VK_ACCESS_TRANSFER_WRITE_BIT | (indirect ? VK_ACCESS_INDIRECT_COMMAND_READ_BIT : 0u);
    vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                (indirect ? VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : 0u),
                            0, 1, &mb, 0, nullptr, 0, nullptr);
}

void SsrEffect::record(FrameContext& ctx)
{
    if (!device_ || !passes_[kApply].pipe || !ubo_ || !usable(&ctx.color) ||
        ctx.color.format != VK_FORMAT_R16G16B16A16_SFLOAT || !ctx.providers)
        return;
    const ImageRef* depth = ctx.providers->image("depth");
    if (!usable(depth)) return;
    const uint32_t fw = ctx.color.extent.width, fh = ctx.color.extent.height;
    const Size ts = traceSize(fw, fh, int(prm("resolution") + 0.5f), factor_);
    if (ts.w < 64 || ts.h < 64) return;
    if (!ensureHierarchy(ts.w, ts.h)) {
        if (!warned_) refrakt::log(refrakt::Level::Warn, "refrakt_ssr: depth hierarchy allocation failed, passing through");
        warned_ = true;
        return;
    }
    VkCommandBuffer cmd = ctx.cmd;

    // ---- providers ------------------------------------------------------------------
    const bool temporal = prm("temporal") > 0.5f;
    const ImageRef* motion = temporal ? ctx.providers->image("motion") : nullptr;
    const ImageRef* hud = ctx.providers->image("hud_mask");
    const ImageRef* depthConf = ctx.providers->image("depth.2");
    // engine G-buffer providers (injector, docs/contracts.md): real normals + roughness / reflectivity / F0
    const bool gbuf = prm("gbuffer") > 0.5f;
    const ImageRef* normalsP = gbuf ? ctx.providers->image("normals") : nullptr;
    const ImageRef* materialP = gbuf ? ctx.providers->image("material") : nullptr;
    if (!usable(motion)) motion = nullptr;
    if (!usable(hud)) hud = nullptr;
    if (!usable(depthConf)) depthConf = nullptr;
    if (!usable(normalsP)) normalsP = nullptr;
    if (!usable(materialP)) materialP = nullptr;
    const int kind = int(prm("depth_kind") + 0.5f);
    const bool engine = kind == 2 || (kind == 0 && !depthConf);
    if (engine) depthConf = nullptr;
    const bool respectHud = prm("respect_hud") > 0.5f && hud;
    const bool cut = ctx.providers->scalar("scene_cut") >= 0.5f;

    // ---- resources ------------------------------------------------------------------
    const VkExtent2D t{ts.w, ts.h};
    const VkExtent2D t8{groups(ts.w, 8), groups(ts.h, 8)};
    auto img = [&](const char* n, VkFormat f, VkExtent2D e) { return pool_->image(owner_, n, e, f); };
    ImageRef* dIn = img("depth_in", VK_FORMAT_R32_SFLOAT, t);
    ImageRef* normal[2] = {img("normal0", VK_FORMAT_R16G16B16A16_SFLOAT, t), img("normal1", VK_FORMAT_R16G16B16A16_SFLOAT, t)};
    ImageRef* material = img("material", VK_FORMAT_R8G8B8A8_UNORM, t);
    ImageRef* colorH = img("color", VK_FORMAT_R16G16B16A16_SFLOAT, t);
    ImageRef* motionH = img("motion", VK_FORMAT_R16G16_SFLOAT, t);
    ImageRef* rough[2] = {img("rough0", VK_FORMAT_R32_SFLOAT, t), img("rough1", VK_FORMAT_R32_SFLOAT, t)};
    ImageRef* rad[2] = {img("rad0", VK_FORMAT_R16G16B16A16_SFLOAT, t), img("rad1", VK_FORMAT_R16G16B16A16_SFLOAT, t)};
    ImageRef* var[2] = {img("var0", VK_FORMAT_R16_SFLOAT, t), img("var1", VK_FORMAT_R16_SFLOAT, t)};
    ImageRef* cnt[2] = {img("cnt0", VK_FORMAT_R16_SFLOAT, t), img("cnt1", VK_FORMAT_R16_SFLOAT, t)};
    ImageRef* avg[2] = {img("avg0", VK_FORMAT_B10G11R11_UFLOAT_PACK32, t8),
                        img("avg1", VK_FORMAT_B10G11R11_UFLOAT_PACK32, t8)};
    ImageRef* reproj = img("reproj", VK_FORMAT_R16G16B16A16_SFLOAT, t);
    ImageRef* depthHist = img("depth_hist", VK_FORMAT_R32_SFLOAT, t);
    ImageRef* blue = img("blue_noise", VK_FORMAT_R32G32_SFLOAT, {128, 128});
    ImageRef* sobol = img("sobol", VK_FORMAT_R32_UINT, {256, 256});
    ImageRef* scramble = img("scramble", VK_FORMAT_R32_UINT, {512, 256});
    ImageRef* sink = img("spd_sink", VK_FORMAT_R32_SFLOAT, {1, 1});
    ImageRef* all[] = {dIn,    normal[0], normal[1], material, colorH, motionH, rough[0], rough[1], rad[0], rad[1],
                       var[0], var[1],    cnt[0],    cnt[1],   avg[0], avg[1],  reproj,   depthHist, blue,  sobol,
                       scramble, sink};
    const VkDeviceSize pixels = VkDeviceSize(ts.w) * ts.h;
    BufferRef* rayList = pool_->buffer(owner_, "ray_list", pixels * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    BufferRef* tileList = pool_->buffer(owner_, "tile_list", pixels * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    BufferRef* counter = pool_->buffer(owner_, "ray_counter", 16,
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    BufferRef* args = pool_->buffer(owner_, "indirect_args", 32,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    BufferRef* atomic = pool_->buffer(owner_, "spd_atomic", 16,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    constexpr VkDeviceSize kSobolBytes = sizeof(sdk_noise::sobol_256spp_256d);
    constexpr VkDeviceSize kScrambleBytes = sizeof(sdk_noise::scramblingTile);
    static_assert(kSobolBytes == 256 * 256 * 4 && kScrambleBytes == 512 * 256 * 4);
    BufferRef* staging = pool_->buffer(owner_, "noise_staging", kSobolBytes + kScrambleBytes,
                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT, true);
    std::vector<VkImage> handles;
    for (ImageRef* r : all) {
        if (!usable(r)) {
            if (!warned_) refrakt::log(refrakt::Level::Warn, "refrakt_ssr: no pool images, passing through");
            warned_ = true;
            return;
        }
        handles.push_back(r->image);
    }
    for (BufferRef* b : {rayList, tileList, counter, args, atomic, staging})
        if (!b || !b->buffer || (b == staging && !b->mapped)) {
            if (!warned_) refrakt::log(refrakt::Level::Warn, "refrakt_ssr: no pool buffers, passing through");
            warned_ = true;
            return;
        }
    handles.push_back(hz_.image);
    handles.push_back(reinterpret_cast<VkImage>(counter->buffer));  // buffer recreation also resets
    const bool fresh = handles != lastImages_;
    lastImages_ = handles;

    // ---- fresh resources: GENERAL, zero, noise tables ---------------------------------
    if (fresh) {
        std::vector<VkImageMemoryBarrier> bs;
        auto toGeneral = [&](VkImage im, uint32_t levels) {
            VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = G;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = im;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, 1};
            bs.push_back(b);
        };
        for (ImageRef* r : all) {
            toGeneral(r->image, 1);
            r->layout = G;
        }
        toGeneral(hz_.image, hz_.levels);
        vk_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                                nullptr, uint32_t(bs.size()), bs.data());
        VkClearColorValue zero{};
        VkImageSubresourceRange r0{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (ImageRef* r : all)
            if (r != sobol && r != scramble) vk_->CmdClearColorImage(cmd, r->image, G, &zero, 1, &r0);
        VkImageSubresourceRange rh{VK_IMAGE_ASPECT_COLOR_BIT, 0, hz_.levels, 0, 1};
        vk_->CmdClearColorImage(cmd, hz_.image, G, &zero, 1, &rh);
        vk_->CmdFillBuffer(cmd, counter->buffer, 0, VK_WHOLE_SIZE, 0);
        vk_->CmdFillBuffer(cmd, atomic->buffer, 0, VK_WHOLE_SIZE, 0);
        auto* m = static_cast<uint8_t*>(staging->mapped);
        std::memcpy(m, sdk_noise::sobol_256spp_256d, kSobolBytes);
        std::memcpy(m + kSobolBytes, sdk_noise::scramblingTile, kScrambleBytes);
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {256, 256, 1};
        vk_->CmdCopyBufferToImage(cmd, staging->buffer, sobol->image, G, 1, &c);
        c.bufferOffset = kSobolBytes;
        c.imageExtent = {512, 256, 1};
        vk_->CmdCopyBufferToImage(cmd, staging->buffer, scramble->image, G, 1, &c);
        barrier(cmd);
    }

    // ---- history reset (first frame, resize, scene cut, frame gap, temporal toggled) --
    const bool reset = fresh || needReset_ || cut || ctx.frameIndex != lastRecord_ + 1 || temporal != lastTemporal_;
    needReset_ = false;
    lastRecord_ = ctx.frameIndex;
    lastTemporal_ = temporal;
    const uint32_t f = sssrFrame_++;
    const PingPong pp = pingPong(f);
    const int cur = int(f & 1u), prev = cur ^ 1;  // our own normal / roughness history ping-pong
    if (reset && !fresh) {
        VkClearColorValue zero{};
        VkImageSubresourceRange r0{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (ImageRef* r : {rad[0], rad[1], var[0], var[1], cnt[0], cnt[1], avg[0], avg[1], reproj, depthHist,
                            rough[0], rough[1]})
            vk_->CmdClearColorImage(cmd, r->image, G, &zero, 1, &r0);
    }
    if (reset) {  // finite history normals (a zero normal normalises to NaN in the denoiser)
        VkClearColorValue n{};
        n.float32[2] = -1.f;
        VkImageSubresourceRange r0{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vk_->CmdClearColorImage(cmd, normal[prev]->image, G, &n, 1, &r0);
        barrier(cmd);
    }

    // ---- constants ----------------------------------------------------------------------
    const float far = sceneRatio(prm("depth_ratio"));
    const Camera cam = camera(prm("fov"), float(fw) / float(fh), far);
    const Mat4 P = projection(cam), IP = invProjection(cam), Id = identity();
    const uint32_t slot = ring_;
    ring_ = (ring_ + 1) % kRing;
    const uint32_t cbOff = slot * kUboStride, dnOff = cbOff + 512;
    CbSssr cs{};
    std::memcpy(cs.invViewProjection, IP.data(), 64);
    std::memcpy(cs.projection, P.data(), 64);
    std::memcpy(cs.invProjection, IP.data(), 64);
    std::memcpy(cs.viewMatrix, Id.data(), 64);
    std::memcpy(cs.invView, Id.data(), 64);
    std::memcpy(cs.prevViewProjection, P.data(), 64);
    cs.renderSize[0] = ts.w;
    cs.renderSize[1] = ts.h;
    cs.inverseRenderSize[0] = 1.f / float(ts.w);
    cs.inverseRenderSize[1] = 1.f / float(ts.h);
    cs.normalsUnpackMul = 1.f;
    cs.normalsUnpackAdd = 0.f;
    cs.roughnessChannel = 0;
    cs.isRoughnessPerceptual = 1;
    cs.iblFactor = 0.f;
    cs.temporalStabilityFactor = prm("temporal_stability");
    cs.depthBufferThickness = thickness(prm("thickness"), engine);
    cs.roughnessThreshold = prm("roughness_threshold");
    cs.varianceThreshold = 0.f;  // SDK sample defaults below
    cs.frameIndex = f;
    cs.maxTraversalIntersections = maxSteps(int(prm("quality") + 0.5f), fh);
    cs.minTraversalOccupancy = 4;
    cs.mostDetailedMip = 0;
    cs.samplesPerQuad = 1;
    cs.temporalVarianceGuidedTracingEnabled = 1;
    CbDenoiser cd{};
    std::memcpy(cd.invProjection, IP.data(), 64);
    std::memcpy(cd.invView, Id.data(), 64);
    std::memcpy(cd.prevViewProjection, P.data(), 64);
    cd.renderSize[0] = ts.w;
    cd.renderSize[1] = ts.h;
    cd.inverseRenderSize[0] = cs.inverseRenderSize[0];
    cd.inverseRenderSize[1] = cs.inverseRenderSize[1];
    cd.motionVectorScale[0] = cd.motionVectorScale[1] = 1.f;  // ssr_prep writes uv motion
    cd.normalsUnpackMul = 1.f;
    cd.normalsUnpackAdd = 0.f;
    cd.isRoughnessPerceptual = 1;
    cd.temporalStabilityFactor = cs.temporalStabilityFactor;
    cd.roughnessThreshold = cs.roughnessThreshold;
    auto* base = static_cast<uint8_t*>(ubo_->mapped);
    std::memcpy(base + cbOff, &cs, sizeof cs);
    std::memcpy(base + dnOff, &cd, sizeof cd);

    SsrPush pc{};
    pc.full[0] = float(fw);
    pc.full[1] = float(fh);
    pc.invFull[0] = 1.f / pc.full[0];
    pc.invFull[1] = 1.f / pc.full[1];
    pc.size[0] = float(ts.w);
    pc.size[1] = float(ts.h);
    pc.invSize[0] = 1.f / pc.size[0];
    pc.invSize[1] = 1.f / pc.size[1];
    pc.tx = cam.tx;
    pc.ty = cam.ty;
    pc.ca = cam.a;
    pc.cb = cam.b;
    pc.frame = uint32_t(ctx.frameIndex);
    pc.flags = (depthConf ? kFDepthConf : 0u) | (respectHud ? kFHud : 0u) | (motion ? kFMotion : 0u) |
               (normalsP ? kFNormals : 0u) | (materialP ? kFMaterial : 0u) |
               (ctx.workingSpace == WorkingSpace::LinearScRGB ? kFHdr : 0u) | (engine ? kFEngine : 0u) |
               (guardOn(int(std::lround(prm("edge_guard"))), engine) ? kFGuard : 0u);

    // ---- descriptors ----------------------------------------------------------------------
    const ImageRef* dummy = pool_->dummy(ctx);
    auto v = [&](const ImageRef* r) { return r ? r->view : dummy->view; };
    const Res ubo{3000, VK_NULL_HANDLE, ubo_, cbOff, sizeof(CbSssr)};
    const Res dubo{3000, VK_NULL_HANDLE, ubo_, dnOff, sizeof(CbDenoiser)};
    std::array<VkImageView, kSpdSlots> spdViews;
    for (uint32_t k = 0; k < kSpdSlots; ++k) spdViews[k] = k < hz_.levels ? hz_.mip[k] : sink->view;
    write(kPrep, slot, {{0, depth->view}, {1, v(depthConf)}, {2, v(hud)}, {3, v(motion)}, {4, v(normalsP)},
                        {5, v(materialP)}, {10, ctx.color.view}, {11, dIn->view}, {12, normal[cur]->view},
                        {13, material->view}, {14, colorH->view}, {15, motionH->view}});
    write(kDepth, slot, {{0, dIn->view}, {2000, VK_NULL_HANDLE, atomic}, {2001, VK_NULL_HANDLE, nullptr, 0, 0, spdViews.data()}});
    write(kClassify, slot, {{0, normal[cur]->view}, {1, material->view}, {2, colorH->view}, {3, hz_.all},
                            {4, var[pp.varHist]->view}, {2000, rad[pp.raw]->view}, {2001, VK_NULL_HANDLE, rayList},
                            {2002, VK_NULL_HANDLE, tileList}, {2003, VK_NULL_HANDLE, counter},
                            {2004, rough[cur]->view}, ubo});
    write(kNoise, slot, {{0, sobol->view}, {1, scramble->view}, {2000, blue->view}, ubo});
    write(kArgs, slot, {{2000, VK_NULL_HANDLE, counter}, {2001, VK_NULL_HANDLE, args}});
    write(kIntersect, slot, {{0, colorH->view}, {1, normal[cur]->view}, {2, material->view}, {3, hz_.all},
                             {4, rough[cur]->view}, {5, blue->view}, {2000, rad[pp.raw]->view},
                             {2001, VK_NULL_HANDLE, rayList}, {2002, VK_NULL_HANDLE, counter}, ubo});
    write(kReproject, slot, {{2, hz_.all}, {3, motionH->view}, {4, normal[cur]->view}, {7, rad[pp.raw]->view},
                             {8, rad[pp.history]->view}, {9, var[pp.varHist]->view}, {10, cnt[pp.countRead]->view},
                             {12, rough[cur]->view}, {13, depthHist->view}, {14, normal[prev]->view},
                             {15, rough[prev]->view}, {1000}, {2001, var[pp.varRepro]->view},
                             {2002, cnt[pp.countWrite]->view}, {2003, avg[pp.avgWrite]->view},
                             {2005, VK_NULL_HANDLE, tileList}, {2009, reproj->view}, dubo});
    write(kPrefilter, slot, {{2, hz_.all}, {4, normal[cur]->view}, {7, rad[pp.raw]->view}, {9, var[pp.varRepro]->view},
                             {11, avg[pp.avgRead]->view}, {12, rough[cur]->view}, {1000},
                             {2000, rad[pp.history]->view}, {2001, var[pp.varHist]->view},
                             {2005, VK_NULL_HANDLE, tileList}, dubo});
    write(kResolve, slot, {{7, rad[pp.history]->view}, {8, rad[pp.history]->view}, {9, var[pp.varHist]->view},
                           {10, cnt[pp.countRead]->view}, {11, avg[pp.avgRead]->view}, {12, rough[cur]->view},
                           {16, reproj->view}, {1000}, {2000, rad[pp.raw]->view}, {2001, var[pp.varRepro]->view},
                           {2005, VK_NULL_HANDLE, tileList}, dubo});
    write(kApply, slot, {{0, rad[pp.raw]->view}, {1, normal[cur]->view}, {2, material->view}, {3, dIn->view},
                         {4, depth->view}, {5, v(hud)}, {6, colorH->view}, {10, ctx.color.view}});

    // ---- dispatch -------------------------------------------------------------------------
    const int dbg = int(prm("debug") + 0.5f);
    const float normalPxV = normalPx(prm("normal_px"), engine);
    SsrPush prep = pc;
    prep.p[0] = prm("strength");
    prep.p[1] = prm("floor");
    prep.p[2] = prm("walls");
    prep.p[3] = prm("roughness_bias");
    prep.p[4] = normalPxV;
    prep.p[5] = prm("sky_cutoff");
    prep.p[6] = engine ? 0.f : prm("confidence");
    prep.p[7] = ts.w < fw ? 2.f : 1.f;
    prep.p[8] = prm("planar_tolerance");
    prep.p[9] = prm("max_depth");
    prep.p[10] = prm("roughness_min");
    prep.p[11] = prm("roughness_max");
    prep.p[12] = far;
    barrier(cmd);
    bind(cmd, kPrep, slot, &prep);
    vk_->CmdDispatch(cmd, groups(ts.w, 8), groups(ts.h, 8), 1);
    barrier(cmd);
    bind(cmd, kDepth, slot);
    vk_->CmdDispatch(cmd, groups(ts.w, 64), groups(ts.h, 64), 1);
    bind(cmd, kNoise, slot);  // independent of the hierarchy
    vk_->CmdDispatch(cmd, 128 / 8, 128 / 8, 1);
    barrier(cmd);
    bind(cmd, kClassify, slot);
    vk_->CmdDispatch(cmd, groups(ts.w, 8), groups(ts.h, 8), 1);
    barrier(cmd);
    bind(cmd, kArgs, slot);
    vk_->CmdDispatch(cmd, 1, 1, 1);
    barrier(cmd, true);
    bind(cmd, kIntersect, slot);
    vk_->CmdDispatchIndirect(cmd, args->buffer, 0);
    barrier(cmd);
    if (dbg != 7) {
        bind(cmd, kReproject, slot);
        vk_->CmdDispatchIndirect(cmd, args->buffer, 12);
        barrier(cmd);
        bind(cmd, kPrefilter, slot);
        vk_->CmdDispatchIndirect(cmd, args->buffer, 12);
        barrier(cmd);
        bind(cmd, kResolve, slot);
        vk_->CmdDispatchIndirect(cmd, args->buffer, 12);
        barrier(cmd);
    }
    // depth history for the next frame's reproject (the SDK copies it the same way)
    VkImageCopy cp{};
    cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cp.extent = {ts.w, ts.h, 1};
    vk_->CmdCopyImage(cmd, hz_.image, G, depthHist->image, G, 1, &cp);

    SsrPush ap = pc;
    ap.p[0] = prm("f0");
    ap.p[1] = prm("blend");
    ap.p[2] = float(dbg);
    ap.p[3] = respectHud ? 1.f : 0.f;
    ap.p[4] = prm("sky_cutoff");
    bind(cmd, kApply, slot, &ap);
    vk_->CmdDispatch(cmd, groups(fw, 8), groups(fh, 8), 1);
    barrier(cmd);
}

const bool kRegistered = [] {
    registerEffect("refrakt_ssr", [] { return std::make_unique<SsrEffect>(); });
    return true;
}();

}  // namespace
}  // namespace refrakt::ss::ssr
