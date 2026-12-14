// SPDX-License-Identifier: MIT-0
// Effect interface, effect registry, effects.json parsing and GenericComputeEffect.
#pragma once

#include <refrakt/frame.h>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace refrakt {

struct ParamDesc {
    std::string name;
    enum Type { Float, Int, Bool, Color } type = Float;
    float def = 0, min = 0, max = 1;
    std::string label;
};

struct EffectInfo {
    std::string name;
    Stage stage = Stage::FinalLook;
    std::vector<std::string> needs;          // "depth","motion","hud_mask","scene_cut","history"
    // Providers requested only while a parameter is on (effects.json
    // "optionalNeeds": {"hud_mask": "respect_hud"}; empty param = always).
    // Never flagged or warned about when unavailable: the shader sees the
    // 1x1 black dummy instead.
    std::vector<std::pair<std::string, std::string>> optionalNeeds;
    std::vector<std::string> before, after;  // other effect names (ordering hints)
    float resolutionScale = 1.0f;
    // Frame-time governor hints (core/governor): minScale < 1 lets the governor
    // run the effect at lower resolution down to resolutionScale * minScale
    // (only effects that implement setScaleFactor); importance orders what is
    // switched off first when over budget (lower first; >= 100 never dropped).
    float minScale = 1.0f;
    int importance = 50;
    std::vector<ParamDesc> params;
};

class Effect {  // one instance per swapchain
public:
    virtual ~Effect() = default;
    virtual const EffectInfo& info() const = 0;
    virtual bool init(FrameContext&) = 0;  // create pipelines; false = disabled
    virtual void setParam(std::string_view, float) = 0;
    virtual void record(FrameContext&) = 0;  // record dispatches that modify ctx.color
    virtual void resize(VkExtent2D) {}
    // Governor multiplier on top of the effect's own resolution scale
    // (1 = untouched). Returns false if the effect cannot run at a lower resolution.
    virtual bool setScaleFactor(float) { return false; }
    // Asynchronous build: false while the effect still compiles shaders /
    // creates pipelines on a worker thread (ReShade .fx effects; CRCGI takes
    // 20-80 s the first time). The chain keeps presenting with the previous
    // chain until every effect of a new chain is ready, then swaps (Chain).
    // Called once per frame on the present thread; may finish the build.
    virtual bool ready() { return true; }
    // Live status lines for stats.json "warnings" (and so the panel) while the
    // effect is in the running chain, e.g. "DLSS5: starting helper…". Called
    // about once a second from the stats writer; must be cheap and thread-safe.
    virtual std::vector<std::string> statusWarnings() const { return {}; }
};

// $REFRAKT_SYNC_BUILD=1: build effects synchronously in the present path (the
// old behaviour; offline tools that must not see pass-through frames).
bool syncBuildRequested();

using EffectFactory = std::function<std::unique_ptr<Effect>()>;

// Registry. Safe to call at static-init time. Re-registering a name replaces the
// factory but keeps the original registry position.
void registerEffect(std::string name, EffectFactory factory);
std::unique_ptr<Effect> createEffect(std::string_view name);
bool hasEffect(std::string_view name);
// Registration order (used to break ordering ties). SIZE_MAX if unknown.
size_t effectRank(std::string_view name);
std::vector<std::string> registeredEffects();

// ---- effects.json --------------------------------------------------------
struct GenericEffectDesc {
    EffectInfo info;
    std::string shader;                  // as written in effects.json, e.g. "sharpen.comp"
    std::array<uint32_t, 2> workgroup{8, 8};
    // Binding 6 (uInput) gets a copy of ctx.color taken right before the dispatch
    // (for effects that read neighbours of the pixel they write); dummy otherwise.
    bool inputCopy = false;
    // Image bound to bindings 2..5 (uDepth, uMotion, uHudMask, uSource): provider
    // image names, overridable in effects.json with "bindings": {"uMotion": "motion.2"}.
    std::array<std::string, 4> sources{"depth", "motion", "hud_mask", "source"};
    // Guided upsample when running below full resolution: 0 delta (add the
    // low-res change), 1 ratio (scale by the low-res luminance ratio), 2 replace.
    int upsampleMode = 0;
    // "native": true = metadata only for a C++ effect (taa, bloom, ...) that
    // registers itself; no shader, never registered as a generic effect.
    bool native = false;
};

// Parse effects.json text: either a top-level array of entries or an object with
// an "effects" array. Invalid entries are skipped with a message in `errors`.
std::vector<GenericEffectDesc> parseEffectsJson(std::string_view text,
                                                std::vector<std::string>* errors = nullptr);

// Locate the SPIR-V for `shader` in `dir`: tries <shader>.spv, <stem>.spv, <shader>.
std::optional<std::string> findSpirv(const std::string& dir, const std::string& shader);
std::optional<std::vector<uint32_t>> readSpirvFile(const std::string& path);

// Default effect directories, in priority order:
//   $REFRAKT_EFFECTS_DIR, $XDG_DATA_HOME/refrakt/effects (~/.local/share/...),
//   <install prefix>/share/refrakt/effects (REFRAKT_DATADIR compile define),
//   /usr/share/refrakt/effects.
std::vector<std::string> defaultEffectDirs();

// Read <dir>/effects.json and register a GenericComputeEffect factory for each
// entry whose SPIR-V exists. Returns the number registered.
int registerGenericEffects(const std::string& dir);
// registerGenericEffects() for every default dir (first dir wins on duplicates).
int registerGenericEffectsFromDefaultDirs();

// Parameters a shader-only effect can have (push constants p[0..15]; GLSL
// refrakt_common.glsl declares the same array).
constexpr size_t kMaxGenericParams = 16;

// Push-constant block of the generic compute shader interface (88 bytes).
struct GenericPushConstants {
    float size[2];
    float invSize[2];
    float time;
    uint32_t frame;
    float p[16];  // kMaxGenericParams
};
static_assert(sizeof(GenericPushConstants) == 88);

// Runs a shader-only effect: binds the standard set (see contracts.md), pushes
// constants, dispatches ceil(extent / workgroup). Descriptor sets are a ring of
// frameRingSize(ctx) per effect instance (sized at init).
class GenericComputeEffect final : public Effect {
public:
    static constexpr uint32_t kFramesInFlight = 8;  // default ring size if unknown

    GenericComputeEffect(GenericEffectDesc desc, std::string spirvPath);
    ~GenericComputeEffect() override;

    const EffectInfo& info() const override { return desc_.info; }
    bool init(FrameContext&) override;
    void setParam(std::string_view, float) override;
    void record(FrameContext&) override;
    bool setScaleFactor(float f) override;

    float param(size_t i) const { return i < kMaxGenericParams ? params_[i] : 0.f; }
    // Effective resolution scale (effects.json/ini resolution_scale * governor).
    float effectiveScale() const;

private:
    void destroy();
    void dispatch(FrameContext& ctx, VkDescriptorSet set);
    void recordLowRes(FrameContext& ctx, float scale);

    GenericEffectDesc desc_;
    std::string spirvPath_;
    float params_[kMaxGenericParams] = {};
    VkDevice device_ = VK_NULL_HANDLE;
    const DeviceDispatch* vk_ = nullptr;
    VkPipeline pipeline_ = VK_NULL_HANDLE;   // owned by ShaderCache
    VkPipelineLayout layout_ = VK_NULL_HANDLE;  // owned by ShaderCache
    VkDescriptorPool descPool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> sets_;
    std::vector<VkDescriptorSet> upSets_;  // guided upsample pass
    VkPipeline upPipeline_ = VK_NULL_HANDLE;  // owned by ShaderCache
    float baseScale_ = 1.0f;
    float factor_ = 1.0f;
};

}  // namespace refrakt
