// SPDX-License-Identifier: MIT-0
// Provider interface, provider registry and ProviderSet.
#pragma once

#include <refrakt/frame.h>

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace refrakt {

class Provider {  // computed once per frame before effects
public:
    virtual ~Provider() = default;
    virtual std::string_view name() const = 0;  // "motion", "depth", "hud_mask", "scene_cut"
    virtual bool init(FrameContext&) = 0;
    virtual void record(FrameContext&) = 0;
    virtual const ImageRef* output() const = 0;
    virtual const ImageRef* output2() const { return nullptr; }
    virtual float scalar() const { return 0; }
};

// "motion" providers report their source in scalar() (docs/contracts.md), so
// consumers can pick a profile: exact engine motion vs estimated optical flow.
enum MotionSource : int {
    kMotionUnknown = 0,
    kMotionCompute = 1,        // compute block matching (estimated, coarse)
    kMotionNvofLate = 2,       // NVOF, one frame late
    kMotionNvofSameFrame = 3,  // NVOF of this frame
    kMotionEngine = 4,         // engine camera reprojection (exact on static pixels)
};
inline MotionSource motionSourceOf(const Provider* motion) {
    const int v = motion ? int(motion->scalar() + 0.5f) : 0;
    return v >= kMotionCompute && v <= kMotionEngine ? MotionSource(v) : kMotionUnknown;
}

// "depth" providers report their source in scalar() too (docs/contracts.md):
// post mode has only the model; the injector wraps it so engine depth wins and
// the model is a labelled fallback (raw, or mapped to the engine scale).
enum DepthSource : int {
    kDepthNone = 0,               // no depth this frame
    kDepthModel = 1,              // AI model (estimated, affine inverse depth)
    kDepthEngine = 2,             // the game's own depth buffer (injector)
    kDepthModelCalibrated = 3,    // AI model mapped to the engine scale (engine depth missing)
};
// A depth provider with an image but scalar() 0 (the plain model provider) is kDepthModel.
DepthSource depthSourceOf(const Provider* depth);
// Stable names for stats.json "depth_source" / "motion_source" (panel, CLI):
// depth "none" | "model" | "engine" | "model-calibrated"; motion "none" | "compute" |
// "nvof" | "nvof-same-frame" | "engine" ("unknown" for a live provider without a source).
const char* depthSourceName(DepthSource s);
const char* motionSourceName(MotionSource s, bool live);

using ProviderFactory = std::function<std::unique_ptr<Provider>()>;

void registerProvider(std::string name, ProviderFactory factory);
std::unique_ptr<Provider> createProvider(std::string_view name);
// The factory registered under `name` (empty if none), e.g. to wrap it.
ProviderFactory providerFactory(std::string_view name);
bool hasProvider(std::string_view name);
std::vector<std::string> registeredProviders();
// Providers fed by the game engine (injector mode: "depth", and "motion" when
// engine-reproject is on). The panel's "estimated" switches ([depth] enabled /
// [motion] enabled) never remove an engine-backed provider: they only gate the
// estimated part inside it (the model / optical-flow fallback).
void setEngineBacked(std::string_view name, bool on);
bool engineBacked(std::string_view name);

// Names that are always satisfied without a registered provider:
//   "history" (ctx.colorPrev), "source" (unmodified input, made by the chain).
bool isBuiltinNeed(std::string_view name);

// Per-swapchain set of live providers.
class ProviderSet {
public:
    ProviderSet() = default;
    ~ProviderSet() = default;
    ProviderSet(const ProviderSet&) = delete;
    ProviderSet& operator=(const ProviderSet&) = delete;

    // Make sure exactly the registered providers in `needed` exist (creates
    // missing ones, keeps existing ones, drops unneeded ones). Unknown names are ignored.
    void require(const std::set<std::string>& needed);
    void add(std::unique_ptr<Provider> p);  // replaces one with the same name

    // init() every provider not yet initialised; failures are removed and logged.
    void init(FrameContext& ctx);
    // record() every live provider once per ctx.frameIndex (idempotent per frame).
    void record(FrameContext& ctx);
    // Same, but calls hook(name, true) before and hook(name, false) after each provider
    // (used for per-provider GPU timestamps).
    void record(FrameContext& ctx, const std::function<void(const std::string&, bool)>& hook);

    Provider* get(std::string_view name) const;
    // Image by name: provider output(), or an extra image set with setImage().
    // "<name>.2" returns output2(). nullptr if unavailable.
    const ImageRef* image(std::string_view name) const;
    float scalar(std::string_view name) const;
    bool available(std::string_view name) const;  // registered or live or builtin
    std::vector<std::string> live() const;

    // Extra per-frame images (e.g. "source"); cleared by clearImages().
    void setImage(std::string name, const ImageRef& ref);
    void clearImages();

private:
    struct Entry {
        std::unique_ptr<Provider> p;
        bool initialised = false;
    };
    std::map<std::string, Entry, std::less<>> providers_;
    std::map<std::string, ImageRef, std::less<>> images_;
    uint64_t lastRecorded_ = UINT64_MAX;
};

}  // namespace refrakt
