// SPDX-License-Identifier: MIT-0
// Chain ordering (auto order + validation) and the per-swapchain Chain runner.
#pragma once

#include <refrakt/config.h>
#include <refrakt/effect.h>
#include <refrakt/fps_target.h>
#include <refrakt/governor.h>

#include <atomic>
#include <chrono>
#include <deque>
#include <map>
#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <thread>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace refrakt {

// ---- pure ordering logic (no GPU) ---------------------------------------

struct OrderResult {
    std::vector<size_t> order;           // indices into the input list
    std::vector<bool> flagged;           // per input index: needs an unavailable provider
    std::vector<std::string> warnings;
};

using ProviderAvailable = std::function<bool(std::string_view)>;

// Auto order (contracts.md):
//  1. sort by Stage; 2. per stage Kahn topological sort on before/after (edges only
//  between effects present), ties broken by `rank` (registry order; then name);
//  3. "split_view" always last; unavailable needs -> kept, flagged, warned;
//  4. cycles -> warning, that stage falls back to rank order.
// Result is independent of input order. `rank[i]` belongs to infos[i]; if `rank`
// is empty, effectRank(name) from the registry is used.
OrderResult autoOrder(const std::vector<const EffectInfo*>& infos,
                      const std::vector<size_t>& rank = {},
                      const ProviderAvailable& available = {});

// Warnings for a given (e.g. manual) order: stage inversions such as
// "sharpen before dlss5 (Neural)", violated before/after, split_view not last,
// unavailable needs, duplicates.
std::vector<std::string> validateOrder(const std::vector<const EffectInfo*>& ordered,
                                       const ProviderAvailable& available = {});

// ---- per-effect lower resolution (pure helpers, core/lowres.cpp) -------

inline constexpr float kMinResolutionScale = 0.125f;
// (0,1) -> clamped to [kMinResolutionScale, 1); anything else -> 1.
float clampResolutionScale(float scale);
bool wantsLowRes(float scale);
// ceil(full * scale) per axis, at least 1 (0 stays 0).
VkExtent2D lowResExtent(VkExtent2D full, float scale);

class LowResPass;  // core/lowres.h
class HdrPqPass;  // core/hdr_pass.h

// ---- GPU timing ----------------------------------------------------------

// Timestamp ring; results are read without waiting, a few frames late.
// A slot is only read once its frame is older than FrameContext::framesInFlight
// (the layer guarantees that submission has completed): before that its
// in-command-buffer reset may not have executed yet and the queries would still
// hold the values of the slot's previous frame (wrong frame, possibly another
// chain layout after a hot reload).
class GpuTimer {
public:
    static constexpr uint32_t kFrames = 16;  // > max frames in flight (8)
    static constexpr uint32_t kMaxPasses = 64;
    ~GpuTimer();
    bool init(FrameContext& ctx);
    void destroy();
    // Call at frame start (resets this frame's slots, collects old results).
    void beginFrame(FrameContext& ctx);
    // Mark pass i begin/end; pass names are fixed by the caller per frame.
    void mark(FrameContext& ctx, uint32_t slot);  // slot < 2*kMaxPasses
    void endFrame(uint32_t slotsUsed, std::vector<std::string> names);
    // Latest resolved timings: (name, ms) for each pass; first = "total".
    const std::vector<std::pair<std::string, double>>& results() const { return results_; }
    // Incremented whenever results() gets a newly resolved frame.
    uint64_t serial() const { return serial_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    const DeviceDispatch* vk_ = nullptr;
    VkQueryPool pool_ = VK_NULL_HANDLE;
    double periodNs_ = 0;
    uint32_t cur_ = 0;
    uint64_t curFrame_ = 0;
    struct FrameSlot {
        bool pending = false;
        uint64_t frame = 0;  // FrameContext::frameIndex that recorded the slot
        uint32_t used = 0;
        std::vector<std::string> names;
    } frames_[kFrames];
    std::vector<std::pair<std::string, double>> results_;
    static constexpr size_t kWindow = 61;  // frames per median (~1 s at 60 Hz)
    std::map<std::string, std::deque<double>> window_;
    uint64_t serial_ = 0;
};

// Optional providers of `inf` whose gate parameter is on in `cfg` (or by default).
std::set<std::string> activeOptionalNeeds(const Config& cfg, const EffectInfo& inf);

// Suffix of the stats.json warning for a depth effect skipped for lack of depth
// (": skipped, ..."). engineDepth: the "depth" provider is engine-backed (injector).
std::string noDepthReason(bool engineDepth, bool aiDepthOn, bool providerUnavailable);

// ---- Chain ---------------------------------------------------------------

class Chain {
public:
    Chain() = default;
    ~Chain();
    Chain(const Chain&) = delete;
    Chain& operator=(const Chain&) = delete;

    // Apply a (re)loaded config. Parameter changes are applied immediately.
    // Effect list changes are built in the background (async build): effects
    // are created on a worker thread (ReShade .fx front-end compile), then
    // initialised on the present thread (.fx effects start their own pipeline
    // build thread); the previous chain keeps running, or frames pass through
    // when there is none, until every new effect is ready(); then the chain
    // swaps in one frame. $REFRAKT_SYNC_BUILD=1 restores the blocking build.
    void configure(const Config& cfg);
    bool enabled() const { return cfg_.enabled && !cfg_.chain.empty(); }

    // Whole per-frame path. On entry ctx.color is the presented image in
    // ctx.color.layout (any format; needs TRANSFER_SRC|DST usage unless it is already
    // RGBA16F with STORAGE). Copies it into an RGBA16F working image, publishes
    // "source" if needed, records providers, effects (with barriers and
    // timestamps), copies back and restores ctx.color.layout. Returns false (and
    // records nothing) when disabled/empty.
    bool recordFrame(FrameContext& ctx);

    void resize(VkExtent2D extent);

    // Diagnostics for stats.json / CLI.
    std::vector<std::string> activeNames() const;
    const std::vector<std::string>& warnings() const { return warnings_; }
    // warnings() plus what happens right now: effects still building or skipped
    // (no depth, init failed), a build that keeps frames passing through, a
    // configured chain of which nothing runs. stats.json/the panel show these:
    // an effect missing from the running chain is never silent.
    std::vector<std::string> statusWarnings() const;
    const GpuTimer& timer() const { return timer_; }
    // Frame-time governor status for stats.json ("" when the governor is off).
    std::string governorJson() const;
    const Governor& governor() const { return governor_; }
    // Frame-rate target ([general] fps_target) status for stats.json ("" when off).
    std::string fpsTargetJson() const;
    const FpsController& fpsTarget() const { return fps_; }

    // Rebuild now, synchronously: creates, initialises and waits until every
    // effect is ready (normally done in the background by recordFrame).
    // Exposed for tests/tools.
    void rebuild(FrameContext& ctx);
    // A new chain is being built in the background (the old one still runs).
    bool building() const { return creating_ || !pending_.empty(); }

private:
    struct Slot {
        std::unique_ptr<Effect> effect;
        bool flagged = false;
        bool ok = false;
        std::set<std::string> optional;   // optional providers requested at the last rebuild
        std::shared_ptr<LowResPass> low;  // resolutionScale < 1: down -> effect -> guided up
        bool needsDepth = false;          // skipped (logged) while no depth image is available
        bool skippedNoDepth = false;      // the skip was logged
        uint32_t noDepthFrames = 0;       // consecutive frames without depth
        bool needsMotion = false;         // skipped while [motion] enabled = false
        bool building = false;            // swapped in before ready(): skipped until it is
    };
    // Effects created by the worker thread for one chain configuration.
    struct Creation {
        std::vector<std::string> names;
        std::vector<std::unique_ptr<Effect>> created;
        std::vector<std::string> warnings;
        std::atomic<bool> done{false};
    };
    static void createEffects(Creation& c);
    void startRebuild();
    // Creation finished: order + init on the present thread -> pending_.
    void initPending(FrameContext& ctx, Creation& c);
    // Every pending effect ready -> swap pending_ in; returns true if swapped.
    bool trySwap(FrameContext& ctx);
    void joinCreator();
    std::set<std::string> neededProviders(const std::vector<Slot>& slots) const;
    void applyParams(std::vector<Slot>& slots);
    void applyParams();
    void applyGovernor();  // push governor x fps-target scale factors and quality caps into the effects
    void buildQualitySteps();
    void updateQualitySteps(const FrameContext& ctx);  // estimates + availability from the GPU timer
    float fpsScale(const std::string& effect) const;   // deepest engaged Scale step, 1 = none
    float userParam(const Effect& e, const std::string& param) const;
    void destroyRetired(uint64_t frameIndex, bool all);

    Config cfg_;
    bool dirty_ = true;
    std::shared_ptr<HdrPqPass> pq_;  // CoreDirect HDR10: PQ <-> scRGB on the work images
    bool pqTried_ = false;
    std::vector<Slot> slots_;
    std::vector<std::string> warnings_;
    std::vector<std::string> frameWarnings_;  // skips of the last recorded frame
    // Async rebuild state (present thread only, except creation_ contents).
    std::unique_ptr<Creation> creation_;
    std::thread creator_;
    bool creating_ = false;
    // A finished creation waits for trySwap, even when none of its effects exist
    // (then the swap installs the empty chain and logs the "unknown effect" warnings).
    bool swapDue_ = false;
    std::vector<Slot> pending_;
    std::vector<std::string> pendingWarnings_;
    std::chrono::steady_clock::time_point buildStart_{};
    uint64_t lastWaitLog_ = 0;  // seconds into the build when we last logged
    std::vector<std::pair<uint64_t, std::vector<Slot>>> retired_;
    GpuTimer timer_;
    bool timerInit_ = false;
    VkExtent2D extent_{0, 0};
    uint64_t prevInputFrame_ = UINT64_MAX - 1;
    Governor governor_;
    uint64_t governorSerial_ = 0;
    FpsController fps_;
    uint64_t fpsSerial_ = 0;
    std::set<std::string> qualityCapped_;  // "effect\nparam" currently capped by the fps target
};

}  // namespace refrakt
