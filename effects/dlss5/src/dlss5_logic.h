// SPDX-License-Identifier: MIT-0
// Pure logic of the `dlss5` effect (no Vulkan, no I/O): parameters, the
// settings written to the helper, and the frame bookkeeping of the async
// exchange. Unit tested in effects/dlss5/tests.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace refrakt::dlss5 {

// Model settings sent to the helper. `style` is the DLSS5 preset:
// 0 Native, 1 Natural, 2 Cinematic.
struct ModelSettings {
    uint32_t style = 2;
    uint32_t passes = 1;  // 1..5
    float intensity = 1.f, tone = 1.f, structure = 1.f, skin = -1.f, sharpness = 0.f;
    uint32_t motion = 1;         // helper's synthetic (optical-flow) motion vectors
    uint32_t motionQuality = 1;  // 0 fast, 1 balanced, 2 quality

    bool operator==(const ModelSettings&) const = default;
    // Fields the helper latches when it builds its model features: changing
    // one of them needs a feature rebuild (tuning sequence bump).
    bool sameLatched(const ModelSettings& o) const
    {
        return style == o.style && intensity == o.intensity && tone == o.tone &&
               structure == o.structure && skin == o.skin;
    }
};

// refrakt-side composition settings.
struct ComposeSettings {
    float mix = 1.f;         // 0 = no edit, 1 = full edit
    float ghostGuard = 0.5f; // neighbourhood slack; >= kGuardOff disables the guard
    uint32_t sendEvery = 1;  // send one frame out of N (1 = as fast as the helper answers)
    uint32_t maxAgeMs = 500; // an edit computed from a frame older than this is not shown
    static constexpr float kGuardOff = 4.f;
};

// Which NGX helper serves the model (docs/ngx-helper.md).
enum class HelperChoice : uint32_t { Auto = 0, Refrakt = 1, External = 2 };
// Backend `auto` resolves to. refrakt's own helper (refrakt-ngx-helper) is
// preferred once it can run DLSSNR; until then (refraktHelperUsable = false)
// auto keeps the external dlssnr-helper.
HelperChoice resolveHelper(HelperChoice want, bool refraktHelperUsable);
const char* helperName(HelperChoice h);

struct Params {
    ModelSettings model;
    ComposeSettings compose;
    HelperChoice helper = HelperChoice::Auto;
};

// Apply one `[effect.dlss5]` key. Returns true if the key was known.
// Values are clamped to the documented ranges.
bool applyParam(Params& p, std::string_view name, float v);

// Names of the presets (style 0..2).
const char* styleName(uint32_t style);

// Bookkeeping for the host-visible upload ring. A slot written by the worker
// thread must not be in use by the GPU: the chain guarantees that at most
// `framesInFlight` older submissions may still execute when frame F is
// recorded, so a slot last used at frame U is free at F when U + fif < F.
class SlotRing {
public:
    explicit SlotRing(uint32_t count = 0) { reset(count); }
    void reset(uint32_t count);
    uint32_t size() const { return uint32_t(lastUse_.size()); }
    // Free slot for a new answer at frame `now` (never `exclude`), or -1.
    int pick(uint64_t now, uint32_t framesInFlight, int exclude) const;
    void markUsed(int slot, uint64_t frame);
    // A slot handed to the worker counts as busy until markUsed/release.
    void markBusy(int slot);
    void release(int slot);

private:
    std::vector<int64_t> lastUse_;  // -1 never used
    std::vector<bool> busy_;
};

// Frame pairing of helper answers (docs/dlss5.md "Frame pairing").
//
// The helper answers asynchronously, so its answer always belongs to an OLDER
// frame W than the frame N being composited. Every answer therefore carries
// the frame id of the proxy it was computed from, and:
//  - only an answer to the proxy this instance submitted last is accepted
//    (anything else, e.g. an answer to a proxy packed before a reset, is
//    dropped);
//  - the edit of frame W is composited onto frame N only while N - W is young
//    (maxAgeMs since W was packed); older: pass-through;
//  - per pixel, the compose shader applies the edit only where frame N still
//    shows what frame W showed (the GPU then reports how many edited pixels it
//    had to block as stale);
//  - a scene cut or a resize resets: the held edit is dropped and answers to
//    proxies packed before the reset are refused, so nothing of the old scene
//    is composited again;
//  - a big camera jump (most edited pixels stale) drops the held edit; the
//    answer in flight is still taken (the per-pixel gate judges it).
class EditPairing {
public:
    enum class Skip : uint8_t { None, NoAnswer, Stale, Reset, Count };
    struct Decision {
        bool apply = false;
        uint64_t editFrame = 0;  // frame the composited edit was computed from
        uint64_t age = 0;        // frames between it and the current frame
        Skip why = Skip::NoAnswer;
    };
    struct Stats {  // window since the last takeStats()
        uint32_t submitted = 0, answered = 0, refused = 0, composited = 0, resets = 0, jumps = 0;
        uint32_t skipped[size_t(Skip::Count)] = {};
        uint64_t ageSum = 0, ageMax = 0;         // frames, over composited frames
        double latencyMsSum = 0, latencyMsMax = 0;  // pack -> answer, over answered
        uint64_t latencyFramesSum = 0;
        uint64_t editedPx = 0, stalePx = 0;     // GPU feedback
    };

    // A proxy of `frame` was packed at `nowMs` (the new outstanding request).
    void submitted(uint64_t frame, uint64_t nowMs);
    // The answer to the proxy of `proxyFrame` came back while `frame` is being
    // recorded. Returns true if it is now the held edit; false if refused (not
    // our outstanding request, failed, or packed before the last reset).
    bool returned(uint64_t proxyFrame, bool ok, uint64_t frame, uint64_t nowMs);
    // What to composite onto `frame` at `nowMs`.
    Decision decide(uint64_t frame, uint64_t nowMs, uint32_t maxAgeMs);
    // Drop the held edit and refuse answers to proxies packed up to `frame`.
    void reset(uint64_t frame);
    // GPU feedback for a composited frame that used the edit of `editFrame`:
    // `edited` pixels carried an edit, `stale` of them were blocked because the
    // content moved. Returns true (and drops the held edit) on a camera jump:
    // more than `jumpShare` of the edited pixels stale while it is still held.
    bool feedback(uint64_t editFrame, uint64_t frame, uint64_t edited, uint64_t stale, float jumpShare = 0.5f);

    bool holding() const { return held_; }
    uint64_t heldFrame() const { return heldFrame_; }
    Stats takeStats()
    {
        Stats s = stats_;
        stats_ = Stats{};
        return s;
    }
    const Stats& stats() const { return stats_; }

private:
    bool pending_ = false, held_ = false;
    uint64_t pendingFrame_ = 0, pendingMs_ = 0;
    uint64_t heldFrame_ = 0, heldMs_ = 0;  // heldMs_ = when its proxy was packed
    bool haveReset_ = false, afterReset_ = false;
    uint64_t resetFrame_ = 0;
    Stats stats_;
};

const char* skipName(EditPairing::Skip s);

// True when a readback recorded at frame `recorded` is complete and visible to
// the host while frame `now` is being recorded.
inline bool readbackDone(uint64_t recorded, uint64_t now, uint32_t framesInFlight)
{
    return now > recorded + framesInFlight;
}

}  // namespace refrakt::dlss5
