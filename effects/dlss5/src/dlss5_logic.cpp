// SPDX-License-Identifier: MIT-0
#include "dlss5_logic.h"

#include "nr_wire.h"

#include <algorithm>
#include <cmath>

namespace refrakt::dlss5 {

static uint32_t clampU(float v, uint32_t lo, uint32_t hi)
{
    if (!(v == v)) return lo;
    const long r = std::lround(v);
    return uint32_t(std::clamp<long>(r, long(lo), long(hi)));
}
static float clampF(float v, float lo, float hi)
{
    if (!(v == v)) return lo;
    return std::clamp(v, lo, hi);
}

bool applyParam(Params& p, std::string_view n, float v)
{
    auto& m = p.model;
    auto& c = p.compose;
    if (n == "style" || n == "preset") m.style = clampU(v, 0, 2);
    else if (n == "passes") m.passes = clampU(v, 1, 5);
    else if (n == "intensity") m.intensity = clampF(v, 0.f, 1.f);
    else if (n == "tone") m.tone = clampF(v, 0.f, 4.f);
    else if (n == "structure") m.structure = clampF(v, 0.f, 4.f);
    else if (n == "skin") m.skin = clampF(v, -1.f, 4.f);
    else if (n == "sharpness") m.sharpness = clampF(v, 0.f, 1.f);
    else if (n == "motion") m.motion = v >= 0.5f ? 1 : 0;
    else if (n == "motion_quality") m.motionQuality = clampU(v, 0, 2);
    else if (n == "mix") c.mix = clampF(v, 0.f, 1.f);
    else if (n == "ghost_guard") c.ghostGuard = clampF(v, 0.f, ComposeSettings::kGuardOff);
    else if (n == "send_every") c.sendEvery = clampU(v, 1, 8);
    else if (n == "max_age_ms") c.maxAgeMs = clampU(v, 20, 1000);
    else if (n == "helper") p.helper = static_cast<HelperChoice>(clampU(v, 0, 2));
    else return false;
    return true;
}

HelperChoice resolveHelper(HelperChoice want, bool refraktHelperUsable)
{
    if (want != HelperChoice::Auto) return want;
    return refraktHelperUsable ? HelperChoice::Refrakt : HelperChoice::External;
}

const char* helperName(HelperChoice h)
{
    switch (h) {
    case HelperChoice::Auto: return "auto";
    case HelperChoice::Refrakt: return "refrakt";
    case HelperChoice::External: return "external";
    }
    return "?";
}

const char* styleName(uint32_t s)
{
    switch (s) {
    case 0: return "Native";
    case 1: return "Natural";
    case 2: return "Cinematic";
    default: return "?";
    }
}

void SlotRing::reset(uint32_t count)
{
    lastUse_.assign(count, -1);
    busy_.assign(count, false);
}

int SlotRing::pick(uint64_t now, uint32_t fif, int exclude) const
{
    for (uint32_t i = 0; i < lastUse_.size(); ++i) {
        if (int(i) == exclude || busy_[i]) continue;
        if (lastUse_[i] < 0 || uint64_t(lastUse_[i]) + fif < now) return int(i);
    }
    return -1;
}

void SlotRing::markUsed(int s, uint64_t f)
{
    if (s < 0 || uint32_t(s) >= lastUse_.size()) return;
    lastUse_[size_t(s)] = int64_t(f);
    busy_[size_t(s)] = false;
}

void SlotRing::markBusy(int s)
{
    if (s >= 0 && uint32_t(s) < busy_.size()) busy_[size_t(s)] = true;
}

void SlotRing::release(int s)
{
    if (s >= 0 && uint32_t(s) < busy_.size()) busy_[size_t(s)] = false;
}

void EditPairing::submitted(uint64_t frame, uint64_t nowMs)
{
    pending_ = true;
    pendingFrame_ = frame;
    pendingMs_ = nowMs;
    ++stats_.submitted;
}

bool EditPairing::returned(uint64_t proxyFrame, bool ok, uint64_t frame, uint64_t nowMs)
{
    const bool ours = pending_ && proxyFrame == pendingFrame_;
    if (ours) pending_ = false;
    if (!ours || !ok || (haveReset_ && proxyFrame <= resetFrame_) || frame <= proxyFrame) {
        ++stats_.refused;
        return false;
    }
    const double ms = double(nowMs >= pendingMs_ ? nowMs - pendingMs_ : 0);
    ++stats_.answered;
    stats_.latencyMsSum += ms;
    stats_.latencyMsMax = std::max(stats_.latencyMsMax, ms);
    stats_.latencyFramesSum += frame - proxyFrame;
    held_ = true;
    afterReset_ = false;
    heldFrame_ = proxyFrame;
    heldMs_ = pendingMs_;
    return true;
}

EditPairing::Decision EditPairing::decide(uint64_t frame, uint64_t nowMs, uint32_t maxAgeMs)
{
    Decision d;
    if (!held_) {
        d.why = afterReset_ ? Skip::Reset : Skip::NoAnswer;
    } else if (frame <= heldFrame_ || nowMs - heldMs_ > maxAgeMs || nowMs < heldMs_) {
        d.why = Skip::Stale;
    } else {
        d.apply = true;
        d.why = Skip::None;
        d.editFrame = heldFrame_;
        d.age = frame - heldFrame_;
        ++stats_.composited;
        stats_.ageSum += d.age;
        stats_.ageMax = std::max(stats_.ageMax, d.age);
        return d;
    }
    ++stats_.skipped[size_t(d.why)];
    return d;
}

void EditPairing::reset(uint64_t frame)
{
    held_ = false;
    afterReset_ = true;
    haveReset_ = true;
    resetFrame_ = std::max(resetFrame_, frame);
    ++stats_.resets;
}

bool EditPairing::feedback(uint64_t editFrame, uint64_t frame, uint64_t edited, uint64_t stale, float jumpShare)
{
    stats_.editedPx += edited;
    stats_.stalePx += stale;
    if (!held_ || editFrame != heldFrame_ || edited == 0) return false;
    if (double(stale) <= double(jumpShare) * double(edited)) return false;
    // Soft reset: drop the held edit (mostly stale, the rest would be patchy),
    // but keep the answer in flight: the per-pixel gate decides on it, and in
    // a scene that stops moving it is exactly the right one.
    (void)frame;
    held_ = false;
    afterReset_ = true;
    ++stats_.jumps;
    return true;
}

const char* skipName(EditPairing::Skip s)
{
    switch (s) {
    case EditPairing::Skip::None: return "composited";
    case EditPairing::Skip::NoAnswer: return "no answer yet";
    case EditPairing::Skip::Stale: return "answer too old";
    case EditPairing::Skip::Reset: return "reset (cut, resize or camera jump), waiting for a new answer";
    default: return "?";
    }
}

namespace wire {
std::string channelPath(const char* refraktShm, const char* dlssnrShm, const char* dlssnrUid,
                        unsigned uid)
{
    if (refraktShm && *refraktShm) return refraktShm;
    if (dlssnrShm && *dlssnrShm) return dlssnrShm;
    if (dlssnrUid && *dlssnrUid) return std::string("/tmp/dlssnr-") + dlssnrUid + "/shm.bin";
    return "/tmp/dlssnr-" + std::to_string(uid) + "/shm.bin";
}
}  // namespace wire

}  // namespace refrakt::dlss5
