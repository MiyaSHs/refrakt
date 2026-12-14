// SPDX-License-Identifier: MIT-0
// Chain runner + GPU timer.
#include <refrakt/cnum.h>
#include "hdr_pass.h"
#include "lowres.h"

#include <refrakt/chain.h>
#include <refrakt/dispatch.h>
#include <refrakt/log.h>
#include <refrakt/provider.h>
#include <refrakt/resources.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <thread>

namespace refrakt {
namespace {

// Is the parameter gating an optional provider on? Config value, else the
// declared default; an empty gate means always.
bool gateOn(const Config& cfg, const EffectInfo& inf, const std::string& param)
{
    if (param.empty()) return true;
    if (auto it = cfg.effectParams.find(inf.name); it != cfg.effectParams.end())
        if (auto p = it->second.find(param); p != it->second.end()) return p->second != 0.f;
    for (const auto& d : inf.params)
        if (d.name == param) return d.def != 0.f;
    return false;
}

}  // namespace

std::set<std::string> activeOptionalNeeds(const Config& cfg, const EffectInfo& inf)
{
    std::set<std::string> r;
    for (const auto& [prov, gate] : inf.optionalNeeds)
        if (gateOn(cfg, inf, gate)) r.insert(prov);
    return r;
}

namespace {

constexpr VkFormat kWorkFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkImageSubresourceRange kColorRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

void imageBarrier(const FrameContext& ctx, VkImage img, VkImageLayout from, VkImageLayout to,
                  VkAccessFlags srcAccess, VkAccessFlags dstAccess, VkPipelineStageFlags srcStage,
                  VkPipelineStageFlags dstStage)
{
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = kColorRange;
    ctx.vk->CmdPipelineBarrier(ctx.cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

void computeBarrier(const FrameContext& ctx)
{
    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    m.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    ctx.vk->CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                               1, &m, 0, nullptr, 0, nullptr);
}

// Same-size copy; src in srcLayout (TRANSFER_SRC or GENERAL), dst in TRANSFER_DST.
void copyImage(const FrameContext& ctx, const ImageRef& src, const ImageRef& dst,
               VkImageLayout srcLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
{
    if (src.format == dst.format) {
        VkImageCopy c{};
        c.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.dstSubresource = c.srcSubresource;
        c.extent = {std::min(src.extent.width, dst.extent.width), std::min(src.extent.height, dst.extent.height), 1};
        ctx.vk->CmdCopyImage(ctx.cmd, src.image, srcLayout, dst.image,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
        return;
    }
    VkImageBlit b{};
    b.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    b.dstSubresource = b.srcSubresource;
    b.srcOffsets[1] = {static_cast<int32_t>(src.extent.width), static_cast<int32_t>(src.extent.height), 1};
    b.dstOffsets[1] = {static_cast<int32_t>(dst.extent.width), static_cast<int32_t>(dst.extent.height), 1};
    ctx.vk->CmdBlitImage(ctx.cmd, src.image, srcLayout, dst.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b, VK_FILTER_NEAREST);
}

}  // namespace

// ---- GpuTimer ------------------------------------------------------------------

GpuTimer::~GpuTimer() { destroy(); }

bool GpuTimer::init(FrameContext& ctx)
{
    destroy();
    device_ = ctx.device;
    vk_ = ctx.vk;
    if (!vk_->CreateQueryPool || !vk_->CmdWriteTimestamp || !vk_->GetQueryPoolResults) return false;
    VkPhysicalDeviceProperties props{};
    vk_->GetPhysicalDeviceProperties(ctx.phys, &props);
    periodNs_ = props.limits.timestampPeriod;
    if (periodNs_ <= 0) return false;
    VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = kFrames * 2 * kMaxPasses;
    if (vk_->CreateQueryPool(device_, &ci, nullptr, &pool_) != VK_SUCCESS) {
        pool_ = VK_NULL_HANDLE;
        return false;
    }
    for (auto& f : frames_) f = FrameSlot{};
    return true;
}

void GpuTimer::destroy()
{
    if (pool_ && vk_) vk_->DestroyQueryPool(device_, pool_, nullptr);
    pool_ = VK_NULL_HANDLE;
}

void GpuTimer::beginFrame(FrameContext& ctx)
{
    if (!pool_) return;
    // Collect finished frames (no waiting); keep the newest result. Only frames
    // at least `lag` old are read: their submission is known complete, so the
    // reset recorded with them has executed and availability is meaningful.
    const uint64_t lag = std::min<uint64_t>(frameRingSize(ctx), kFrames - 1);
    uint64_t ts[2 * kMaxPasses];
    for (;;) {
        FrameSlot* best = nullptr;
        uint32_t bestIdx = 0;
        for (uint32_t f = 0; f < kFrames; ++f) {
            auto& fs = frames_[f];
            if (!fs.pending || fs.used < 2 || fs.frame + lag > ctx.frameIndex) continue;
            if (!best || fs.frame < best->frame) best = &fs, bestIdx = f;
        }
        if (!best) break;
        auto& fs = *best;
        fs.pending = false;  // read once; a not-ready old slot is dropped
        VkResult r = vk_->GetQueryPoolResults(device_, pool_, bestIdx * 2 * kMaxPasses, fs.used, sizeof ts, ts,
                                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        if (r != VK_SUCCESS) continue;
        ++serial_;
        results_.clear();
        auto ms = [&](uint32_t a, uint32_t b) { return ts[b] >= ts[a] ? (ts[b] - ts[a]) * periodNs_ * 1e-6 : 0.0; };
        // Median of the last kWindow frames per pass: on a shared GPU (post
        // mode: gamescope's async compute queue is time-sliced with the game)
        // single frames put whole slices of the game's work on whichever pass
        // was running (user's 4K stats: color_grade 3.2 ms, sharpen 1-4 ms,
        // 0.2/0.5 ms intrinsic, 2026-12-10).
        auto median = [&](const std::string& n, double v) {
            auto& h = window_[n];
            h.push_back(v);
            if (h.size() > kWindow) h.pop_front();
            std::vector<double> s(h.begin(), h.end());
            std::nth_element(s.begin(), s.begin() + long(s.size() / 2), s.end());
            return s[s.size() / 2];
        };
        results_.emplace_back("total", median("total", ms(0, 1)));
        for (size_t i = 0; i < fs.names.size() && 2 + 2 * i + 1 < fs.used; ++i)
            results_.emplace_back(fs.names[i], median(fs.names[i], ms(2 + 2 * i, 3 + 2 * i)));
        if (window_.size() > 4 * kMaxPasses) window_.clear();  // names come and go with chain changes
    }
    cur_ = static_cast<uint32_t>(ctx.frameIndex % kFrames);
    curFrame_ = ctx.frameIndex;
    frames_[cur_] = FrameSlot{};
    vk_->CmdResetQueryPool(ctx.cmd, pool_, cur_ * 2 * kMaxPasses, 2 * kMaxPasses);
}

void GpuTimer::mark(FrameContext& ctx, uint32_t slot)
{
    if (!pool_ || slot >= 2 * kMaxPasses) return;
    vk_->CmdWriteTimestamp(ctx.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, cur_ * 2 * kMaxPasses + slot);
}

void GpuTimer::endFrame(uint32_t slotsUsed, std::vector<std::string> names)
{
    if (!pool_) return;
    frames_[cur_].pending = true;
    frames_[cur_].frame = curFrame_;
    frames_[cur_].used = std::min(slotsUsed, 2 * kMaxPasses);
    frames_[cur_].names = std::move(names);
}

// ---- Chain ---------------------------------------------------------------------

bool syncBuildRequested()
{
    static const bool v = [] {
        const char* e = std::getenv("REFRAKT_SYNC_BUILD");
        return e && *e && *e != '0';
    }();
    return v;
}

Chain::~Chain()
{
    // The layer must make sure the device is idle before destroying a Chain.
    joinCreator();
    creation_.reset();
    pending_.clear();
    destroyRetired(0, true);
    slots_.clear();
}

void Chain::joinCreator()
{
    if (creator_.joinable()) creator_.join();
    creating_ = false;
}

// Panel switches "AI depth (estimated)" / "Motion vectors (estimated)":
// [depth] enabled / [motion] enabled (default on).
static bool sectionEnabled(const Config& c, const char* section)
{
    bool on = true;
    if (auto v = c.get(section, "enabled")) parseBool(*v, &on);
    return on;
}

// Why a depth effect is skipped (stats.json warnings, shown by the panel). In
// injector mode the depth is the game's own: "AI depth off" is not the reason
// there (the model is only the fallback while engine depth is missing).
std::string noDepthReason(bool engineDepth, bool aiDepthOn, bool providerUnavailable)
{
    if (engineDepth)
        return aiDepthOn ? ": skipped, no engine depth yet (AI fallback not ready)"
                         : ": skipped, no engine depth yet (AI fallback off)";
    if (!aiDepthOn) return ": skipped, needs depth (AI depth off)";
    return std::string(": skipped, no depth (") +
           (providerUnavailable ? "depth provider unavailable" : "waiting for the depth provider") + ")";
}

void Chain::configure(const Config& cfg)
{
    bool structural = cfg.chain != cfg_.chain || cfg.manualOrder != cfg_.manualOrder ||
                      cfg.enabled != cfg_.enabled ||
                      sectionEnabled(cfg, "motion") != sectionEnabled(cfg_, "motion");
    cfg_ = cfg;
    const bool govWasOn = governor_.enabled();
    governor_.configure(governorSettingsFromConfig(cfg_));
    const bool fpsWasOn = fps_.enabled();
    fps_.configure(fpsTargetFromConfig(cfg_));
    // A gate parameter of an optional provider changed (dof respect_hud):
    // rebuild so the provider set follows.
    if (!structural && !dirty_)
        for (const auto& sl : slots_)
            if (sl.effect && activeOptionalNeeds(cfg_, sl.effect->info()) != sl.optional) structural = true;
    if (structural) dirty_ = true;
    else applyParams();
    // applyParams() put the user's values back: re-apply the fps target's caps
    if (govWasOn != governor_.enabled() || fpsWasOn != fps_.enabled() || !qualityCapped_.empty()) applyGovernor();
}

float Chain::fpsScale(const std::string& effect) const
{
    float f = 1.f;
    const auto& st = fps_.steps();
    for (size_t i = 0; i < st.size(); ++i)
        if (fps_.enabled() && fps_.engaged(i) && st[i].kind == StepKind::Scale && st[i].effect == effect)
            f = std::min(f, st[i].value);
    return f;
}

float Chain::userParam(const Effect& e, const std::string& param) const
{
    const auto& inf = e.info();
    if (auto it = cfg_.effectParams.find(inf.name); it != cfg_.effectParams.end())
        if (auto jt = it->second.find(param); jt != it->second.end()) return jt->second;
    for (const auto& p : inf.params)
        if (p.name == param) return p.def;
    return 0.f;
}

void Chain::applyGovernor()
{
    // depth model rate (read by the depth provider every frame)
    float rate = 0.f;
    const auto& st = fps_.steps();
    for (size_t i = 0; i < st.size(); ++i)
        if (fps_.enabled() && fps_.engaged(i) && st[i].kind == StepKind::DepthRate)
            rate = rate > 0.f ? std::min(rate, st[i].value) : st[i].value;
    setFpsTargetDepthRateCap(rate);
    std::set<std::string> capped;
    for (auto& s : slots_) {
        if (!s.effect || !s.ok) continue;
        const std::string& name = s.effect->info().name;
        s.effect->setScaleFactor(governor_.scale(name) * fpsScale(name));
        // quality knobs: capped at the deepest engaged level, never above the user's value
        const QualityKnob* k = qualityKnob(name);
        if (!k) continue;
        float cap = -1.f;
        for (size_t i = 0; i < st.size(); ++i)
            if (fps_.enabled() && fps_.engaged(i) && st[i].kind == StepKind::Param && st[i].effect == name &&
                st[i].param == k->param)
                cap = cap < 0.f ? st[i].value : std::min(cap, st[i].value);
        const float user = userParam(*s.effect, k->param);
        const std::string key = name + "\n" + k->param;
        if (cap >= 0.f && knobLevel(*k, user) > cap) {
            s.effect->setParam(k->param, cap);
            capped.insert(key);
        } else if (qualityCapped_.count(key)) {
            s.effect->setParam(k->param, user);  // released: the user's own value again
        }
    }
    qualityCapped_ = std::move(capped);
}

std::string Chain::fpsTargetJson() const
{
    return fps_.enabled() ? fps_.statusJson() : std::string();
}

void Chain::buildQualitySteps()
{
    std::vector<QualityStep> steps;
    for (auto& s : slots_) {
        if (!s.ok) continue;
        const auto& inf = s.effect->info();
        float minScale = inf.minScale;
        // only effects that can actually run at lower resolution are scalable
        if (minScale < 1.f && !s.effect->setScaleFactor(1.f)) minScale = 1.f;
        for (auto& q : qualityStepsFor(inf.name, minScale)) steps.push_back(std::move(q));
    }
    for (auto& q : depthRateSteps()) steps.push_back(std::move(q));
    fps_.setSteps(std::move(steps));
}

void Chain::updateQualitySteps(const FrameContext& ctx)
{
    const auto& r = timer_.results();
    auto costOf = [&](const std::string& n) {
        for (const auto& [k, ms] : r)
            if (k == n) return ms;
        return -1.0;
    };
    // the AI model is the depth source (not the engine): its rate can be lowered
    const Provider* dp = ctx.providers ? ctx.providers->get("depth") : nullptr;
    const DepthSource ds = depthSourceOf(dp);
    const bool modelDepth = dp && dp->output() && (ds == kDepthModel || ds == kDepthModelCalibrated);
    double userHz = 60;  // [depth] rate_hz default
    if (auto v = cfg_.get("depth", "rate_hz")) {
        double d = 0;
        bool b = true;
        if (parseBool(*v, &b) && !b) userHz = 0;
        else if (*v == "every") userHz = 0;
        else if (parseDouble(v->c_str(), &d) != v->c_str() && std::isfinite(d)) userHz = d;
    }
    const auto& st = fps_.steps();
    for (size_t i = 0; i < st.size(); ++i) {
        const QualityStep& q = st[i];
        bool avail = true;
        double exp = -1;
        if (q.kind == StepKind::DepthRate) {
            avail = modelDepth && (userHz <= 0 || userHz > q.value);
            const double top = userHz <= 0 ? 1e9 : userHz;  // one level at a time: 20 Hz only after 30 Hz
            for (size_t j = 0; j < st.size() && avail; ++j)
                if (j != i && st[j].kind == StepKind::DepthRate && !fps_.engaged(j) && st[j].value > q.value &&
                    st[j].value < top)
                    avail = false;
        } else {
            const Slot* sl = nullptr;
            for (const auto& s : slots_)
                if (s.ok && s.effect->info().name == q.effect) sl = &s;
            const double cost = costOf(q.effect);
            avail = sl && !sl->building && !governor_.disabled(q.effect) && cost >= 0;
            if (avail && q.kind == StepKind::Scale) {
                const float cur = fpsScale(q.effect);
                avail = q.value < cur - 1e-3f;
                // one level at a time: 0.5 only after 0.75
                for (size_t j = 0; j < st.size() && avail; ++j)
                    if (j != i && st[j].kind == StepKind::Scale && st[j].effect == q.effect && !fps_.engaged(j) &&
                        st[j].value > q.value + 1e-3f && st[j].value < cur - 1e-3f)
                        avail = false;
                const double rr = double(q.value) / cur;
                exp = cost * (1.0 - rr * rr);
            } else if (avail && q.kind == StepKind::Param) {
                const QualityKnob* k = qualityKnob(q.effect);
                float capNow = 1e9f;  // a deeper cap already engaged makes this one moot
                for (size_t j = 0; j < st.size(); ++j)
                    if (fps_.engaged(j) && st[j].kind == StepKind::Param && st[j].effect == q.effect &&
                        st[j].param == q.param)
                        capNow = std::min(capNow, st[j].value);
                const float lvl = k ? std::min(knobLevel(*k, userParam(*sl->effect, q.param)), capNow) : 0.f;
                avail = k && lvl > q.value;
                // one level at a time: low only after medium (unless the user's own level is medium)
                for (size_t j = 0; j < st.size() && avail; ++j)
                    if (j != i && st[j].kind == StepKind::Param && st[j].effect == q.effect &&
                        st[j].param == q.param && !fps_.engaged(j) && st[j].value > q.value && st[j].value < lvl)
                        avail = false;
                exp = 0.3 * cost;  // fewer samples: a guess the checks correct
            }
        }
        if (fps_.engaged(i)) avail = true;  // engaged steps stay releasable
        fps_.setAvailable(q.name, avail);
        fps_.setExpected(q.name, exp);
    }
}

std::string Chain::governorJson() const
{
    return governor_.enabled() ? governor_.statusJson() : std::string();
}

void Chain::applyParams(std::vector<Slot>& slots)
{
    for (auto& s : slots) {
        if (!s.effect) continue;
        auto it = cfg_.effectParams.find(s.effect->info().name);
        if (it == cfg_.effectParams.end()) continue;
        for (const auto& [k, v] : it->second) s.effect->setParam(k, v);
    }
}

void Chain::applyParams()
{
    applyParams(slots_);
    applyParams(pending_);
}

void Chain::destroyRetired(uint64_t frameIndex, bool all)
{
    for (auto it = retired_.begin(); it != retired_.end();) {
        if (all || frameIndex >= it->first + ResourcePool::kRetireFrames) it = retired_.erase(it);
        else ++it;
    }
}

void Chain::resize(VkExtent2D extent)
{
    extent_ = extent;
    for (auto* v : {&slots_, &pending_})
        for (auto& s : *v)
            if (s.effect && s.ok) s.effect->resize(s.low ? lowResExtent(extent, s.low->scale()) : extent);
}

std::vector<std::string> Chain::activeNames() const
{
    std::vector<std::string> r;
    for (const auto& s : slots_)
        if (s.ok) r.push_back(s.effect->info().name);
    return r;
}

std::vector<std::string> Chain::statusWarnings() const
{
    std::vector<std::string> w = warnings_;
    if (!cfg_.enabled || cfg_.chain.empty()) return w;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - buildStart_).count();
    if (slots_.empty() && building()) {
        char b[96];
        std::snprintf(b, sizeof b, "chain is still being built (%.0f s); frames pass through", secs);
        w.emplace_back(b);
        return w;
    }
    w.insert(w.end(), frameWarnings_.begin(), frameWarnings_.end());
    size_t ok = 0;
    for (const auto& s : slots_)
        if (s.ok) {
            ++ok;
            for (auto& m : s.effect->statusWarnings()) w.push_back(std::move(m));
        }
    if (!building() && ok == 0)
        w.push_back("no effect of the chain (" + std::to_string(cfg_.chain.size()) +
                    " configured) could run; frames pass through");
    return w;
}

std::set<std::string> Chain::neededProviders(const std::vector<Slot>& slots) const
{
    std::set<std::string> needed;
    for (const auto& s : slots) {
        if (!s.effect) continue;
        for (const auto& n : s.effect->info().needs)
            if (!isBuiltinNeed(n)) needed.insert(n);
        for (const auto& n : s.optional)
            if (!isBuiltinNeed(n)) needed.insert(n);
    }
    // no NVOF / compute flow at all; engine motion (injector) is not an estimate and stays
    if (!sectionEnabled(cfg_, "motion") && !engineBacked("motion")) needed.erase("motion");
    return needed;
}

// Worker thread: effect constructors only (a ReShade .fx effect runs its
// front-end compile + reflection here). Touches nothing of the Chain but `c`.
void Chain::createEffects(Creation& c)
{
    std::set<std::string> seen;
    for (const auto& name : c.names) {
        if (!seen.insert(name).second) {
            c.warnings.push_back("duplicate effect " + name + " ignored");
            continue;
        }
        auto e = createEffect(name);
        if (!e) {
            c.warnings.push_back("unknown effect " + name + " (not available in this build; dropped)");
            continue;
        }
        c.created.push_back(std::move(e));
    }
    c.done.store(true, std::memory_order_release);
}

void Chain::startRebuild()
{
    dirty_ = false;
    creation_ = std::make_unique<Creation>();
    creation_->names = cfg_.chain;
    creating_ = true;
    buildStart_ = std::chrono::steady_clock::now();
    lastWaitLog_ = 0;
    Creation* c = creation_.get();
    try {
        creator_ = std::thread([c] { createEffects(*c); });
    } catch (...) {  // no threads: create inline
        createEffects(*c);
    }
}

void Chain::initPending(FrameContext& ctx, Creation& c)
{
    pending_.clear();
    pendingWarnings_ = std::move(c.warnings);
    std::vector<std::unique_ptr<Effect>> created = std::move(c.created);
    std::vector<const EffectInfo*> infos;
    for (auto& e : created) infos.push_back(&e->info());

    // Providers of the new chain plus those the running chain still uses
    // (trimmed to the new chain's at the swap).
    std::set<std::string> needed = neededProviders(slots_);
    for (auto* i : infos)
        for (const auto& n : i->needs)
            if (!isBuiltinNeed(n)) needed.insert(n);
    for (auto* i : infos)
        for (const auto& n : activeOptionalNeeds(cfg_, *i))
            if (!isBuiltinNeed(n)) needed.insert(n);
    if (!sectionEnabled(cfg_, "motion") && !engineBacked("motion")) needed.erase("motion");
    if (ctx.providers) {
        ctx.providers->require(needed);
        ctx.providers->init(ctx);
    }
    ProviderAvailable avail = [&](std::string_view n) {
        return isBuiltinNeed(n) || (ctx.providers && ctx.providers->get(n) != nullptr);
    };

    std::vector<size_t> order;
    std::vector<bool> flagged(infos.size(), false);
    if (cfg_.manualOrder) {
        for (size_t i = 0; i < infos.size(); ++i) order.push_back(i);
        auto w = validateOrder(infos, avail);
        pendingWarnings_.insert(pendingWarnings_.end(), w.begin(), w.end());
        for (size_t i = 0; i < infos.size(); ++i)
            for (const auto& n : infos[i]->needs)
                if (!avail(n)) flagged[i] = true;
    } else {
        auto r = autoOrder(infos, {}, avail);
        order = std::move(r.order);
        flagged = std::move(r.flagged);
        pendingWarnings_.insert(pendingWarnings_.end(), r.warnings.begin(), r.warnings.end());
    }

    for (size_t idx : order) {
        Slot s;
        s.effect = std::move(created[idx]);
        s.flagged = flagged[idx];
        s.optional = activeOptionalNeeds(cfg_, s.effect->info());
        const auto& needs = s.effect->info().needs;
        s.needsDepth = std::find(needs.begin(), needs.end(), "depth") != needs.end();
        s.needsMotion = std::find(needs.begin(), needs.end(), "motion") != needs.end();
        s.ok = s.effect->init(ctx);
        if (!s.ok)
            pendingWarnings_.push_back(
                s.effect->info().name +
                (!ctx.graphicsQueue && s.effect->info().name.rfind("fx:", 0) == 0
                     ? ": ReShade effects cannot run here (compute-only queue: post mode / gamescope hook), skipped"
                     : ": init failed, skipped"));
        const float scale = s.effect->info().resolutionScale;
        // Effects that scale themselves (GenericComputeEffect: resolutionScale x
        // governor factor, rfx_upsample) skip the chain-level LowResPass.
        if (s.ok && wantsLowRes(scale) && !s.effect->setScaleFactor(1.f)) {
            s.low = LowResPass::create(ctx, s.effect->info().name, scale);
            if (s.low)
                log(Level::Info, "chain: %s runs at %.3gx resolution (guided upsample)",
                    s.effect->info().name.c_str(), static_cast<double>(s.low->scale()));
            else
                pendingWarnings_.push_back(s.effect->info().name +
                                           ": low-resolution pass unavailable, running at full resolution");
        }
        pending_.push_back(std::move(s));
    }
    applyParams(pending_);
    if (extent_.width)
        for (auto& s : pending_)
            if (s.effect && s.ok) s.effect->resize(s.low ? lowResExtent(extent_, s.low->scale()) : extent_);
}

bool Chain::trySwap(FrameContext& ctx)
{
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - buildStart_).count();
    // A slow effect (ReShade .fx pipelines at 4K: several seconds) must not hold
    // the whole chain back: with nothing running yet, or after kMaxSwapWait, the
    // new chain swaps in and effects still building are skipped (and reported in
    // statusWarnings()) until they are ready.
    constexpr double kMaxSwapWait = 3.0;
    const bool swapAnyway = slots_.empty() || secs >= kMaxSwapWait;
    for (auto& s : pending_) {
        if (!s.ok || s.effect->ready()) continue;
        if (swapAnyway) continue;
        // Still building: the old chain keeps presenting (for a few seconds).
        const uint64_t whole = static_cast<uint64_t>(secs);
        if (whole >= lastWaitLog_ + 10) {
            lastWaitLog_ = whole;
            log(Level::Info, "chain: still building %s (%.0f s); the previous chain keeps running",
                s.effect->info().name.c_str(), secs);
        }
        return false;
    }
    for (auto& s : pending_)
        if (s.ok && !s.effect->ready()) {
            s.building = true;
            log(Level::Info, "chain: %s still building; the rest of the chain runs without it until it is ready",
                s.effect->info().name.c_str());
        }

    if (!slots_.empty()) retired_.emplace_back(ctx.frameIndex, std::move(slots_));
    slots_ = std::move(pending_);
    pending_.clear();
    warnings_ = std::move(pendingWarnings_);
    pendingWarnings_.clear();
    if (ctx.providers) ctx.providers->require(neededProviders(slots_));
    {
        std::vector<GovernorEffect> ge;
        for (auto& s : slots_) {
            if (!s.ok) continue;
            const auto& inf = s.effect->info();
            GovernorEffect g{inf.name, inf.minScale, inf.importance};
            // Only effects that can actually run at lower resolution are scalable.
            if (g.minScale < 1.f && !s.effect->setScaleFactor(1.f)) g.minScale = 1.f;
            ge.push_back(std::move(g));
        }
        governor_.setEffects(ge);
        buildQualitySteps();
        applyGovernor();
    }

    std::string list;
    for (auto& n : activeNames()) list += (list.empty() ? "" : " -> ") + n;
    if (secs >= 0.5)
        log(Level::Info, "chain: %s%s (built in %.1f s)", list.empty() ? "(empty)" : list.c_str(),
            cfg_.manualOrder ? " [manual]" : "", secs);
    else
        log(Level::Info, "chain: %s%s", list.empty() ? "(empty)" : list.c_str(), cfg_.manualOrder ? " [manual]" : "");
    for (const auto& w : warnings_) log(Level::Warn, "chain: %s", w.c_str());
    return true;
}

void Chain::rebuild(FrameContext& ctx)
{
    joinCreator();
    creation_.reset();
    if (!pending_.empty()) retired_.emplace_back(ctx.frameIndex, std::move(pending_));
    pending_.clear();
    dirty_ = false;
    buildStart_ = std::chrono::steady_clock::now();
    lastWaitLog_ = 0;
    Creation c;
    c.names = cfg_.chain;
    createEffects(c);
    initPending(ctx, c);
    while (!trySwap(ctx)) std::this_thread::sleep_for(std::chrono::milliseconds(2));
}

bool Chain::recordFrame(FrameContext& in)
{
    if (!enabled() || !in.vk || !in.cmd || !in.pool || !in.shaders || !in.color.image) return false;
    ResourcePool& pool = *in.pool;
    pool.beginFrame(in.frameIndex);
    destroyRetired(in.frameIndex, false);

    const VkExtent2D ext = in.color.extent;
    // In place: the caller (layer compute path) already hands us an RGBA16F
    // storage image in GENERAL, so no copy-in/copy-out through a working image.
    const bool inPlace = in.color.format == kWorkFormat && in.color.view &&
                         in.color.layout == VK_IMAGE_LAYOUT_GENERAL;
    ImageRef inPlaceRef = in.color;
    ImageRef* work = inPlace ? &inPlaceRef : pool.image("core", "work", ext, kWorkFormat);
    if (!work) return false;

    FrameContext ctx = in;
    ctx.color = *work;
    ctx.color.layout = VK_IMAGE_LAYOUT_GENERAL;
    // Camera uniforms for every effect (binding 7; flags 0 when the camera is unknown).
    ctx.cameraBuffer = VK_NULL_HANDLE;
    publishCameraUbo(ctx);
    if (ext.width != extent_.width || ext.height != extent_.height) resize(ext);
    // Async rebuild: never blocks this (present) path on effect builds.
    if (syncBuildRequested()) {
        if (dirty_) rebuild(ctx);
    } else {
        if (creating_ && creation_->done.load(std::memory_order_acquire)) {
            joinCreator();
            if (!dirty_) {
                initPending(ctx, *creation_);
                swapDue_ = true;
            }  // else outdated: dropped below
            creation_.reset();
        }
        if (dirty_ && !creating_) {  // (a creation still running finishes first, then is dropped)
            if (!pending_.empty()) retired_.emplace_back(ctx.frameIndex, std::move(pending_));
            pending_.clear();
            swapDue_ = false;
            startRebuild();
            if (!slots_.empty())
                log(Level::Info, "chain: building the new chain in the background; the previous chain keeps running");
        }
        // swapDue_: a chain whose effects are all unknown (e.g. dlss_dlaa in a build without
        // -Ddlss=enabled) has nothing pending but must still swap in and log why it is empty.
        if (!creating_ && (swapDue_ || !pending_.empty()) && trySwap(ctx)) swapDue_ = false;
    }
    if (activeNames().empty()) return false;

    if (!timerInit_) {
        timerInit_ = true;
        timer_.init(ctx);
    }
    timer_.beginFrame(ctx);
    if (governor_.enabled() && timer_.serial() != governorSerial_) {
        governorSerial_ = timer_.serial();
        const auto& r = timer_.results();
        if (!r.empty() && governor_.update(r.front().second, r)) applyGovernor();
    }
    // Frame-rate target: present interval of every frame, step estimates from the GPU timer.
    if (fps_.enabled()) {
        if (timer_.serial() != fpsSerial_) {
            fpsSerial_ = timer_.serial();
            updateQualitySteps(ctx);
        }
        if (in.deltaSeconds > 0 && fps_.onFrame(in.timeSeconds, in.deltaSeconds * 1000.0)) applyGovernor();
    }
    timer_.mark(ctx, 0);
    pool.dummy(ctx);  // records its one-time clear outside the effect sequence

    // Does anyone need the unmodified input (split view / history / providers)?
    bool wantInput = ctx.providers && !ctx.providers->live().empty();
    for (const auto& s : slots_) {
        if (!s.ok) continue;
        const auto& inf = s.effect->info();
        if (inf.name == "split_view") wantInput = true;
        for (const auto& n : inf.needs)
            if (n == "history" || n == "source") wantInput = true;
    }

    const ImageRef present = in.color;
    const VkImageLayout presentLayout =
        present.layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR : present.layout;
    // Layout `present` is in when the input copy below reads it.
    VkImageLayout copySrcLayout = VK_IMAGE_LAYOUT_GENERAL;
    if (!inPlace) {
        copySrcLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        imageBarrier(ctx, present.image, present.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT);
        imageBarrier(ctx, work->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        copyImage(ctx, present, *work);
    }

    if (wantInput && inPlace && in.source.image && in.source.view && in.source.extent.width == ext.width &&
        in.source.extent.height == ext.height) {
        // The caller already keeps an unmodified copy (layer copy_in writes it).
        ctx.source = in.source;
        ctx.source.layout = VK_IMAGE_LAYOUT_GENERAL;
        if (ctx.providers) ctx.providers->setImage("source", ctx.source);
    } else if (wantInput) {
        ImageRef* inputs[2] = {pool.image("core", "input0", ext, kWorkFormat),
                               pool.image("core", "input1", ext, kWorkFormat)};
        if (inputs[0] && inputs[1]) {
            ImageRef* cur = inputs[in.frameIndex & 1];
            ImageRef* prev = inputs[(in.frameIndex + 1) & 1];
            imageBarrier(ctx, cur->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            copyImage(ctx, present, *cur, copySrcLayout);
            imageBarrier(ctx, cur->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            cur->layout = VK_IMAGE_LAYOUT_GENERAL;
            ctx.source = *cur;
            if (ctx.providers) ctx.providers->setImage("source", *cur);
            // History: previous frame's input, valid only if written last frame.
            if (!ctx.colorPrev.image && prev->layout == VK_IMAGE_LAYOUT_GENERAL && prevInputFrame_ + 1 == in.frameIndex)
                ctx.colorPrev = *prev;
            prevInputFrame_ = in.frameIndex;
        }
    }
    if (!inPlace) {
        imageBarrier(ctx, work->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        work->layout = VK_IMAGE_LAYOUT_GENERAL;
    } else {
        // WAR: a fallback input copy may have read `color` with a transfer; effects write it.
        VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        m.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        m.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        ctx.vk->CmdPipelineBarrier(ctx.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &m, 0, nullptr, 0, nullptr);
    }

    // CoreDirect HDR10: the copies above carry PQ/BT.2020 values; decode in place
    // (and encode again before the copy back below).
    HdrPqPass* pq = nullptr;
    if (in.colorEncoding == ColorEncoding::Pq2020) {
        if (!pqTried_) {
            pqTried_ = true;
            pq_ = HdrPqPass::create(ctx);
            if (!pq_) log(Level::Error, "chain: HDR10 PQ pass unavailable; CoreDirect HDR frames stay PQ-encoded");
        }
        pq = pq_.get();
        if (pq) {
            pq->record(ctx, *work, true, 0);
            if (!inPlace && ctx.source.image) pq->record(ctx, ctx.source, true, 1);
            computeBarrier(ctx);
        }
    }

    std::vector<std::string> names;
    uint32_t slot = 2;
    if (ctx.providers && !ctx.providers->live().empty()) {
        ctx.providers->record(ctx, [&](const std::string& n, bool begin) {
            if (!begin) computeBarrier(ctx);
            timer_.mark(ctx, slot++);
            if (!begin) names.push_back("provider:" + n);
        });
        computeBarrier(ctx);
    }
    // Depth effects without a depth image (post mode before refraktd answers,
    // no depth provider): skipped instead of running on the black dummy (fog
    // everywhere, AO/GI on nothing); logged when that changes.
    const bool haveDepth = ctx.providers && ctx.providers->image("depth") != nullptr;
    frameWarnings_.clear();
    const bool motionOn = sectionEnabled(cfg_, "motion"), depthOn = sectionEnabled(cfg_, "depth");
    for (auto& s : slots_) {
        if (!s.ok || governor_.disabled(s.effect->info().name)) continue;
        if (s.building) {
            if (!s.effect->ready()) {
                frameWarnings_.push_back(s.effect->info().name + ": still building, skipped until ready");
                continue;
            }
            s.building = false;
            log(Level::Info, "chain: %s ready, running", s.effect->info().name.c_str());
        }
        if (s.needsMotion && !motionOn && !engineBacked("motion")) {
            frameWarnings_.push_back(s.effect->info().name + ": skipped, needs motion vectors (off)");
            continue;
        }
        if (s.needsDepth && !haveDepth) {
            frameWarnings_.push_back(s.effect->info().name + noDepthReason(engineBacked("depth"), depthOn, s.flagged));
            // Logged once it lasts (the depth provider's first result takes a frame or two).
            if (++s.noDepthFrames == 120 && !s.skippedNoDepth) {
                log(Level::Info, "chain: %s skipped: no depth available (needs the depth provider)",
                    s.effect->info().name.c_str());
                s.skippedNoDepth = true;
            }
            continue;
        }
        s.noDepthFrames = 0;
        if (s.skippedNoDepth) {
            log(Level::Info, "chain: %s: depth available, running", s.effect->info().name.c_str());
            s.skippedNoDepth = false;
        }
        timer_.mark(ctx, slot++);
        if (!s.low || !s.low->record(ctx, *s.effect)) s.effect->record(ctx);
        computeBarrier(ctx);
        timer_.mark(ctx, slot++);
        names.push_back(s.effect->info().name);
    }

    if (pq) {
        pq->record(ctx, *work, false, 2);
        computeBarrier(ctx);
    }
    if (!inPlace) {
        imageBarrier(ctx, work->image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT);
        imageBarrier(ctx, present.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT);
        copyImage(ctx, *work, present);
        work->layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        imageBarrier(ctx, present.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, presentLayout,
                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }
    timer_.mark(ctx, 1);
    timer_.endFrame(slot, std::move(names));
    if (ctx.providers) ctx.providers->clearImages();
    return true;
}

}  // namespace refrakt
