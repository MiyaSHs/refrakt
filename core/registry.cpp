// SPDX-License-Identifier: MIT-0
// Stage names, effect/provider registries, ProviderSet.
#include <refrakt/effect.h>
#include <refrakt/log.h>
#include <refrakt/provider.h>

#include <cctype>
#include <climits>
#include <cstdint>
#include <mutex>
#include <set>

namespace refrakt {

const char* stageName(Stage s)
{
    switch (s) {
    case Stage::Analysis: return "Analysis";
    case Stage::Scene: return "Scene";
    case Stage::Neural: return "Neural";
    case Stage::Temporal: return "Temporal";
    case Stage::FinalLook: return "FinalLook";
    }
    return "?";
}

std::optional<Stage> parseStage(std::string_view s)
{
    std::string l;
    for (char c : s) l += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (l == "analysis") return Stage::Analysis;
    if (l == "scene") return Stage::Scene;
    if (l == "neural") return Stage::Neural;
    if (l == "temporal") return Stage::Temporal;
    if (l == "finallook" || l == "final" || l == "final_look") return Stage::FinalLook;
    return std::nullopt;
}

namespace {

template <class F>
struct Registry {
    std::mutex mu;
    std::vector<std::pair<std::string, F>> entries;  // registration order

    void add(std::string name, F f)
    {
        std::lock_guard lk(mu);
        for (auto& e : entries)
            if (e.first == name) { e.second = std::move(f); return; }
        entries.emplace_back(std::move(name), std::move(f));
    }
    F find(std::string_view name)
    {
        std::lock_guard lk(mu);
        for (auto& e : entries)
            if (e.first == name) return e.second;
        return {};
    }
    size_t rank(std::string_view name)
    {
        std::lock_guard lk(mu);
        for (size_t i = 0; i < entries.size(); ++i)
            if (entries[i].first == name) return i;
        return SIZE_MAX;
    }
    std::vector<std::string> names()
    {
        std::lock_guard lk(mu);
        std::vector<std::string> r;
        for (auto& e : entries) r.push_back(e.first);
        return r;
    }
};

Registry<EffectFactory>& effects()
{
    static auto* r = new Registry<EffectFactory>();
    return *r;
}
Registry<ProviderFactory>& providers()
{
    static auto* r = new Registry<ProviderFactory>();
    return *r;
}

}  // namespace

void registerEffect(std::string name, EffectFactory factory) { effects().add(std::move(name), std::move(factory)); }
std::unique_ptr<Effect> createEffect(std::string_view name)
{
    auto f = effects().find(name);
    return f ? f() : nullptr;
}
bool hasEffect(std::string_view name) { return effects().rank(name) != SIZE_MAX; }
size_t effectRank(std::string_view name) { return effects().rank(name); }
std::vector<std::string> registeredEffects() { return effects().names(); }

void registerProvider(std::string name, ProviderFactory factory) { providers().add(std::move(name), std::move(factory)); }
std::unique_ptr<Provider> createProvider(std::string_view name)
{
    auto f = providers().find(name);
    return f ? f() : nullptr;
}
bool hasProvider(std::string_view name) { return providers().rank(name) != SIZE_MAX; }
ProviderFactory providerFactory(std::string_view name) { return providers().find(name); }
std::vector<std::string> registeredProviders() { return providers().names(); }

namespace {
std::mutex& engineMtx()
{
    static std::mutex m;
    return m;
}
std::set<std::string, std::less<>>& engineSet()
{
    static std::set<std::string, std::less<>> s;
    return s;
}
}  // namespace

void setEngineBacked(std::string_view name, bool on)
{
    std::lock_guard lk(engineMtx());
    if (on) engineSet().emplace(name);
    else if (auto it = engineSet().find(name); it != engineSet().end()) engineSet().erase(it);
}
bool engineBacked(std::string_view name)
{
    std::lock_guard lk(engineMtx());
    return engineSet().count(name) != 0;
}

DepthSource depthSourceOf(const Provider* depth)
{
    if (!depth || !depth->output()) return kDepthNone;
    const int v = int(depth->scalar() + 0.5f);
    return v >= kDepthModel && v <= kDepthModelCalibrated ? DepthSource(v) : kDepthModel;
}

const char* depthSourceName(DepthSource s)
{
    switch (s) {
    case kDepthModel: return "model";
    case kDepthEngine: return "engine";
    case kDepthModelCalibrated: return "model-calibrated";
    default: return "none";
    }
}

const char* motionSourceName(MotionSource s, bool live)
{
    switch (s) {
    case kMotionCompute: return "compute";
    case kMotionNvofLate: return "nvof";
    case kMotionNvofSameFrame: return "nvof-same-frame";
    case kMotionEngine: return "engine";
    default: return live ? "unknown" : "none";
    }
}

bool isBuiltinNeed(std::string_view name) { return name == "history" || name == "source"; }

// ---- ProviderSet ----------------------------------------------------------

void ProviderSet::require(const std::set<std::string>& needed)
{
    for (auto it = providers_.begin(); it != providers_.end();) {
        if (!needed.count(it->first)) it = providers_.erase(it);
        else ++it;
    }
    for (const auto& n : needed) {
        if (isBuiltinNeed(n) || providers_.count(n)) continue;
        if (auto p = createProvider(n)) providers_[n] = Entry{std::move(p), false};
    }
}

void ProviderSet::add(std::unique_ptr<Provider> p)
{
    if (!p) return;
    std::string n(p->name());
    providers_[n] = Entry{std::move(p), false};
}

void ProviderSet::init(FrameContext& ctx)
{
    for (auto it = providers_.begin(); it != providers_.end();) {
        if (!it->second.initialised) {
            if (!it->second.p->init(ctx)) {
                log(Level::Warn, "provider %s: init failed, disabled", it->first.c_str());
                it = providers_.erase(it);
                continue;
            }
            it->second.initialised = true;
        }
        ++it;
    }
}

void ProviderSet::record(FrameContext& ctx) { record(ctx, {}); }

void ProviderSet::record(FrameContext& ctx, const std::function<void(const std::string&, bool)>& hook)
{
    if (lastRecorded_ == ctx.frameIndex) return;
    lastRecorded_ = ctx.frameIndex;
    // Inputs of other providers first: depth's temporal smoothing reprojects with
    // this frame's motion and resets on scene cuts.
    static constexpr std::string_view kFirst[] = {"scene_cut", "motion"};
    auto run = [&](const std::string& n, auto& e) {
        if (hook) hook(n, true);
        e.p->record(ctx);
        if (hook) hook(n, false);
    };
    for (auto f : kFirst)
        if (auto it = providers_.find(f); it != providers_.end() && it->second.initialised) run(it->first, it->second);
    for (auto& [n, e] : providers_) {
        if (!e.initialised || n == kFirst[0] || n == kFirst[1]) continue;
        run(n, e);
    }
}

Provider* ProviderSet::get(std::string_view name) const
{
    auto it = providers_.find(name);
    return it == providers_.end() || !it->second.initialised ? nullptr : it->second.p.get();
}

const ImageRef* ProviderSet::image(std::string_view name) const
{
    if (auto it = images_.find(name); it != images_.end()) return &it->second;
    bool second = false;
    if (name.size() > 2 && name.substr(name.size() - 2) == ".2") {
        second = true;
        name.remove_suffix(2);
    }
    Provider* p = get(name);
    if (!p) return nullptr;
    const ImageRef* r = second ? p->output2() : p->output();
    return r && r->image ? r : nullptr;
}

float ProviderSet::scalar(std::string_view name) const
{
    Provider* p = get(name);
    return p ? p->scalar() : 0.f;
}

bool ProviderSet::available(std::string_view name) const
{
    return isBuiltinNeed(name) || providers_.count(name) || hasProvider(name);
}

std::vector<std::string> ProviderSet::live() const
{
    std::vector<std::string> r;
    for (auto& [n, e] : providers_)
        if (e.initialised) r.push_back(n);
    return r;
}

void ProviderSet::setImage(std::string name, const ImageRef& ref) { images_[std::move(name)] = ref; }
void ProviderSet::clearImages() { images_.clear(); }

}  // namespace refrakt
