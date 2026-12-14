// SPDX-License-Identifier: MIT-0
// Per-game profiles merged over refrakt.ini (see include/refrakt/profile.h).
#include <refrakt/log.h>
#include <refrakt/profile.h>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <sstream>

#include <sys/stat.h>

namespace refrakt {

namespace {
std::string env(const char* n)
{
    const char* v = std::getenv(n);
    return v ? std::string(v) : std::string();
}
bool fileExists(const std::string& p)
{
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}
}  // namespace

std::string sanitizeProfileId(std::string_view id)
{
    std::string out;
    out.reserve(id.size());
    for (char ch : id) {
        unsigned char c = static_cast<unsigned char>(ch);
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        out.push_back(ok ? static_cast<char>(c) : '_');
    }
    // No hidden files / path tricks.
    while (!out.empty() && out.front() == '.') out.erase(out.begin());
    return out;
}

std::string profileDir()
{
    if (auto d = env("REFRAKT_PROFILE_DIR"); !d.empty()) return d;
    if (auto c = env("REFRAKT_CONFIG"); !c.empty()) {
        auto slash = c.rfind('/');
        return (slash == std::string::npos ? std::string(".") : c.substr(0, slash)) + "/profiles";
    }
    if (auto x = env("XDG_CONFIG_HOME"); !x.empty()) return x + "/refrakt/profiles";
    return env("HOME") + "/.config/refrakt/profiles";
}

ProfileIdentity profileIdentityFromEnv(std::string_view processName)
{
    ProfileIdentity w;
    w.explicitId = env("REFRAKT_PROFILE");
    w.steamAppId = env("SteamAppId");
    if (w.steamAppId.empty() || w.steamAppId == "0") w.steamAppId = env("SteamGameId");
    if (w.steamAppId == "0") w.steamAppId.clear();
    w.flatpakId = env("FLATPAK_ID");
    w.exe = std::string(processName);
    return w;
}

std::vector<std::string> profileCandidates(const ProfileIdentity& who)
{
    std::vector<std::string> out;
    auto add = [&](std::string s) {
        s = sanitizeProfileId(s);
        if (!s.empty() && std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
    };
    if (!who.explicitId.empty()) {
        add(who.explicitId);
        return out;
    }
    if (!who.steamAppId.empty()) {
        add("steam_" + who.steamAppId);
        add(who.steamAppId);
    }
    add(who.flatpakId);
    std::string exe = who.exe;
    if (auto s = exe.rfind('/'); s != std::string::npos) exe = exe.substr(s + 1);
    if (exe.size() > 4) {
        std::string tail = exe.substr(exe.size() - 4);
        std::transform(tail.begin(), tail.end(), tail.begin(), ::tolower);
        if (tail == ".exe") exe.resize(exe.size() - 4);
    }
    add(exe);
    return out;
}

std::string sectionsToIni(const std::map<std::string, std::map<std::string, std::string>>& s)
{
    std::ostringstream o;
    // Root (pre-section) keys first, then named sections.
    if (auto it = s.find(""); it != s.end())
        for (auto& [k, v] : it->second) o << k << " = " << v << "\n";
    for (auto& [sec, kv] : s) {
        if (sec.empty()) continue;
        o << "[" << sec << "]\n";
        for (auto& [k, v] : kv) o << k << " = " << v << "\n";
    }
    return o.str();
}

Config mergeProfile(const Config& base, const Config& profile, std::vector<std::string>* warnings)
{
    auto sections = base.sections;
    std::vector<std::string> add, remove;
    for (auto& [sec, kv] : profile.sections) {
        auto& dst = sections[sec];
        for (auto& [k, v] : kv) {
            if (sec == "general" && k == "chain_add") add = splitList(v);
            else if (sec == "general" && k == "chain_remove") remove = splitList(v);
            else dst[k] = v;
        }
    }
    if (!add.empty() || !remove.empty()) {
        std::vector<std::string> chain;
        if (auto g = sections.find("general"); g != sections.end())
            if (auto c = g->second.find("chain"); c != g->second.end()) chain = splitList(c->second);
        for (auto& a : add)
            if (std::find(chain.begin(), chain.end(), a) == chain.end()) chain.push_back(a);
        std::erase_if(chain, [&](const std::string& n) {
            return std::find(remove.begin(), remove.end(), n) != remove.end();
        });
        std::string joined;
        for (auto& n : chain) joined += (joined.empty() ? "" : ", ") + n;
        sections["general"]["chain"] = joined;
    }
    Config merged = parseConfig(sectionsToIni(sections), warnings);
    // Keep env overrides already applied to the base (REFRAKT_FPS_LIMIT /
    // REFRAKT_LOW_LATENCY) unless the profile sets those keys itself.
    auto profHas = [&](const char* k) {
        auto g = profile.sections.find("general");
        return g != profile.sections.end() && g->second.count(k);
    };
    if (!profHas("fps_limit") || std::getenv("REFRAKT_FPS_LIMIT")) merged.fpsLimit = base.fpsLimit;
    if (!profHas("low_latency") || std::getenv("REFRAKT_LOW_LATENCY")) merged.lowLatency = base.lowLatency;
    return merged;
}

// ---------------------------------------------------------------------------

LayeredConfigWatcher::LayeredConfigWatcher(std::string basePath, std::vector<std::string> profileIds,
                                           std::chrono::milliseconds interval)
    : base_(std::move(basePath), interval), ids_(std::move(profileIds)), dir_(profileDir()),
      interval_(interval)
{
    profilePath_ = pickProfile();
    if (!profilePath_.empty()) profile_ = std::make_unique<ConfigWatcher>(profilePath_, interval);
    remerge();
    lastCheck_ = std::chrono::steady_clock::now();
}

std::string LayeredConfigWatcher::pickProfile() const
{
    for (auto& id : ids_) {
        std::string p = dir_ + "/" + id + ".ini";
        if (fileExists(p)) return p;
    }
    return {};
}

void LayeredConfigWatcher::remerge()
{
    warnings_ = base_.warnings();
    if (profile_) {
        std::vector<std::string> w;
        merged_ = mergeProfile(base_.current(), profile_->current(), &w);
        for (auto& m : profile_->warnings()) warnings_.push_back("profile: " + m);
        desc_ = base_.path() + " + profile " + profilePath_;
    } else {
        merged_ = base_.current();
        desc_ = base_.path();
    }
}

bool LayeredConfigWatcher::poll() { return poll(std::chrono::steady_clock::now()); }

bool LayeredConfigWatcher::poll(std::chrono::steady_clock::time_point now)
{
    bool changed = base_.poll(now);
    if (now - lastCheck_ >= interval_) {
        lastCheck_ = now;
        // A profile file may appear/disappear while the game runs.
        std::string p = pickProfile();
        if (p != profilePath_) {
            profilePath_ = p;
            profile_ = p.empty() ? nullptr : std::make_unique<ConfigWatcher>(p, interval_);
            if (!p.empty()) log(Level::Info, "config: using profile %s", p.c_str());
            changed = true;
        } else if (profile_ && profile_->poll(now)) {
            changed = true;
        }
    }
    if (!changed) return false;
    Config before = merged_;
    remerge();
    return !(before == merged_);
}

bool LayeredConfigWatcher::forceReload()
{
    base_.forceReload();
    if (profile_) profile_->forceReload();
    Config before = merged_;
    remerge();
    return !(before == merged_);
}

}  // namespace refrakt
