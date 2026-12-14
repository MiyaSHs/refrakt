// SPDX-License-Identifier: MIT-0
#include <refrakt/cnum.h>
#include <refrakt/config.h>
#include <refrakt/log.h>

#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include <sys/stat.h>

namespace refrakt {
namespace {

std::string_view trim(std::string_view s)
{
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

std::string lower(std::string_view s)
{
    std::string r(s);
    for (auto& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return r;
}

// Strip inline comment: ';' or '#' at start or preceded by whitespace.
std::string_view stripComment(std::string_view s)
{
    for (size_t i = 0; i < s.size(); ++i) {
        if ((s[i] == ';' || s[i] == '#') &&
            (i == 0 || std::isspace(static_cast<unsigned char>(s[i - 1]))))
            return s.substr(0, i);
    }
    return s;
}

bool parseFloat(std::string_view v, double* out)
{
    v = trim(v);
    if (v.empty()) return false;
    double d = 0;
    if (!parseDoubleFull(v, &d)) return false;  // locale-independent (refrakt/cnum.h)
    *out = d;
    return true;
}

void warn(std::vector<std::string>* w, int line, const std::string& msg)
{
    if (w) w->push_back("config line " + std::to_string(line) + ": " + msg);
}

}  // namespace

bool parseBool(std::string_view v, bool* out)
{
    const std::string l = lower(trim(v));
    if (l == "true" || l == "on" || l == "yes" || l == "1") { *out = true; return true; }
    if (l == "false" || l == "off" || l == "no" || l == "0") { *out = false; return true; }
    return false;
}

std::vector<std::string> splitList(std::string_view v)
{
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&] {
        auto t = trim(cur);
        if (!t.empty()) out.emplace_back(t);
        cur.clear();
    };
    for (char c : v) {
        if (c == ',' || std::isspace(static_cast<unsigned char>(c))) flush();
        else cur += c;
    }
    flush();
    return out;
}

std::optional<std::string> Config::get(const std::string& section, const std::string& key) const
{
    auto s = sections.find(section);
    if (s == sections.end()) return std::nullopt;
    auto k = s->second.find(key);
    if (k == s->second.end()) return std::nullopt;
    return k->second;
}

Config parseConfig(std::string_view text, std::vector<std::string>* warnings)
{
    Config c;
    std::string section, rawEffect;
    int lineNo = 0;
    while (!text.empty()) {
        size_t nl = text.find('\n');
        std::string_view line = text.substr(0, nl);
        text = nl == std::string_view::npos ? std::string_view{} : text.substr(nl + 1);
        ++lineNo;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        line = trim(stripComment(trim(line)));
        if (line.empty()) continue;
        if (line.front() == '[') {
            if (line.back() != ']') {
                warn(warnings, lineNo, "malformed section header");
                continue;
            }
            const std::string_view raw = trim(line.substr(1, line.size() - 2));
            section = lower(raw);
            // fx effect names are case-sensitive (fx:Path/File.fx:Technique): params
            // are also stored under the name as written.
            rawEffect = section.rfind("effect.", 0) == 0 ? std::string(raw.substr(7)) : std::string();
            c.sections[section];
            continue;
        }
        size_t eq = line.find('=');
        if (eq == std::string_view::npos) {
            warn(warnings, lineNo, "expected key = value");
            continue;
        }
        const std::string key = lower(trim(line.substr(0, eq)));
        std::string_view val = trim(line.substr(eq + 1));
        if (val.size() >= 2 && (val.front() == '"' || val.front() == '\'') && val.back() == val.front())
            val = val.substr(1, val.size() - 2);
        if (key.empty()) {
            warn(warnings, lineNo, "empty key");
            continue;
        }
        c.sections[section][key] = std::string(val);

        if (section == "general") {
            if (key == "enabled") {
                if (!parseBool(val, &c.enabled)) warn(warnings, lineNo, "enabled: expected bool");
            } else if (key == "order") {
                const auto l = lower(val);
                if (l == "auto") c.manualOrder = false;
                else if (l == "manual") c.manualOrder = true;
                else warn(warnings, lineNo, "order: expected auto|manual");
            } else if (key == "chain") {
                c.chain = splitList(val);
            } else if (key == "fps_limit") {
                double d;
                if (parseFloat(val, &d) && d >= 0) c.fpsLimit = d;
                else warn(warnings, lineNo, "fps_limit: expected number >= 0");
            } else if (key == "low_latency") {
                const auto l = lower(val);
                if (l == "off" || l == "false" || l == "0") c.lowLatency = LowLatency::Off;
                else if (l == "auto") c.lowLatency = LowLatency::Auto;
                else if (l == "limiter") c.lowLatency = LowLatency::Limiter;
                else if (l == "nv_sleep") c.lowLatency = LowLatency::NvSleep;
                else warn(warnings, lineNo, "low_latency: expected auto|off|limiter|nv_sleep");
            } else if (key == "smooth_motion") {
                if (!parseBool(val, &c.smoothMotion)) warn(warnings, lineNo, "smooth_motion: expected bool");
            }
        } else if (section.rfind("effect.", 0) == 0 && section.size() > 7) {
            const std::string eff = section.substr(7);
            double d;
            bool b;
            float f = 0;
            if (parseFloat(val, &d)) f = static_cast<float>(d);
            else if (parseBool(val, &b)) f = b ? 1.f : 0.f;
            else {
                warn(warnings, lineNo, "[" + section + "] " + key + ": expected number or bool");
                continue;
            }
            c.effectParams[eff][key] = f;
            if (!rawEffect.empty() && rawEffect != eff) c.effectParams[rawEffect][key] = f;
        }
    }
    return c;
}

std::string defaultConfigPath()
{
    if (const char* p = std::getenv("REFRAKT_CONFIG"); p && p[0]) return p;
    if (const char* x = std::getenv("XDG_CONFIG_HOME"); x && x[0])
        return std::string(x) + "/refrakt/refrakt.ini";
    const char* home = std::getenv("HOME");
    return std::string(home ? home : "") + "/.config/refrakt/refrakt.ini";
}

namespace {
// Per-run overrides set by `refrakt run --fps N / --low-latency MODE`.
Config withEnvOverrides(Config c)
{
    if (const char* f = std::getenv("REFRAKT_FPS_LIMIT"); f && f[0]) {
        double d;
        if (parseFloat(f, &d) && d >= 0) c.fpsLimit = d;
    }
    if (const char* l = std::getenv("REFRAKT_LOW_LATENCY"); l && l[0]) {
        const auto v = lower(l);
        if (v == "off" || v == "false" || v == "0") c.lowLatency = LowLatency::Off;
        else if (v == "auto") c.lowLatency = LowLatency::Auto;
        else if (v == "limiter") c.lowLatency = LowLatency::Limiter;
        else if (v == "nv_sleep") c.lowLatency = LowLatency::NvSleep;
    }
    return c;
}
}  // namespace

std::optional<Config> loadConfigFile(const std::string& path, std::vector<std::string>* warnings)
{
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return withEnvOverrides(Config{});
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::nullopt;
    std::stringstream ss;
    ss << f.rdbuf();
    return withEnvOverrides(parseConfig(ss.str(), warnings));
}

ConfigWatcher::ConfigWatcher(std::string path, std::chrono::milliseconds interval)
    : path_(std::move(path)), interval_(interval)
{
    reload();
    lastCheck_ = std::chrono::steady_clock::now();
}

bool ConfigWatcher::reload()
{
    struct stat st;
    exists_ = ::stat(path_.c_str(), &st) == 0;
    if (exists_) {
        mtime_ = st.st_mtim;
        size_ = static_cast<long long>(st.st_size);
    } else {
        mtime_ = {};
        size_ = -1;
    }
    std::vector<std::string> w;
    auto c = loadConfigFile(path_, &w);
    if (!c) {
        log(Level::Warn, "config: cannot read %s, keeping previous config", path_.c_str());
        return false;
    }
    for (const auto& m : w) log(Level::Warn, "%s", m.c_str());
    warnings_ = std::move(w);
    bool changed = !(*c == config_);
    config_ = std::move(*c);
    return changed;
}

bool ConfigWatcher::forceReload() { return reload(); }

bool ConfigWatcher::poll() { return poll(std::chrono::steady_clock::now()); }

bool ConfigWatcher::poll(std::chrono::steady_clock::time_point now)
{
    if (now - lastCheck_ < interval_) return false;
    lastCheck_ = now;
    struct stat st;
    bool ex = ::stat(path_.c_str(), &st) == 0;
    if (ex == exists_ && (!ex || (st.st_mtim.tv_sec == mtime_.tv_sec &&
                                  st.st_mtim.tv_nsec == mtime_.tv_nsec &&
                                  static_cast<long long>(st.st_size) == size_)))
        return false;
    bool changed = reload();
    if (changed) log(Level::Info, "config: reloaded %s", path_.c_str());
    return changed;
}

}  // namespace refrakt
