// SPDX-License-Identifier: MIT-0
#include "presets.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace fs = std::filesystem;

namespace refrakt::panel {

static std::string env(const char* k) {
    const char* v = std::getenv(k);
    return v && *v ? std::string(v) : std::string();
}

std::string configPath() {
    if (auto p = env("REFRAKT_CONFIG"); !p.empty()) return p;
    if (auto x = env("XDG_CONFIG_HOME"); !x.empty()) return x + "/refrakt/refrakt.ini";
    return env("HOME") + "/.config/refrakt/refrakt.ini";
}

std::string presetsDir() {
    return fs::path(configPath()).parent_path().append("presets").string();
}

bool validPresetName(const std::string& name) {
    if (name.empty() || name.size() > 64 || name[0] == '.') return false;
    for (char c : name) {
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                  c == ' ' || c == '_' || c == '-' || c == '.';
        if (!ok) return false;
    }
    return true;
}

std::vector<std::string> listPresets(const std::string& dir) {
    std::vector<std::string> out;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (!e.is_regular_file(ec) || e.path().extension() != ".ini") continue;
        std::string n = e.path().stem().string();
        if (validPresetName(n)) out.push_back(n);
    }
    std::sort(out.begin(), out.end());
    return out;
}

static bool isEffectSection(const std::string& s) { return s.rfind("effect.", 0) == 0; }

IniDoc presetFromConfig(const IniDoc& config, const std::string& name) {
    IniDoc p("; refrakt preset \"" + name + "\" (written by refrakt-panel)\n");
    p.set("general", "order", config.get("general", "order", "auto"));
    p.set("general", "chain", config.get("general", "chain", ""));
    if (auto l = config.get("panel", "list")) p.set("panel", "list", *l);
    for (const auto& s : config.sections()) {
        if (!isEffectSection(s)) continue;
        for (const auto& k : config.keys(s)) p.set(s, k, *config.get(s, k));
    }
    return p;
}

void applyPreset(IniDoc& config, const IniDoc& preset) {
    if (auto o = preset.get("general", "order")) config.set("general", "order", *o);
    config.set("general", "chain", preset.get("general", "chain", ""));
    if (auto l = preset.get("panel", "list"))
        config.set("panel", "list", *l);
    else
        config.remove("panel", "list");
    for (const auto& s : config.sections())
        if (isEffectSection(s)) config.removeSection(s);
    for (const auto& s : preset.sections()) {
        if (!isEffectSection(s)) continue;
        for (const auto& k : preset.keys(s)) config.set(s, k, *preset.get(s, k));
    }
    // Imported ReShade presets (`refrakt preset import`) carry [fx] defines and
    // search paths: defines replace the current ones, paths are added (same
    // rule as the CLI's apply_preset). Presets without [fx] leave it alone.
    const auto fxKeys = preset.keys("fx");
    if (fxKeys.empty()) return;
    for (const auto& k : config.keys("fx"))
        if (k == "defines" || k.rfind("defines.", 0) == 0) config.remove("fx", k);
    for (const auto& k : fxKeys) {
        std::string v = *preset.get("fx", k);
        if (k == "search_paths" || k == "texture_paths") {
            auto split = [](const std::string& list) {
                std::vector<std::string> out;
                size_t b = 0;
                while (b <= list.size()) {
                    size_t e = list.find(',', b);
                    if (e == std::string::npos) e = list.size();
                    std::string item = list.substr(b, e - b);
                    const size_t f = item.find_first_not_of(" \t");
                    if (f != std::string::npos) out.push_back(item.substr(f, item.find_last_not_of(" \t") - f + 1));
                    b = e + 1;
                }
                return out;
            };
            auto merged = split(config.get("fx", k, ""));
            for (const auto& item : split(v))
                if (std::find(merged.begin(), merged.end(), item) == merged.end()) merged.push_back(item);
            v.clear();
            for (const auto& item : merged) v += (v.empty() ? "" : ", ") + item;
        }
        config.set("fx", k, v);
    }
}

bool readFile(const std::string& path, std::string* out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    *out = ss.str();
    return true;
}

bool writeFileAtomic(const std::string& path, const std::string& data) {
    std::error_code ec;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::string tmp = path + ".tmp." + std::to_string(::getpid());
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f << data;
        f.flush();
        if (!f) {
            fs::remove(tmp, ec);
            return false;
        }
    }
    fs::rename(tmp, p, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }
    return true;
}

bool savePreset(const IniDoc& config, const std::string& name, const std::string& dir) {
    if (!validPresetName(name)) return false;
    return writeFileAtomic(dir + "/" + name + ".ini", presetFromConfig(config, name).text());
}

std::optional<IniDoc> loadPreset(const std::string& name, const std::string& dir) {
    if (!validPresetName(name)) return std::nullopt;
    std::string text;
    if (!readFile(dir + "/" + name + ".ini", &text)) return std::nullopt;
    return IniDoc(text);
}

#ifndef REFRAKT_PRESETS_DIR
#define REFRAKT_PRESETS_DIR "/usr/local/share/refrakt/presets"
#endif

std::vector<std::string> systemPresetsDirs() {
    std::vector<std::string> d;
    std::string e = env("REFRAKT_PRESETS_DIR");
    for (size_t p = 0; !e.empty() && p <= e.size();) {
        size_t q = e.find(':', p);
        if (q == std::string::npos) q = e.size();
        if (q > p) d.push_back(e.substr(p, q - p));
        p = q + 1;
    }
    if (auto x = env("XDG_DATA_HOME"); !x.empty()) d.push_back(x + "/refrakt/presets");
    else if (auto h = env("HOME"); !h.empty()) d.push_back(h + "/.local/share/refrakt/presets");
    d.push_back(REFRAKT_PRESETS_DIR);
    if (d.back() != "/usr/share/refrakt/presets") d.push_back("/usr/share/refrakt/presets");
    return d;
}

std::vector<std::string> listAllPresets() {
    std::vector<std::string> out = listPresets();
    for (const auto& dir : systemPresetsDirs())
        for (auto& n : listPresets(dir))
            if (std::find(out.begin(), out.end(), n) == out.end()) out.push_back(n);
    std::sort(out.begin(), out.end());
    return out;
}

std::optional<IniDoc> loadAnyPreset(const std::string& name) {
    if (auto p = loadPreset(name)) return p;
    for (const auto& dir : systemPresetsDirs())
        if (auto p = loadPreset(name, dir)) return p;
    return std::nullopt;
}

bool deletePreset(const std::string& name, const std::string& dir) {
    if (!validPresetName(name)) return false;
    std::error_code ec;
    return fs::remove(dir + "/" + name + ".ini", ec);
}

}  // namespace refrakt::panel
