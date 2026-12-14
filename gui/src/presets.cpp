// SPDX-License-Identifier: MIT-0
#include "presets.h"

#include <algorithm>
#include <cctype>
#include <charconv>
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
                  c == ' ' || c == '_' || c == '-' || c == '.' || c == '(' || c == ')';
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

static const std::pair<const char*, const char*> kRetired[] = {
    {"Photoreal", "Bodycam"},       {"Realism", "Natural"},     {"Realism-DLSS5", "Natural"},
    {"Cinematic-GI", "Cinematic"},  {"Film", "Cinematic"},      {"Competitive", "Performance"},
    {"Sharp", "Performance"},
};

static std::string lowerCopy(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string retiredPresetTarget(const std::string& name) {
    const std::string l = lowerCopy(name);
    for (const auto& [o, n] : kRetired)
        if (lowerCopy(o) == l) return n;
    return {};
}

bool hiddenPreset(const std::string& name) { return name == "Debug"; }

// Shipped presets of one dir without stale copies of retired looks.
static std::vector<std::string> listShipped(const std::string& dir) {
    std::vector<std::string> out;
    for (auto& n : listPresets(dir))
        if (retiredPresetTarget(n).empty()) out.push_back(n);
    return out;
}

std::vector<std::string> listAllPresets() {
    std::vector<std::string> out = listPresets();
    for (const auto& dir : systemPresetsDirs())
        for (auto& n : listShipped(dir))
            if (std::find(out.begin(), out.end(), n) == out.end()) out.push_back(n);
    std::sort(out.begin(), out.end());
    return out;
}

std::optional<IniDoc> loadAnyPreset(const std::string& name) {
    // Built-ins first: a user file under a built-in name (older panels saved
    // such shadow copies) no longer overrides the shipped look.
    const bool retired = !retiredPresetTarget(name).empty();
    if (!retired)
        for (const auto& dir : systemPresetsDirs())
            if (auto p = loadPreset(name, dir)) return p;
    if (auto p = loadPreset(name)) return p;
    // A merged look: the user's own file of that name above, else the replacement.
    if (retired) return loadAnyPreset(retiredPresetTarget(name));
    return std::nullopt;
}

bool deletePreset(const std::string& name, const std::string& dir) {
    if (!validPresetName(name)) return false;
    std::error_code ec;
    return fs::remove(dir + "/" + name + ".ini", ec);
}

// ---- built-in looks and the save rules ------------------------------------------

static std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::string trim(const std::string& s) {
    const size_t b = s.find_first_not_of(" \t");
    if (b == std::string::npos) return {};
    return s.substr(b, s.find_last_not_of(" \t") - b + 1);
}

std::vector<std::string> builtinPresets() {
    std::vector<std::string> out{kNonePreset};
    for (const auto& dir : systemPresetsDirs())
        for (auto& n : listShipped(dir))
            if (std::find(out.begin(), out.end(), n) == out.end()) out.push_back(n);
    std::sort(out.begin(), out.end());
    return out;
}

std::string builtinMatch(const std::string& name, const std::vector<std::string>& builtins) {
    const std::string l = lower(trim(name));
    if (l == lower(kNonePreset)) return kNonePreset;
    for (const auto& b : builtins)
        if (lower(b) == l) return b;
    return {};
}

SaveCheck checkSaveName(const std::string& rawName, const std::vector<std::string>& userPresets,
                        const std::vector<std::string>& builtins) {
    SaveCheck c;
    const std::string name = trim(rawName);
    if (name.empty()) return c;  // nothing typed yet: no message, Save off
    if (!validPresetName(name)) {
        c.message = "Use letters, digits, spaces and _ - . ( ) only";
        return c;
    }
    if (auto b = builtinMatch(name, builtins); !b.empty()) {
        c.message = b + " is a built-in look: choose another name";
        return c;
    }
    c.ok = true;
    for (const auto& u : userPresets)
        if (lower(u) == lower(name)) {
            c.overwrite = true;
            c.existing = u;
            c.message = "Will replace " + u;
            break;
        }
    return c;
}

std::string defaultSaveName(const std::string& current, bool currentIsBuiltin) {
    if (current.empty()) return {};
    if (!currentIsBuiltin) return current;
    std::string n = current + " (custom)";
    return n.size() > 64 ? n.substr(0, 64) : n;
}

bool saveUserPreset(const IniDoc& config, const std::string& rawName, const std::vector<std::string>& builtins,
                    const std::string& dir) {
    const std::string name = trim(rawName);
    const SaveCheck c = checkSaveName(name, listPresets(dir), builtins);
    if (!c.ok) return false;
    if (!savePreset(config, name, dir)) return false;
    if (c.overwrite && c.existing != name) deletePreset(c.existing, dir);
    return true;
}

// ---- optional heavy parts ---------------------------------------------------------

static std::vector<std::string> commaList(const std::string& v) {
    std::vector<std::string> out;
    size_t b = 0;
    while (b <= v.size()) {
        size_t e = v.find(',', b);
        if (e == std::string::npos) e = v.size();
        std::string item = v.substr(b, e - b);
        const size_t f = item.find_first_not_of(" \t");
        if (f != std::string::npos) out.push_back(item.substr(f, item.find_last_not_of(" \t") - f + 1));
        b = e + 1;
    }
    return out;
}

std::vector<std::pair<int, double>> parseOptionCost(const std::string& text) {
    std::vector<std::pair<int, double>> out;
    for (const auto& item : commaList(text)) {
        // "<num>p <ms> ms" or "<num>K <ms> ms"
        size_t i = 0;
        int num = 0;
        while (i < item.size() && std::isdigit(static_cast<unsigned char>(item[i]))) num = num * 10 + (item[i++] - '0');
        if (i == 0 || i >= item.size()) continue;
        const char unit = static_cast<char>(std::tolower(static_cast<unsigned char>(item[i++])));
        if (unit != 'p' && unit != 'k') continue;
        int h = num;
        if (unit == 'k') h = num == 4 ? 2160 : num == 8 ? 4320 : num == 2 ? 1440 : num == 5 ? 2880 : num * 540;
        while (i < item.size() && (item[i] == ' ' || item[i] == '\t')) ++i;
        double ms = 0;  // from_chars: not affected by LC_NUMERIC
        const auto r = std::from_chars(item.data() + i, item.data() + item.size(), ms);
        if (r.ec != std::errc() || std::string(r.ptr, item.data() + item.size()).find("ms") == std::string::npos)
            continue;
        out.emplace_back(h, ms);
    }
    return out;
}

double costForHeight(const std::vector<std::pair<int, double>>& costs, int height) {
    if (costs.empty()) return -1.0;
    const int h = height > 0 ? height : 1080;
    const std::pair<int, double>* best = nullptr;
    for (const auto& c : costs) {
        if (!best) { best = &c; continue; }
        const int d = std::abs(c.first - h), bd = std::abs(best->first - h);
        if (d < bd || (d == bd && c.first < best->first)) best = &c;
    }
    return best->second;
}

std::vector<PresetOption> presetOptions(const IniDoc& preset) {
    std::vector<PresetOption> out;
    for (const auto& id : commaList(preset.get("preset", "optional", ""))) {
        PresetOption o;
        o.id = id;
        o.label = preset.get("preset", "label." + id, id);
        for (auto n : commaList(preset.get("preset", "needs." + id, ""))) o.needs.push_back(lowerCopy(n));
        const std::string d = lowerCopy(preset.get("preset", "default." + id, "0"));
        o.def = d == "1" || d == "true" || d == "yes" || d == "on";
        o.fallback = preset.get("preset", "fallback." + id, "");
        o.cost = preset.get("preset", "cost." + id, "");
        o.costs = parseOptionCost(o.cost);
        out.push_back(std::move(o));
    }
    return out;
}

std::string resolveOption(const std::string& name, const std::vector<PresetOption>& opts) {
    std::string l = lowerCopy(name);
    const size_t f = l.find_first_not_of(" \t");
    if (f == std::string::npos) return {};
    l = l.substr(f, l.find_last_not_of(" \t") - f + 1);
    for (const auto& o : opts) {
        const std::string id = lowerCopy(o.id);
        if (l == id || "refrakt_" + l == id) return o.id;
    }
    return {};
}

std::vector<std::string> retiredPresetOptions(const std::string& name) {
    const std::string l = lowerCopy(name);
    if (l == "realism-dlss5") return {"dlss5"};
    if (l == "cinematic-gi") return {"refrakt_ssgi"};
    return {};
}

std::string optionUnavailableReason(const PresetOption& o, const OptionCaps& caps) {
    for (const auto& n : o.needs) {
        if (n == "nvidia" && !caps.nvidia) return "needs an NVIDIA GPU";
        if (n == "dlss5" && !caps.nvidia) return "needs an NVIDIA GPU";
        if (n == "dlss5" && !caps.dlss5) return "needs the DLSS 5 runtime";
        if (n == "depth" && !caps.depth) return "needs depth (AI depth off)";
    }
    return {};
}

std::set<std::string> enabledOptions(const std::vector<PresetOption>& opts,
                                     const std::optional<std::string>& remembered, const OptionCaps& caps,
                                     const std::vector<std::string>& with, const std::vector<std::string>& without) {
    std::set<std::string> on;
    if (remembered) {
        for (const auto& n : commaList(*remembered)) {
            const std::string id = resolveOption(n, opts);
            if (!id.empty()) on.insert(id);
        }
    } else {
        for (const auto& o : opts)
            if (o.def) on.insert(o.id);
    }
    for (const auto& o : opts)
        if (!optionUnavailableReason(o, caps).empty()) on.erase(o.id);
    for (const auto& n : with) {
        const std::string id = resolveOption(n, opts);
        if (!id.empty()) on.insert(id);
    }
    for (const auto& n : without) on.erase(resolveOption(n, opts));
    return on;
}

std::vector<std::string> effectiveChain(const std::vector<std::string>& chain,
                                        const std::vector<PresetOption>& opts,
                                        const std::set<std::string>& enabled) {
    std::vector<std::string> out;
    auto add = [&out](const std::string& e) {
        if (std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
    };
    for (const auto& e : chain) {
        auto it = std::find_if(opts.begin(), opts.end(), [&e](const PresetOption& o) { return o.id == e; });
        if (it != opts.end() && !enabled.count(e)) {
            if (!it->fallback.empty()) add(it->fallback);
            continue;
        }
        add(e);
    }
    return out;
}

std::vector<std::string> presetChain(const IniDoc& preset, const std::set<std::string>& enabled) {
    const auto chain = commaList(preset.get("general", "chain", ""));
    const auto opts = presetOptions(preset);
    return opts.empty() ? chain : effectiveChain(chain, opts, enabled);
}

void applyPreset(IniDoc& config, const IniDoc& preset, const std::set<std::string>& enabled) {
    applyPreset(config, preset);
    if (presetOptions(preset).empty()) return;
    std::string v;
    for (const auto& e : presetChain(preset, enabled)) v += (v.empty() ? "" : ", ") + e;
    config.set("general", "chain", v);
}

}  // namespace refrakt::panel
