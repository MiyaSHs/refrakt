// SPDX-License-Identifier: MIT-0
// effects.json parsing, SPIR-V lookup, generic effect registration.
#include "json.h"

#include <refrakt/effect.h>
#include <refrakt/log.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>

#include <sys/stat.h>

#ifndef REFRAKT_DATADIR
#define REFRAKT_DATADIR "/usr/local/share/refrakt"
#endif

namespace refrakt {
namespace {

bool fileExists(const std::string& p)
{
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool strList(const json::Value* v, std::vector<std::string>* out, std::string* err, const char* key)
{
    if (!v || v->type == json::Value::Null) return true;
    if (v->isStr()) { out->push_back(v->s); return true; }  // tolerate a single string
    if (!v->isArr()) { *err = std::string(key) + " must be an array"; return false; }
    for (const auto& e : v->a) {
        if (!e.isStr()) { *err = std::string(key) + " entries must be strings"; return false; }
        out->push_back(e.s);
    }
    return true;
}

bool parseEntry(const json::Value& e, GenericEffectDesc* d, std::string* err)
{
    if (!e.isObj()) { *err = "entry is not an object"; return false; }
    const auto* name = e.get("name");
    if (!name || !name->isStr() || name->s.empty()) { *err = "missing name"; return false; }
    d->info.name = name->s;
    const auto* stage = e.get("stage");
    if (!stage || !stage->isStr()) { *err = d->info.name + ": missing stage"; return false; }
    auto st = parseStage(stage->s);
    if (!st) { *err = d->info.name + ": unknown stage " + stage->s; return false; }
    d->info.stage = *st;
    if (const auto* nat = e.get("native"); nat && nat->isBool()) d->native = nat->b;
    const auto* shader = e.get("shader");
    if (!d->native && (!shader || !shader->isStr() || shader->s.empty())) {
        *err = d->info.name + ": missing shader";
        return false;
    }
    if (shader && shader->isStr()) d->shader = shader->s;
    std::string sub;
    if (!strList(e.get("needs"), &d->info.needs, &sub, "needs") ||
        !strList(e.get("before"), &d->info.before, &sub, "before") ||
        !strList(e.get("after"), &d->info.after, &sub, "after")) {
        *err = d->info.name + ": " + sub;
        return false;
    }
    if (const auto* on = e.get("optionalNeeds"); on && on->type != json::Value::Null) {
        if (!on->isObj()) { *err = d->info.name + ": optionalNeeds must be an object"; return false; }
        for (const auto& m : on->o) {
            if (!m.second.isStr()) { *err = d->info.name + ": optionalNeeds values must be strings"; return false; }
            d->info.optionalNeeds.emplace_back(m.first, m.second.s);
        }
    }
    if (const auto* rs = e.get("resolutionScale"); rs && rs->isNum()) {
        float s = static_cast<float>(rs->n);
        if (!(s > 0.f && s <= 1.f)) s = std::clamp(std::isfinite(s) ? s : 1.f, 0.0625f, 1.f);
        d->info.resolutionScale = s;
    }
    if (const auto* ms = e.get("minScale"); ms && ms->isNum() && std::isfinite(ms->n))
        d->info.minScale = std::clamp(static_cast<float>(ms->n), 0.125f, 1.f);
    if (const auto* im = e.get("importance"); im && im->isNum() && std::isfinite(im->n))
        d->info.importance = static_cast<int>(im->n);
    if (const auto* up = e.get("upsample"); up && up->isStr()) {
        if (up->s == "delta") d->upsampleMode = 0;
        else if (up->s == "ratio") d->upsampleMode = 1;
        else if (up->s == "replace") d->upsampleMode = 2;
        else { *err = d->info.name + ": unknown upsample " + up->s; return false; }
    }
    if (const auto* bs = e.get("bindings"); bs && bs->isObj()) {
        static const char* kNames[4] = {"uDepth", "uMotion", "uHudMask", "uSource"};
        for (const auto& m : bs->o) {
            int idx = -1;
            for (int i = 0; i < 4; ++i)
                if (m.first == kNames[i]) idx = i;
            if (idx < 0 || !m.second.isStr()) { *err = d->info.name + ": bad binding " + m.first; return false; }
            d->sources[idx] = m.second.s;
        }
    }
    if (const auto* ic = e.get("inputCopy"); ic && ic->isBool()) d->inputCopy = ic->b;
    if (const auto* wg = e.get("workgroup"); wg && wg->isArr()) {
        for (size_t i = 0; i < 2 && i < wg->a.size(); ++i)
            if (wg->a[i].isNum() && wg->a[i].n >= 1) d->workgroup[i] = static_cast<uint32_t>(wg->a[i].n);
        if (wg->a.size() == 1) d->workgroup[1] = 1;
    }
    if (const auto* ps = e.get("params"); ps && ps->isArr()) {
        for (const auto& p : ps->a) {
            if (!p.isObj()) continue;
            ParamDesc pd;
            const auto* pn = p.get("name");
            if (!pn || !pn->isStr()) { *err = d->info.name + ": param without name"; return false; }
            pd.name = pn->s;
            if (const auto* t = p.get("type"); t && t->isStr()) {
                std::string l;
                for (char c : t->s) l += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (l == "float") pd.type = ParamDesc::Float;
                else if (l == "int") pd.type = ParamDesc::Int;
                else if (l == "bool") pd.type = ParamDesc::Bool;
                else if (l == "color") pd.type = ParamDesc::Color;
            }
            auto num = [&](const char* k, float def) {
                const auto* v = p.get(k);
                if (v && v->isNum()) return static_cast<float>(v->n);
                if (v && v->type == json::Value::Bool) return v->b ? 1.f : 0.f;
                return def;
            };
            pd.min = num("min", 0.f);
            pd.max = num("max", pd.type == ParamDesc::Bool ? 1.f : 1.f);
            pd.def = num("def", pd.min);
            if (const auto* l = p.get("label"); l && l->isStr()) pd.label = l->s;
            else pd.label = pd.name;
            d->info.params.push_back(std::move(pd));
        }
        if (!d->native && d->info.params.size() > kMaxGenericParams)  // native effects take any number
            log(Level::Warn, "effects.json: %s has %zu params, only 16 reach the shader",
                d->info.name.c_str(), d->info.params.size());
    }
    return true;
}

std::string readFile(const std::string& path, bool* ok)
{
    std::ifstream f(path, std::ios::binary);
    *ok = static_cast<bool>(f);
    std::stringstream ss;
    if (f) ss << f.rdbuf();
    return ss.str();
}

}  // namespace

std::vector<GenericEffectDesc> parseEffectsJson(std::string_view text, std::vector<std::string>* errors)
{
    std::vector<GenericEffectDesc> out;
    std::string err;
    auto doc = json::parse(text, &err);
    if (!doc) {
        if (errors) errors->push_back("effects.json: " + err);
        return out;
    }
    const json::Value* arr = &*doc;
    if (doc->isObj()) arr = doc->get("effects");
    if (!arr || !arr->isArr()) {
        if (errors) errors->push_back("effects.json: expected an array of effects");
        return out;
    }
    std::set<std::string> seen;
    for (const auto& e : arr->a) {
        GenericEffectDesc d;
        std::string e2;
        if (!parseEntry(e, &d, &e2)) {
            if (errors) errors->push_back("effects.json: " + e2);
            continue;
        }
        if (!seen.insert(d.info.name).second) {
            if (errors) errors->push_back("effects.json: duplicate " + d.info.name);
            continue;
        }
        out.push_back(std::move(d));
    }
    return out;
}

std::optional<std::string> findSpirv(const std::string& dir, const std::string& shader)
{
    std::string base = dir.empty() ? shader : dir + "/" + shader;
    if (fileExists(base + ".spv")) return base + ".spv";
    if (auto dot = shader.rfind('.'); dot != std::string::npos) {
        std::string stem = (dir.empty() ? "" : dir + "/") + shader.substr(0, dot) + ".spv";
        if (fileExists(stem)) return stem;
    }
    if (shader.size() > 4 && shader.ends_with(".spv") && fileExists(base)) return base;
    // also <dir>/spv/<shader>.spv
    std::string sub = dir + "/spv/" + shader + ".spv";
    if (!dir.empty() && fileExists(sub)) return sub;
    return std::nullopt;
}

std::optional<std::vector<uint32_t>> readSpirvFile(const std::string& path)
{
    bool ok;
    std::string bytes = readFile(path, &ok);
    if (!ok || bytes.size() < 20 || bytes.size() % 4) return std::nullopt;
    std::vector<uint32_t> words(bytes.size() / 4);
    std::memcpy(words.data(), bytes.data(), bytes.size());
    if (words[0] != 0x07230203u) return std::nullopt;
    return words;
}

std::vector<std::string> defaultEffectDirs()
{
    std::vector<std::string> d;
    if (const char* e = std::getenv("REFRAKT_EFFECTS_DIR"); e && e[0]) {
        std::string s = e;  // ':'-separated
        size_t p = 0;
        while (p <= s.size()) {
            size_t q = s.find(':', p);
            if (q == std::string::npos) q = s.size();
            if (q > p) d.push_back(s.substr(p, q - p));
            p = q + 1;
        }
    }
    if (const char* x = std::getenv("XDG_DATA_HOME"); x && x[0]) d.push_back(std::string(x) + "/refrakt/effects");
    else if (const char* h = std::getenv("HOME"); h && h[0]) d.push_back(std::string(h) + "/.local/share/refrakt/effects");
    d.push_back(std::string(REFRAKT_DATADIR) + "/effects");
    if (d.back() != "/usr/share/refrakt/effects") d.push_back("/usr/share/refrakt/effects");
    return d;
}

int registerGenericEffects(const std::string& dir)
{
    bool ok;
    std::string text = readFile(dir + "/effects.json", &ok);
    if (!ok) return 0;
    std::vector<std::string> errs;
    auto descs = parseEffectsJson(text, &errs);
    for (const auto& e : errs) log(Level::Warn, "%s/%s", dir.c_str(), e.c_str());
    int n = 0;
    for (auto& d : descs) {
        if (d.native) continue;  // C++ effect metadata (panel / CLI only)
        auto spv = findSpirv(dir, d.shader);
        if (!spv) {
            log(Level::Warn, "effect %s: SPIR-V for %s not found in %s", d.info.name.c_str(),
                d.shader.c_str(), dir.c_str());
            continue;
        }
        std::string name = d.info.name;
        registerEffect(name, [d, path = *spv]() -> std::unique_ptr<Effect> {
            return std::make_unique<GenericComputeEffect>(d, path);
        });
        ++n;
    }
    log(Level::Info, "registered %d generic effects from %s", n, dir.c_str());
    return n;
}

int registerGenericEffectsFromDefaultDirs()
{
    // Highest-priority dir must win, but registerEffect replaces factories: register
    // lowest priority first so later (higher-priority) ones overwrite.
    auto dirs = defaultEffectDirs();
    int n = 0;
    for (auto it = dirs.rbegin(); it != dirs.rend(); ++it) n += registerGenericEffects(*it);
    return n;
}

}  // namespace refrakt
