// SPDX-License-Identifier: MIT-0
#include <charconv>
#include "refrakt_fx/compiler.h"

#include "effect_codegen.hpp"
#include "effect_module.hpp"
#include "effect_parser.hpp"
#include "effect_preprocessor.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>

#include <set>
#include <sstream>

#include <unistd.h>

namespace refrakt::fx {

CompiledEffect::CompiledEffect() = default;
CompiledEffect::~CompiledEffect() = default;
CompiledEffect::CompiledEffect(CompiledEffect&&) noexcept = default;
CompiledEffect& CompiledEffect::operator=(CompiledEffect&&) noexcept = default;

uint32_t spirvMinVersion(const std::vector<uint32_t>& w) {
  constexpr uint32_t k10 = 0x10000, k11 = 0x10100, k12 = 0x10200, k13 = 0x10300;
  uint32_t need = k10;
  for (size_t i = 5; i < w.size();) {
    const uint32_t op = w[i] & 0xffff, n = w[i] >> 16;
    if (n == 0 || i + n > w.size()) break;
    if (op == 17 /*OpCapability*/ && n >= 2 && w[i + 1] >= 61 && w[i + 1] <= 68) need = std::max(need, k13);
    else if (op == 32 /*OpTypePointer*/ && n >= 3 && w[i + 2] == 12 /*StorageBuffer*/) need = std::max(need, k13);
    else if (op == 59 /*OpVariable*/ && n >= 4 && w[i + 3] == 12) need = std::max(need, k13);
    else if (op >= 333 && op <= 366) need = std::max(need, k13);  // GroupNonUniform ops
    else if (op == 331 || op == 332) need = std::max(need, k12);  // OpExecutionModeId, OpDecorateId
    else if (op >= 321 && op <= 330) need = std::max(need, k11);  // OpSizeOf, pipes, named barriers, OpModuleProcessed
    i += n;
  }
  return need;
}

bool setSpirvVersion(std::vector<uint32_t>& w, uint32_t version) {
  if (w.size() < 5 || w[0] != 0x07230203u) return false;
  if (version < 0x10000 || version > 0x10300 || (version & 0xff0000ffu) != 0) return false;
  if (version < spirvMinVersion(w)) return false;
  w[1] = version;
  return true;
}

std::optional<uint32_t> parseSpirvVersion(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  if (s.empty() || s == "auto" || s == "0") return 0u;
  if (s.size() == 3 && s[0] == '1' && s[1] == '.' && s[2] >= '0' && s[2] <= '3')
    return 0x10000u | (uint32_t(s[2] - '0') << 8);
  return std::nullopt;
}

std::map<std::string, std::string> standardDefines(const CompileOptions& o) {
  std::map<std::string, std::string> d;
  d["__RESHADE__"] = "60400";
  d["__RESHADE_PERFORMANCE_MODE__"] = "1";
  // __RESHADE_FXC__ stays undefined: ReShade.fxh tests `defined(__RESHADE_FXC__)` (fxc
  // compat mode) and then turns ReShade::AspectRatio etc. into macros that
  // break effects with uniforms of the same name (AspectRatioSuite.fx).
  d["__VENDOR__"] = "0x10DE";
  d["__DEVICE__"] = "0";
  d["__RENDERER__"] = "0x20000";  // Vulkan
  d["__APPLICATION__"] = "0";
  d["__REFRAKT__"] = "1";
  d["BUFFER_WIDTH"] = std::to_string(o.width);
  d["BUFFER_HEIGHT"] = std::to_string(o.height);
  d["BUFFER_RCP_WIDTH"] = "(1.0 / BUFFER_WIDTH)";
  d["BUFFER_RCP_HEIGHT"] = "(1.0 / BUFFER_HEIGHT)";
  d["BUFFER_COLOR_BIT_DEPTH"] = std::to_string(o.colorBitDepth);
  d["BUFFER_COLOR_SPACE"] = std::to_string(o.colorSpace ? o.colorSpace : 1);
  d["BUFFER_COLOR_FORMAT"] = o.colorSpace == 2 ? "10" : "28";  // reshade::api::format rgba16f / rgba8_unorm
  // Depth defaults (ReShade's own default is IS_REVERSED=1; refrakt encodes the
  // buffer for whatever the effect is compiled with, see encodeReShadeDepth()).
  d["RESHADE_DEPTH_INPUT_IS_UPSIDE_DOWN"] = "0";
  d["RESHADE_DEPTH_INPUT_IS_REVERSED"] = "0";
  d["RESHADE_DEPTH_INPUT_IS_LOGARITHMIC"] = "0";
  d["RESHADE_DEPTH_INPUT_IS_MIRRORED"] = "0";
  d["RESHADE_DEPTH_MULTIPLIER"] = "1";
  d["RESHADE_DEPTH_LINEARIZATION_FAR_PLANE"] = "1000.0";
  d["RESHADE_DEPTH_INPUT_X_SCALE"] = "1";
  d["RESHADE_DEPTH_INPUT_Y_SCALE"] = "1";
  d["RESHADE_DEPTH_INPUT_X_OFFSET"] = "0";
  d["RESHADE_DEPTH_INPUT_Y_OFFSET"] = "0";
  d["RESHADE_DEPTH_INPUT_X_PIXEL_OFFSET"] = "0";
  d["RESHADE_DEPTH_INPUT_Y_PIXEL_OFFSET"] = "0";
  return d;
}

// ---- compat headers ---------------------------------------------------------
// Own MIT-0 implementation of the ReShadeUI.fxh macro interface (the official
// file carries no licence). Written to a cache dir and searched last, so a
// ReShadeUI.fxh shipped next to the effect always wins.
static std::string reshadeUiFxh() {
  std::string s =
      // REUSE-IgnoreStart
      "// SPDX-License-Identifier: MIT-0\n"
      // REUSE-IgnoreEnd
      "// refrakt compat: ReShadeUI.fxh macro interface (ui_type helpers).\n"
      "#pragma once\n"
      "#define RESHADE_VERSION(major, minor, build) (10000 * (major) + 100 * (minor) + (build))\n"
      "#define SUPPORTED_VERSION(major, minor, build) (__RESHADE__ >= RESHADE_VERSION(major, minor, build))\n";
  static const char* kinds[][2] = {{"INPUT", "input"}, {"DRAG", "drag"},   {"SLIDER", "slider"},
                                   {"COMBO", "combo"}, {"RADIO", "radio"}, {"COLOR", "color"},
                                   {"LIST", "list"}};
  for (const auto& k : kinds) {
    const std::string any = std::string("__UNIFORM_") + k[0] + "_ANY";
    s += "#define " + any + " ui_type = \"" + k[1] + "\";\n";
    for (const char* t : {"BOOL", "INT", "FLOAT"})
      for (int n = 1; n <= 4; ++n)
        s += std::string("#define __UNIFORM_") + k[0] + "_" + t + std::to_string(n) + " " + any + "\n";
  }
  return s;
}

static std::filesystem::path compatIncludeDir() {
  static std::once_flag once;
  static std::filesystem::path dir;
  std::call_once(once, [] {
    std::filesystem::path base;
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) base = x;
    else if (const char* h = std::getenv("HOME"); h && *h) base = std::filesystem::path(h) / ".cache";
    else return;
    const auto d = base / "refrakt" / "fx-compat";
    std::error_code ec;
    std::filesystem::create_directories(d, ec);
    const std::string want = reshadeUiFxh();
    const auto f = d / "ReShadeUI.fxh";
    std::ifstream in(f, std::ios::binary);
    std::stringstream cur;
    if (in) cur << in.rdbuf();
    if (cur.str() != want) {
      const auto tmp = d / ("ReShadeUI.fxh." + std::to_string(::getpid()));
      { std::ofstream o(tmp, std::ios::binary); o << want; }
      std::filesystem::rename(tmp, f, ec);
      if (ec) return;
    }
    dir = d;
  });
  return dir;
}

static std::optional<CompiledEffect> compileOnce(std::string source, const std::filesystem::path& virtualPath,
                                            const CompileOptions& opts, std::string* errors) {
  // UTF-8 BOM (DisplayDepth.fx): the preprocessor strips it from included files only.
  if (source.size() >= 3 && static_cast<unsigned char>(source[0]) == 0xEF &&
      static_cast<unsigned char>(source[1]) == 0xBB && static_cast<unsigned char>(source[2]) == 0xBF)
    source.erase(0, 3);
  if (source.empty() || source.back() != '\n') source.push_back('\n');

  reshadefx::preprocessor pp;
  if (!virtualPath.empty() && virtualPath.has_parent_path()) pp.add_include_path(virtualPath.parent_path());
  for (const auto& p : opts.includePaths) pp.add_include_path(p);
  if (auto compat = compatIncludeDir(); !compat.empty()) pp.add_include_path(compat);

  auto defs = standardDefines(opts);
  for (const auto& [k, v] : opts.defines) defs[k] = v;
  for (const auto& [k, v] : defs) pp.add_macro_definition(k, v);

  CompiledEffect out;
  // Legacy texture intrinsics that ReShade effects still use (as macros, so an
  // effect's own definition wins via #ifndef).
  static const char* kPrelude =
      "#ifndef tex2Doffset\n#define tex2Doffset(s, c, o) tex2D(s, c, o)\n#endif\n"
      "#ifndef tex2Dlodoffset\n#define tex2Dlodoffset(s, c, o) tex2Dlod(s, c, o)\n#endif\n"
      "#ifndef tex2Dgather\n#define tex2Dgather(s, c, comp) _rf_gather##comp(s, c)\n#endif\n"
      "#ifndef tex2Dgatheroffset\n#define tex2Dgatheroffset(s, c, o, comp) _rf_gather##comp(s, c, o)\n#endif\n"
      "#define _rf_gather0 tex2DgatherR\n#define _rf_gather1 tex2DgatherG\n"
      "#define _rf_gather2 tex2DgatherB\n#define _rf_gather3 tex2DgatherA\n";
  if (!pp.append_string(kPrelude, "refrakt_prelude.fxh")) {
    if (errors) *errors = pp.errors();
    return std::nullopt;
  }
  if (!pp.append_string(std::move(source), virtualPath.empty() ? std::filesystem::path("effect.fx") : virtualPath)) {
    if (errors) *errors = pp.errors();
    return std::nullopt;
  }
  out.log = pp.errors();
  out.includedFiles = pp.included_files();

  reshadefx::parser parser;
  parser.set_codegen_spirv(/*vulkan*/ true, opts.debugInfo, /*uniforms_to_spec_constants*/ false,
                           /*16bit*/ false, opts.flipVertY);
  const bool ok = parser.parse(pp.output());
  out.log += parser.errors();
  if (!ok) {
    if (errors) *errors = out.log;
    return std::nullopt;
  }

  std::unique_ptr<reshadefx::codegen> cg(parser.output_release());
  out.module = std::make_unique<reshadefx::effect::effect_module>(cg->module());

  std::set<std::string> entries;
  for (const auto& t : out.module->techniques)
    for (const auto& p : t.passes) {
      if (!p.vs_entry_point.empty()) entries.insert(p.vs_entry_point);
      if (!p.ps_entry_point.empty()) entries.insert(p.ps_entry_point);
      if (!p.cs_entry_point.empty()) entries.insert(p.cs_entry_point);
    }
  for (const auto& e : entries) {
    std::string bin, asmText, err;
    if (!cg->assemble_code_for_entry_point(e, bin, asmText, err) || bin.size() % 4 != 0) {
      if (errors) *errors = out.log + "\nfailed to assemble entry point '" + e + "': " + err;
      return std::nullopt;
    }
    std::vector<uint32_t> words(bin.size() / 4);
    std::memcpy(words.data(), bin.data(), bin.size());
    const uint32_t need = spirvMinVersion(words);
    const uint32_t want = opts.spirvVersion ? opts.spirvVersion : need;
    if (!setSpirvVersion(words, want)) {
      char buf[160];
      std::snprintf(buf, sizeof buf, "entry point '%s' needs SPIR-V %u.%u (requested %u.%u)", e.c_str(),
                    (need >> 16) & 0xffu, (need >> 8) & 0xffu, (want >> 16) & 0xffu, (want >> 8) & 0xffu);
      if (errors) *errors = out.log + "\n" + buf;
      return std::nullopt;
    }
    out.spirv.emplace(e, std::move(words));
  }
  if (errors) *errors = out.log;
  return out;
}

// Case-insensitive lookup of `rel` (may contain '/') below `dir`.
static std::optional<std::filesystem::path> findNoCase(const std::filesystem::path& dir, const std::filesystem::path& rel) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path cur = dir;
  for (const auto& part : rel) {
    if (part == ".") continue;
    if (part == "..") { cur = cur.parent_path(); continue; }
    if (fs::exists(cur / part, ec)) { cur /= part; continue; }
    std::string want = part.string();
    for (auto& c : want) c = char(std::tolower(static_cast<unsigned char>(c)));
    bool found = false;
    for (auto it = fs::directory_iterator(cur, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
      std::string n = it->path().filename().string();
      for (auto& c : n) c = char(std::tolower(static_cast<unsigned char>(c)));
      if (n == want) { cur = it->path(); found = true; break; }
    }
    if (!found) return std::nullopt;
  }
  return fs::is_regular_file(cur, ec) ? std::optional<fs::path>(cur) : std::nullopt;
}

// Effects written on Windows often #include with the wrong case. On a missing
// include, look it up case-insensitively and add a forwarding header in a
// per-target cache dir, then retry (bounded).
std::optional<CompiledEffect> compileSource(std::string source, const std::filesystem::path& virtualPath,
                                            const CompileOptions& opts, std::string* errors) {
  namespace fs = std::filesystem;
  CompileOptions o = opts;
  o.includePaths = orderIncludePaths(std::move(o.includePaths), virtualPath);
  std::string err;
  for (int attempt = 0; attempt < 48; ++attempt) {  // one retry per distinct missing include
                                                      // (iMMERSE Launchpad has ~15 ".\dir\x" ones)
    auto r = compileOnce(source, virtualPath, o, &err);
    if (r) {
      if (errors) *errors = err;
      return r;
    }
    static const std::string kMarker = "could not open included file '";
    const size_t m = err.find(kMarker);
    const fs::path compat = compatIncludeDir();
    if (m == std::string::npos || compat.empty()) break;
    const size_t b = m + kMarker.size(), e = err.find('\'', b);
    if (e == std::string::npos) break;
    const fs::path rel = err.substr(b, e - b);
    // Windows-style separators ("#include ".\dir\x.fxh"") are looked up with '/';
    // the forwarding header keeps the literal name so the preprocessor finds it.
    std::string relSlash = rel.string();
    std::replace(relSlash.begin(), relSlash.end(), '\\', '/');
    // Including file: "<path>(line, col): ..." at the start of the error line.
    const size_t ls = err.rfind('\n', m) == std::string::npos ? 0 : err.rfind('\n', m) + 1;
    const size_t paren = err.find('(', ls);
    std::vector<fs::path> bases;
    if (paren != std::string::npos && paren < m) bases.push_back(fs::path(err.substr(ls, paren - ls)).parent_path());
    if (!virtualPath.empty()) bases.push_back(virtualPath.parent_path());
    for (const auto& p : o.includePaths) bases.push_back(p);
    std::optional<fs::path> hit;
    for (const auto& base : bases)
      if (!base.empty() && (hit = findNoCase(base, fs::path(relSlash)))) break;
    if (!hit) break;
    // Absolute, or a relative root (`refrakt-fx-check src/repo`) breaks the forward:
    // the forwarding header lives in the cache dir, not next to the root.
    {
      std::error_code aec;
      const fs::path abs = fs::absolute(*hit, aec);
      if (!aec) hit = abs;
    }
    const fs::path fwdDir = compat / "case" / std::to_string(std::hash<std::string>{}(hit->string() + "|" + rel.generic_string()));
    std::error_code ec;
    fs::create_directories((fwdDir / rel).parent_path(), ec);
    { std::ofstream f(fwdDir / rel, std::ios::binary); f << "#include \"" << hit->generic_string() << "\"\n"; }
    if (std::find(o.includePaths.begin(), o.includePaths.end(), fwdDir) != o.includePaths.end()) break;
    o.includePaths.push_back(fwdDir);
  }
  if (errors) *errors = err;
  return std::nullopt;
}

std::optional<CompiledEffect> compileFile(const std::filesystem::path& file, const CompileOptions& opts,
                                          std::string* errors) {
  std::ifstream f(file, std::ios::binary);
  if (!f) {
    if (errors) *errors = "cannot open " + file.string();
    return std::nullopt;
  }
  std::stringstream ss;
  ss << f.rdbuf();
  return compileSource(ss.str(), file, opts, errors);
}

// ---- depth encoding ----------------------------------------------------------

static bool parseMacroFloat(const std::string& v, float& out) {
  // Macro values like "1", "1000.0", "(0.5)", "-0.005f".
  std::string t;
  for (char c : v)
    if (!std::isspace(static_cast<unsigned char>(c)) && c != '(' && c != ')') t += c;
  if (!t.empty() && (t.back() == 'f' || t.back() == 'F')) t.pop_back();
  if (t.empty()) return false;
  // std::from_chars: the process locale may use ',' (the JVM sets it; strtof would stop at '.')
  float f = 0;
  const char* b = t.c_str() + (t[0] == '+' ? 1 : 0);
  auto r = std::from_chars(b, t.c_str() + t.size(), f);
  if (r.ec != std::errc() || r.ptr != t.c_str() + t.size()) return false;
  out = f;
  return true;
}

DepthEncoding depthEncodingFromDefines(const std::map<std::string, std::string>& d) {
  DepthEncoding e;
  auto num = [&](const char* k, float& out) {
    if (auto it = d.find(k); it != d.end()) parseMacroFloat(it->second, out);
  };
  auto flag = [&](const char* k, bool& out) {
    float f = out ? 1.0f : 0.0f;
    num(k, f);
    out = f != 0.0f;
  };
  flag("RESHADE_DEPTH_INPUT_IS_UPSIDE_DOWN", e.upsideDown);
  flag("RESHADE_DEPTH_INPUT_IS_REVERSED", e.reversed);
  flag("RESHADE_DEPTH_INPUT_IS_LOGARITHMIC", e.logarithmic);
  flag("RESHADE_DEPTH_INPUT_IS_MIRRORED", e.mirrored);
  num("RESHADE_DEPTH_MULTIPLIER", e.multiplier);
  num("RESHADE_DEPTH_LINEARIZATION_FAR_PLANE", e.farPlane);
  num("RESHADE_DEPTH_INPUT_X_SCALE", e.xScale);
  num("RESHADE_DEPTH_INPUT_Y_SCALE", e.yScale);
  num("RESHADE_DEPTH_INPUT_X_OFFSET", e.xOffset);
  num("RESHADE_DEPTH_INPUT_Y_OFFSET", e.yOffset);
  num("RESHADE_DEPTH_INPUT_X_PIXEL_OFFSET", e.xPixelOffset);
  num("RESHADE_DEPTH_INPUT_Y_PIXEL_OFFSET", e.yPixelOffset);
  if (e.multiplier == 0.0f) e.multiplier = 1.0f;
  if (e.xScale == 0.0f) e.xScale = 1.0f;
  if (e.yScale == 0.0f) e.yScale = 1.0f;
  if (!(e.farPlane > 1.0f)) e.farPlane = 1000.0f;
  return e;
}

static constexpr float kLogC = 0.01f;  // ReShade.fxh logarithmic depth constant

float encodeReShadeDepth(float L, const DepthEncoding& e) {
  L = std::clamp(L, 0.0f, 1.0f);
  const float F = e.farPlane;
  float d = L * F / (1.0f + L * (F - 1.0f));  // inverse of depth / (F - depth * (F - 1))
  if (e.reversed) d = 1.0f - d;
  if (e.logarithmic) d = std::log(d * kLogC + 1.0f) / std::log(kLogC + 1.0f);
  return d / e.multiplier;
}

float decodeReShadeDepth(float raw, const DepthEncoding& e) {
  float d = raw * e.multiplier;
  if (e.logarithmic) d = (std::exp(d * std::log(kLogC + 1.0f)) - 1.0f) / kLogC;
  if (e.reversed) d = 1.0f - d;
  const float F = e.farPlane;
  return d / (F - d * (F - 1.0f));
}

bool depthSourceUv(float u, float v, const DepthEncoding& e, uint32_t w, uint32_t h, float& su, float& sv) {
  // ReShade.fxh: flip, mirror, tc /= scale, tc.x -= ox, tc.y += oy, then sample.
  // The texel at (u, v) is therefore read for the screen position solved here.
  const float ox = e.xPixelOffset != 0.0f ? e.xPixelOffset / float(std::max(1u, w)) : e.xOffset / 2.000000001f;
  const float oy = e.yPixelOffset != 0.0f ? e.yPixelOffset / float(std::max(1u, h)) : e.yOffset / 2.000000001f;
  float x = (u + ox) * e.xScale, y = (v - oy) * e.yScale;
  if (e.mirrored) x = 1.0f - x;
  if (e.upsideDown) y = 1.0f - y;
  su = x;
  sv = y;
  return x >= 0.0f && x <= 1.0f && y >= 0.0f && y <= 1.0f;
}

static std::string f2s(float f) {
  char b[48];
  std::snprintf(b, sizeof b, "%.9g", double(f));
  std::string s = b;
  if (s.find_first_of(".eEn") == std::string::npos) s += ".0";
  return s;
}

std::string helperEffectSource(float farPlane, float depthRatio) {
  DepthEncoding e;
  e.farPlane = farPlane;
  e.viewRatio = depthRatio;
  return helperEffectSource(e);
}

std::string helperEffectSource(const DepthEncoding& e) {
  std::string enc = "\tconst float F = " + f2s(e.farPlane) + ";\n"
                    "\tfloat d = L * F / (1.0 + L * (F - 1.0));\n";
  if (e.reversed) enc += "\td = 1.0 - d;\n";
  if (e.logarithmic) enc += "\td = log(d * 0.01 + 1.0) / log(1.01);\n";
  enc += "\treturn d / " + f2s(e.multiplier) + ";\n";
  std::string uv = "\tfloat2 o = float2(" + f2s(e.xOffset / 2.000000001f) + ", " + f2s(e.yOffset / 2.000000001f) + ");\n";
  if (e.xPixelOffset != 0.0f) uv += "\to.x = " + f2s(e.xPixelOffset) + " / float(s.x);\n";
  if (e.yPixelOffset != 0.0f) uv += "\to.y = " + f2s(e.yPixelOffset) + " / float(s.y);\n";
  uv += "\tfloat2 t = (uv + float2(o.x, -o.y)) * float2(" + f2s(e.xScale) + ", " + f2s(e.yScale) + ");\n";
  if (e.mirrored) uv += "\tt.x = 1.0 - t.x;\n";
  if (e.upsideDown) uv += "\tt.y = 1.0 - t.y;\n";
  return R"(
texture RfColorTex { Width = 1; Height = 1; Format = RGBA16F; };
texture RfWorkTex { Width = 1; Height = 1; Format = RGBA16F; };
texture RfDepthSrcTex { Width = 1; Height = 1; Format = R16F; };
texture RfDepthDstTex { Width = 1; Height = 1; Format = R32F; };
storage2D<float4> RfColor { Texture = RfColorTex; };
storage2D<float4> RfWork { Texture = RfWorkTex; };
storage2D<float> RfDepthDst { Texture = RfDepthDstTex; };
sampler RfDepthSrc { Texture = RfDepthSrcTex; MinFilter = POINT; MagFilter = POINT; MipFilter = POINT; };
texture RfMotionSrcTex { Width = 1; Height = 1; Format = RG16F; };
texture RfMotionDstTex { Width = 1; Height = 1; Format = RG16F; };
storage2D<float4> RfMotionDst { Texture = RfMotionDstTex; };
sampler RfMotionSrc { Texture = RfMotionSrcTex; };

void CopyInCS(uint3 id : SV_DispatchThreadID)
{
	int2 s = tex2Dsize(RfWork);
	if (id.x >= uint(s.x) || id.y >= uint(s.y)) return;
	tex2Dstore(RfWork, int2(id.xy), tex2Dfetch(RfColor, int2(id.xy)));
}
void CopyOutCS(uint3 id : SV_DispatchThreadID)
{
	int2 s = tex2Dsize(RfColor);
	if (id.x >= uint(s.x) || id.y >= uint(s.y)) return;
	tex2Dstore(RfColor, int2(id.xy), tex2Dfetch(RfWork, int2(id.xy)));
}
// Linear depth (0 near .. 1 far) -> raw value the effect's ReShade.fxh decodes back to it.
float EncodeDepth(float L)
{
)" + enc + R"(}
void DepthCS(uint3 id : SV_DispatchThreadID)
{
	int2 s = tex2Dsize(RfDepthDst);
	if (id.x >= uint(s.x) || id.y >= uint(s.y)) return;
	float2 uv = (float2(id.xy) + 0.5) / float2(s);
)" + uv + R"(	float L = 1.0;
	if (all(t >= 0.0) && all(t <= 1.0))
	{
		float inv = tex2Dlod(RfDepthSrc, float4(t, 0, 0)).x;
		const float R = )" + f2s(e.viewRatio > 1.0f ? e.viewRatio : 0.0f) + R"(;
		L = R > 1.0 ? 1.0 / (1.0 + saturate(inv) * (R - 1.0)) : saturate(1.0 - inv);
	}
	tex2Dstore(RfDepthDst, int2(id.xy), EncodeDepth(L));
}
// refrakt motion (px offset current -> previous, prev = p + m) -> the shared
// .fx convention: delta UV, prev_uv = uv + m (texMotionVectors & co).
void MotionCS(uint3 id : SV_DispatchThreadID)
{
	int2 s = tex2Dsize(RfMotionDst);
	if (id.x >= uint(s.x) || id.y >= uint(s.y)) return;
	float2 uv = (float2(id.xy) + 0.5) / float2(s);
	float2 m = tex2Dlod(RfMotionSrc, float4(uv, 0, 0)).xy;
	tex2Dstore(RfMotionDst, int2(id.xy), float4(m / float2(tex2Dsize(RfMotionSrc)), 0, 0));
}
technique RefraktHelpers
{
	pass CopyIn { ComputeShader = CopyInCS<8, 8>; DispatchSizeX = 1; DispatchSizeY = 1; }
	pass CopyOut { ComputeShader = CopyOutCS<8, 8>; DispatchSizeX = 1; DispatchSizeY = 1; }
	pass Depth { ComputeShader = DepthCS<8, 8>; DispatchSizeX = 1; DispatchSizeY = 1; }
	pass Motion { ComputeShader = MotionCS<8, 8>; DispatchSizeX = 1; DispatchSizeY = 1; }
}
)";
}

}  // namespace refrakt::fx
