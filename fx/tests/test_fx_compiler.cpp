// SPDX-License-Identifier: MIT-0
// Unit tests for the ReShade FX front end (no GPU needed).
#include "refrakt_fx/compiler.h"

#include "effect_module.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#include <unistd.h>

namespace fs = std::filesystem;
using namespace refrakt::fx;

static int failures = 0;
#define CHECK(c)                                                              \
  do {                                                                        \
    if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } \
  } while (0)

static bool validateSpirv(const std::vector<uint32_t>& words, const std::string& tag) {
  const char* val = std::getenv("SPIRV_VAL");
  if (!val || !*val) return true;
  const fs::path tmp = fs::temp_directory_path() / ("refrakt_fx_test_" + tag + ".spv");
  { std::ofstream o(tmp, std::ios::binary); o.write(reinterpret_cast<const char*>(words.data()), words.size() * 4); }
  const char* env = words.size() > 1 && words[1] <= 0x10000u ? "vulkan1.0" : "vulkan1.1";
  const std::string cmd = std::string(val) + " --target-env " + env + " '" + tmp.string() + "'";
  const int rc = std::system(cmd.c_str());
  fs::remove(tmp);
  return rc == 0;
}

int main(int argc, char** argv) {
  const fs::path root = argc > 1 ? fs::path(argv[1]) : fs::path(REFRAKT_FX_TEST_DIR);

  // --- scanning ---
  auto techs = scanTechniques(root);
  bool sawTint = false, sawMulti = false, sawSecond = false, sawCommented = false;
  for (auto& t : techs) {
    if (t.effectName() == "fx:Tint.fx:Tint") sawTint = true;
    if (t.effectName() == "fx:Multi.fx:MultiPass") sawMulti = true;
    if (t.effectName() == "fx:Multi.fx:Second") sawSecond = true;
    if (t.technique == "Commented") sawCommented = true;
  }
  CHECK(sawTint && sawMulti && sawSecond && !sawCommented);

  std::string rf, rt;
  CHECK(parseEffectName("fx:Sub/A.fx:Tech", rf, rt) && rf == "Sub/A.fx" && rt == "Tech");
  CHECK(!parseEffectName("sharpen", rf, rt));
  {
    // include order: own repo first, then the official headers, then the rest
    std::vector<fs::path> in = {"/r", "/r/acerola/Shaders", "/r/fxshaders/Shaders", "/r/fxshaders/Shaders/FXShaders",
                                "/r/reshade-core/Shaders"};
    auto o = orderIncludePaths(in, "/r/fxshaders/Shaders/A.fx");
    CHECK(o.size() == 5 && o[0] == "/r/fxshaders/Shaders" && o[1] == "/r/fxshaders/Shaders/FXShaders");
    CHECK(o[2] == "/r/reshade-core/Shaders" && o[3] == "/r" && o[4] == "/r/acerola/Shaders");
    CHECK(orderIncludePaths(in, "").front() == "/r");
  }

  CompileOptions opts;
  opts.width = 3840; opts.height = 2160;
  opts.includePaths = includePathsFor(root);

  // --- technique declared in an included header under a macro the .fx defines ---
  {
    bool sawMacro = false, sawRaw = false;
    for (auto& t : techs) {
      if (t.effectName() == "fx:MacroTech.fx:MacroTechReal") sawMacro = true;
      if (t.technique == "MT_Technique_Name") sawRaw = true;
    }
    CHECK(sawMacro && !sawRaw);
    std::string err;
    auto m = compileFile(root / "MacroTech.fx", opts, &err);
    if (!m) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(m && m->module->techniques.size() == 1 && m->module->techniques[0].name == "MacroTechReal");
  }

  // --- ".\dir\x.fxh" include, compiled through a relative path (refrakt-fx-check src/repo) ---
  {
    std::error_code ec;
    const fs::path rel = fs::relative(root / "BackslashInc.fx", fs::current_path(), ec);
    CompileOptions ro;
    ro.includePaths = {fs::relative(root, fs::current_path(), ec)};
    std::string err;
    auto m = compileFile(rel.empty() ? root / "BackslashInc.fx" : rel, ro, &err);
    if (!m) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(m.has_value());
  }

  // --- simple single pass effect ---
  {
    std::string err;
    auto fx = compileFile(root / "Tint.fx", opts, &err);
    if (!fx) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(fx.has_value());
    if (fx) {
      CHECK(fx->module->techniques.size() == 1);
      CHECK(fx->module->techniques[0].passes.size() == 1);
      for (auto& [name, words] : fx->spirv) {
        CHECK(words.size() > 5 && words[0] == 0x07230203u);
        CHECK(validateSpirv(words, name));
      }
      UniformBlock ub;
      ub.build(*fx->module);
      CHECK(ub.size() >= 16);
      CHECK(ub.getParam("Strength") && *ub.getParam("Strength") == 0.5f);
      CHECK(ub.getParam("TintColor.y") && *ub.getParam("TintColor.y") == 0.5f);
      CHECK(ub.getParam("Mode") && *ub.getParam("Mode") == 1.0f);
      bool modeMax2 = false, strengthRange = false, colorKind = false;
      for (auto& p : ub.params()) {
        if (p.name == "Mode") modeMax2 = p.max == 2.0f && p.kind == FxParam::Int;
        if (p.name == "Strength") strengthRange = p.min == 0.0f && p.max == 2.0f && p.label == "Strength";
        if (p.name == "TintColor.x") colorKind = p.kind == FxParam::Color;
      }
      CHECK(modeMax2 && strengthRange && colorKind);
      CHECK(ub.params().size() == 6);  // Strength, TintColor.xyz, Mode, Invert
      CHECK(ub.setParam("Strength", 1.25f) && *ub.getParam("Strength") == 1.25f);
      CHECK(ub.setParam("Invert", 1.0f) && *ub.getParam("Invert") == 1.0f);
      CHECK(!ub.setParam("Nope", 1.0f));
      CHECK(ub.specials().size() == 2);
      FrameInputs in; in.timeSeconds = 2.0; in.frameIndex = 42;
      ub.update(in);
      for (auto& s : ub.specials()) {
        if (s.source == Source::FrameCount) {
          int32_t v; std::memcpy(&v, ub.data().data() + s.offset, 4); CHECK(v == 42);
        }
        if (s.source == Source::Timer) {
          float v; std::memcpy(&v, ub.data().data() + s.offset, 4); CHECK(v == 2000.0f);
        }
      }
      CHECK(!techniqueUsesDepth(*fx->module, "Tint"));
    }
  }

  // --- multi pass with render target, compute, depth ---
  {
    std::string err;
    auto fx = compileFile(root / "Multi.fx", opts, &err);
    if (!fx) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(fx.has_value());
    if (fx) {
      CHECK(fx->module->techniques.size() == 2);
      const auto& t = fx->module->techniques[0];
      CHECK(t.passes.size() == 3);
      CHECK(!t.passes[1].cs_entry_point.empty());
      CHECK(t.passes[0].render_target_names[0].size() > 0);
      bool half = false;
      for (auto& tex : fx->module->textures)
        if (tex.name == "HalfTex") half = tex.width == 1920 && tex.height == 1080 && tex.levels == 3 && tex.render_target;
      CHECK(half);
      CHECK(techniqueUsesDepth(*fx->module, "MultiPass"));
      CHECK(!techniqueUsesDepth(*fx->module, "Second"));
      CHECK(t.passes[1].storage_bindings.size() == 1);
      for (auto& [name, words] : fx->spirv) CHECK(validateSpirv(words, name));
    }
  }

  // --- built-in helper effect ---
  {
    std::string err;
    auto fx = compileSource(helperEffectSource(1000.0f), "refrakt_helpers.fx", opts, &err);
    if (!fx) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(fx.has_value());
    if (fx) {
      CHECK(fx->module->techniques.size() == 1 && fx->module->techniques[0].passes.size() == 4);
      const auto& p = fx->module->techniques[0].passes;
      CHECK(p[0].storage_bindings.size() == 2 && p[1].storage_bindings.size() == 2);
      CHECK(p[2].storage_bindings.size() == 1 && p[2].sampler_bindings.size() == 1);
      CHECK(p[3].storage_bindings.size() == 1 && p[3].sampler_bindings.size() == 1);
      for (auto& [name, words] : fx->spirv) CHECK(validateSpirv(words, name));
    }
    // [fx] depth_ratio: view-proportional linearized depth variant still compiles
    auto fr = compileSource(helperEffectSource(1000.0f, 40.0f), "refrakt_helpers.fx", opts, &err);
    CHECK(fr.has_value());
    CHECK(helperEffectSource(1000.0f, 40.0f).find("40.0") != std::string::npos);
    CHECK(definesFromFxSection({{"depth_ratio", "40"}}).empty());
  }

  // --- 1D / 3D textures + image source + input uniforms ---
  {
    const char* src = R"(
texture1D Ramp < source = "ramp.ppm"; > { Width = 4; Format = RGBA8; };
sampler1D RampS { Texture = Ramp; };
texture3D Lut3 < source = "strip.ppm"; > { Width = 2; Height = 2; Depth = 2; Format = RGBA16F; };
sampler3D Lut3S { Texture = Lut3; };
storage3D Lut3W { Texture = Lut3; };
texture2D BackBufferTex : COLOR;
sampler2D BackBuffer { Texture = BackBufferTex; };
uniform float2 Mouse < source = "mousepoint"; >;
uniform float2 MouseD < source = "mousedelta"; >;
uniform bool Space < source = "key"; keycode = 0x20; mode = "toggle"; >;
uniform bool Click < source = "mousebutton"; keycode = 0; mode = "press"; >;
uniform float2 Wheel < source = "mousewheel"; min = 0.0; max = 3.0; >;
uniform bool Shot < source = "screenshot"; >;
void VS(uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD)
{
	uv = float2((id == 2) ? 2.0 : 0.0, (id == 1) ? 2.0 : 0.0);
	pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
float4 PS(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
	float4 c = tex2D(BackBuffer, uv) * tex1D(RampS, uv.x) + tex3D(Lut3S, float3(uv, 0.5));
	return Space ? c + Mouse.x * 0.0 + MouseD.y * 0.0 + Wheel.x * 0.0 : 1.0 - c;
}
void CS(uint3 id : SV_DispatchThreadID) { tex3Dstore(Lut3W, int3(id), float4(0, 0, 0, 1)); }
technique Tex { pass { VertexShader = VS; PixelShader = PS; } pass { ComputeShader = CS<2, 2, 2>; DispatchSizeX = 1; DispatchSizeY = 1; } }
)";
    std::string err;
    auto fx = compileSource(src, "tex.fx", opts, &err);
    if (!fx) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(fx.has_value());
    if (fx) {
      bool t1 = false, t3 = false;
      for (auto& t : fx->module->textures) {
        if (t.name == "Ramp") t1 = t.type == reshadefx::effect::texture_type::texture_1d && t.width == 4;
        if (t.name == "Lut3") t3 = t.type == reshadefx::effect::texture_type::texture_3d && t.depth == 2 && t.storage_access;
      }
      CHECK(t1 && t3);
      for (auto& [name, words] : fx->spirv) CHECK(validateSpirv(words, "tex_" + name));

      UniformBlock ub;
      ub.build(*fx->module);
      CHECK(ub.specials().size() == 6);
      auto f2 = [&](Source s, int c) {
        for (auto& sp : ub.specials())
          if (sp.source == s) { float v; std::memcpy(&v, ub.data().data() + sp.offset + c * 4, 4); return v; }
        return -999.0f;
      };
      auto b = [&](Source s) {
        for (auto& sp : ub.specials())
          if (sp.source == s) { uint32_t v; std::memcpy(&v, ub.data().data() + sp.offset, 4); return v; }
        return 999u;
      };
      InputState io;
      io.mouseX = 100; io.mouseY = 50;
      FrameInputs in; in.input = &io;
      ub.update(in);
      CHECK(f2(Source::MousePoint, 0) == 100.0f && f2(Source::MousePoint, 1) == 50.0f);
      CHECK(f2(Source::MouseDelta, 0) == 0.0f);
      CHECK(b(Source::Key) == 0 && b(Source::MouseButton) == 0);
      io.mouseX = 110; io.keys[0x20] = true; io.mouse[0] = true; io.wheelDelta = 2;
      ub.update(in);
      CHECK(f2(Source::MouseDelta, 0) == 10.0f);
      CHECK(b(Source::Key) == 1 && b(Source::MouseButton) == 1);
      CHECK(f2(Source::MouseWheel, 0) == 2.0f && f2(Source::MouseWheel, 1) == 2.0f);
      io.wheelDelta = 5;
      ub.update(in);  // still held: toggle stays on, press goes off; wheel clamps at max
      CHECK(b(Source::Key) == 1 && b(Source::MouseButton) == 0);
      CHECK(f2(Source::MouseWheel, 0) == 3.0f);
      io.keys[0x20] = false; io.wheelDelta = 0;
      ub.update(in);
      io.keys[0x20] = true;
      ub.update(in);  // second press toggles off
      CHECK(b(Source::Key) == 0);
      CHECK(b(Source::Zero) == 0);
    }
  }

  // --- image files: lookup, decode, resize, 3D strip, half floats ---
  {
    const fs::path dir = fs::temp_directory_path() / "refrakt_fx_tex_test";
    fs::remove_all(dir);
    fs::create_directories(dir / "Repo/Shaders");
    fs::create_directories(dir / "Repo/Textures");
    {  // 2x1 binary PPM: red, blue
      std::ofstream o(dir / "Repo/Textures/ramp.ppm", std::ios::binary);
      o << "P6\n2 1\n255\n";
      const unsigned char px[6] = {255, 0, 0, 0, 0, 255};
      o.write(reinterpret_cast<const char*>(px), 6);
    }
    {  // 4x2 strip for a 2x2x2 3D texture: slice 0 black, slice 1 white
      std::ofstream o(dir / "Repo/Textures/strip.ppm", std::ios::binary);
      o << "P6\n4 2\n255\n";
      for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 4; ++x) { const char v = x < 2 ? 0 : char(255); o.put(v); o.put(v); o.put(v); }
    }
    const fs::path fxFile = dir / "Repo/Shaders/a.fx";
    auto f = findTextureFile(dir, fxFile, "ramp.ppm");
    CHECK(f && f->filename() == "ramp.ppm");
    CHECK(!findTextureFile(dir, fxFile, "missing.png"));

    reshadefx::effect::texture_desc d;
    d.type = reshadefx::effect::texture_type::texture_1d;
    d.width = 4;
    d.format = reshadefx::effect::texture_format::rgba8;
    TextureData td;
    std::string err;
    CHECK(f && loadTextureFile(*f, d, td, &err));
    CHECK(td.width == 4 && td.height == 1 && td.bytes.size() == 16);
    if (td.bytes.size() == 16) {
      CHECK(td.bytes[0] == 255 && td.bytes[2] == 0);    // left: red
      CHECK(td.bytes[12] == 0 && td.bytes[14] == 255);  // right: blue
      CHECK(td.bytes[3] == 255);                        // alpha
    }
    reshadefx::effect::texture_desc d3;
    d3.type = reshadefx::effect::texture_type::texture_3d;
    d3.width = 2; d3.height = 2; d3.depth = 2;
    d3.format = reshadefx::effect::texture_format::rgba16f;
    auto s = findTextureFile(dir, fxFile, "strip.ppm");
    CHECK(s && loadTextureFile(*s, d3, td, &err));
    CHECK(td.depth == 2 && td.bytesPerPixel == 8 && td.bytes.size() == 2 * 2 * 2 * 8);
    if (td.bytes.size() == 64) {
      uint16_t h0, h1;
      std::memcpy(&h0, &td.bytes[0], 2);       // slice 0 texel 0 red
      std::memcpy(&h1, &td.bytes[32], 2);      // slice 1 texel 0 red
      CHECK(h0 == 0x0000 && h1 == 0x3C00);     // 0.0, 1.0
    }
    d.format = reshadefx::effect::texture_format::r32u;
    CHECK(!loadTextureFile(*f, d, td, &err));
    fs::remove_all(dir);
  }

  // --- [fx] ini section -> defines ---
  {
    auto l = parseDefineList("A=1, B = foo(1,2) ,C,");
    CHECK(l.size() == 3 && l["A"] == "1" && l["B"] == "foo(1,2)" && l["C"] == "1");
    auto d = definesFromFxSection({{"defines", "Mixed_Case=2"}, {"smaa_preset", "3"}, {"shader_dir", "/x"}});
    CHECK(d.size() == 2 && d["Mixed_Case"] == "2" && d["SMAA_PRESET"] == "3");
  }

  // --- SPIR-V target version ---
  {
    CHECK(parseSpirvVersion("1.0") == 0x10000u && parseSpirvVersion(" 1.3 ") == 0x10300u);
    CHECK(parseSpirvVersion("auto") == 0u && parseSpirvVersion("") == 0u);
    CHECK(!parseSpirvVersion("1.4") && !parseSpirvVersion("2.0") && !parseSpirvVersion("x"));
    // Compat constructs found in published effects: non-constant texture offsets
    // (only valid on gathers in Vulkan), narrow SV_DispatchThreadID, bool *= bool,
    // and a Windows-style include path.
    const fs::path dir = fs::temp_directory_path() / ("refrakt_fx_compat_" + std::to_string(::getpid()));
    fs::create_directories(dir / "sub");
    { std::ofstream h(dir / "sub" / "Helper.fxh"); h << "float helperValue() { return 0.5; }\n"; }
    const std::string src = R"(#include ".\sub\Helper.fxh"
texture BackBufferTex : COLOR;
sampler BackBuffer { Texture = BackBufferTex; };
texture StoreTex { Width = 64; Height = 64; Format = RGBA8; };
storage2D<float4> StoreOut { Texture = StoreTex; };
uniform int Radius = 2;
void VS(uint id : SV_VertexID, out float4 pos : SV_Position, out float2 uv : TEXCOORD)
{
	uv = float2((id == 2) ? 2.0 : 0.0, (id == 1) ? 2.0 : 0.0);
	pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
}
float4 PS(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target
{
	float4 c = 0;
	for (int i = -Radius; i <= Radius; i++)
		c += tex2D(BackBuffer, uv, int2(i, 0)) + tex2Dlod(BackBuffer, float4(uv, 0, 0), int2(0, i));
	bool keep = c.r > 0.5;
	keep *= c.g > 0.25;
	return c * helperValue() * keep;
}
void CS(uint2 id : SV_DispatchThreadID, uint2 gid : SV_GroupID)
{
	tex2Dstore(StoreOut, int2(id), float4(float2(gid), 0, 1));
}
technique Compat
{
	pass { VertexShader = VS; PixelShader = PS; }
	pass { ComputeShader = CS<8, 8>; DispatchSizeX = 8; DispatchSizeY = 8; }
}
)";
    std::string err;
    auto fx = compileSource(src, dir / "Compat.fx", opts, &err);
    if (!fx) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(fx.has_value());
    if (fx) {
      CHECK(fx->spirv.size() == 3);
      for (auto& [name, words] : fx->spirv) {
        CHECK(words.size() > 5 && words[1] == 0x10000u);  // auto -> 1.0
        CHECK(spirvMinVersion(words) == 0x10000u);
        CHECK(validateSpirv(words, "compat_" + name));
        auto w = words;
        CHECK(setSpirvVersion(w, 0x10300u) && w[1] == 0x10300u);
        CHECK(!setSpirvVersion(w, 0x10400u) && !setSpirvVersion(w, 0x10001u));
      }
    }
    CompileOptions o13 = opts;
    o13.spirvVersion = 0x10300u;
    auto fx13 = compileSource(src, dir / "Compat.fx", o13, &err);
    CHECK(fx13.has_value());
    if (fx13)
      for (auto& [name, words] : fx13->spirv) CHECK(words[1] == 0x10300u && validateSpirv(words, "compat13_" + name));
    fs::remove_all(dir);
    // A module needing 1.3 (GroupNonUniform capability) is refused at 1.0.
    std::vector<uint32_t> m = {0x07230203u, 0x10300u, 0, 10, 0, (2u << 16) | 17u, 61u};
    CHECK(spirvMinVersion(m) == 0x10300u && !setSpirvVersion(m, 0x10000u));
    CHECK(definesFromFxSection({{"spirv", "1.0"}}).empty());
  }

  // --- error reporting ---
  {
    std::string err;
    auto fx = compileSource("float4 PS() : SV_Target { return undefined_thing; }\ntechnique T { pass { PixelShader = PS; } }\n",
                            "bad.fx", opts, &err);
    CHECK(!fx.has_value());
    CHECK(!err.empty());
  }

  // --- depth encoding: ReShade.fxh's decode returns our linear depth ---
  {
    std::map<std::string, std::string> base = standardDefines(opts);
    auto with = [&](std::map<std::string, std::string> extra) {
      auto d = base;
      for (auto& [k, v] : extra) d[k] = v;
      return depthEncodingFromDefines(d);
    };
    const std::vector<std::map<std::string, std::string>> cases = {
        {},
        {{"RESHADE_DEPTH_INPUT_IS_REVERSED", "1"}},
        {{"RESHADE_DEPTH_INPUT_IS_LOGARITHMIC", "1"}},
        {{"RESHADE_DEPTH_INPUT_IS_REVERSED", "1"}, {"RESHADE_DEPTH_INPUT_IS_LOGARITHMIC", "1"}},
        {{"RESHADE_DEPTH_MULTIPLIER", "0.5"}, {"RESHADE_DEPTH_LINEARIZATION_FAR_PLANE", "(100.0)"}},
        {{"RESHADE_DEPTH_MULTIPLIER", "2.0f"}, {"RESHADE_DEPTH_INPUT_IS_REVERSED", "1"}},
    };
    for (const auto& c : cases) {
      const DepthEncoding e = with(c);
      for (float L : {0.0f, 0.001f, 0.1f, 0.37f, 0.8f, 1.0f}) {
        const float d = decodeReShadeDepth(encodeReShadeDepth(L, e), e);
        // float32 raw depth: ReShade's log decode (C = 0.01) amplifies rounding ~100x.
        const float tol = e.logarithmic ? 3e-3f : 2e-4f;
        if (std::fabs(d - L) > tol) std::fprintf(stderr, "depth L=%g -> %g\n", double(L), double(d));
        CHECK(std::fabs(d - L) <= tol);
      }
    }
    DepthEncoding e = with({{"RESHADE_DEPTH_INPUT_IS_REVERSED", "1"}, {"RESHADE_DEPTH_LINEARIZATION_FAR_PLANE", "500"}});
    CHECK(e.reversed && !e.logarithmic && e.farPlane == 500.0f);
    CHECK(encodeReShadeDepth(0.0f, e) == 1.0f);  // reversed: near = 1
    // Texcoord transform: the texel ReShade.fxh reads for screen uv holds that uv's depth.
    auto fwd = [](float u, float v, const DepthEncoding& x, uint32_t w, uint32_t h, float& tu, float& tv) {
      // ReShade.fxh GetLinearizedDepth texcoord math
      if (x.upsideDown) v = 1.0f - v;
      if (x.mirrored) u = 1.0f - u;
      u /= x.xScale;
      v /= x.yScale;
      u -= x.xPixelOffset != 0.0f ? x.xPixelOffset / float(w) : x.xOffset / 2.000000001f;
      v += x.yPixelOffset != 0.0f ? x.yPixelOffset / float(h) : x.yOffset / 2.000000001f;
      tu = u;
      tv = v;
    };
    const std::vector<std::map<std::string, std::string>> uvCases = {
        {{"RESHADE_DEPTH_INPUT_IS_UPSIDE_DOWN", "1"}},
        {{"RESHADE_DEPTH_INPUT_IS_MIRRORED", "1"}, {"RESHADE_DEPTH_INPUT_X_SCALE", "0.5"}},
        {{"RESHADE_DEPTH_INPUT_Y_SCALE", "0.8"}, {"RESHADE_DEPTH_INPUT_X_OFFSET", "0.1"}, {"RESHADE_DEPTH_INPUT_Y_OFFSET", "-0.05"}},
        {{"RESHADE_DEPTH_INPUT_X_PIXEL_OFFSET", "12"}, {"RESHADE_DEPTH_INPUT_Y_PIXEL_OFFSET", "-7"}},
    };
    for (const auto& c : uvCases) {
      const DepthEncoding x = with(c);
      for (float u : {0.2f, 0.5f, 0.7f})
        for (float v : {0.25f, 0.6f}) {
          float tu, tv, su, sv;
          fwd(u, v, x, 1920, 1080, tu, tv);
          const bool in = depthSourceUv(tu, tv, x, 1920, 1080, su, sv);
          CHECK(std::fabs(su - u) < 1e-4f && std::fabs(sv - v) < 1e-4f);
          CHECK(in);
        }
    }
    // The helper effect compiles for a non-default encoding.
    CompileOptions ho;
    std::string err;
    DepthEncoding odd = with({{"RESHADE_DEPTH_INPUT_IS_REVERSED", "1"}, {"RESHADE_DEPTH_INPUT_IS_LOGARITHMIC", "1"},
                              {"RESHADE_DEPTH_INPUT_IS_UPSIDE_DOWN", "1"}, {"RESHADE_DEPTH_INPUT_X_PIXEL_OFFSET", "3"}});
    auto h = compileSource(helperEffectSource(odd), "refrakt_helpers.fx", ho, &err);
    if (!h) std::fprintf(stderr, "%s\n", err.c_str());
    CHECK(h.has_value());
  }

  // --- colour space defines, BOM, search paths, per-file defines, names ---
  {
    CompileOptions o = opts;
    o.colorSpace = 2;
    auto d = standardDefines(o);
    CHECK(d["BUFFER_COLOR_SPACE"] == "2");
    std::string err;
    auto fx = compileSource("\xEF\xBB\xBF"
                            "void PostProcessVS(in uint id : SV_VertexID, out float4 p : SV_Position) { p = 0; }\n"
                            "#if BUFFER_COLOR_SPACE == 2\nfloat4 PS(float4 p : SV_Position) : SV_Target { return 1; }\n"
                            "technique HdrOnly { pass { VertexShader = PostProcessVS; PixelShader = PS; } }\n#endif\n",
                            "bom.fx", o, &err);
    CHECK(fx && fx->module->techniques.size() == 1);

    auto sp = parseSearchPaths(R"(.\reshade-shaders\Shaders\**, "C:/abs/dir", ~/x/ , ,rel\Textures)", "/games/g");
    CHECK(sp.size() == 4);
    if (sp.size() == 4) {
      CHECK(sp[0].dir == "/games/g/reshade-shaders/Shaders" && sp[0].recursive);
      CHECK(!sp[2].recursive && sp[3].dir == "/games/g/rel/Textures" && !sp[3].recursive);
    }
    auto fd = fileDefinesFromFxSection({{"defines.smaa.fx", "SMAA_PRESET=3, X"}, {"defines", "A=1"}, {"b", "2"}});
    CHECK(fd.size() == 1 && fd["smaa.fx"]["SMAA_PRESET"] == "3" && fd["smaa.fx"]["X"] == "1");
    auto gd = definesFromFxSection({{"defines.smaa.fx", "SMAA_PRESET=3"}, {"search_paths", "/x"},
                                    {"texture_paths", "/y"}, {"b", "2"}});
    CHECK(gd.size() == 1 && gd["B"] == "2");
    CHECK(fileSpecMatches("smaa.fx", "sweetfx/Shaders/SweetFX/SMAA.fx"));
    CHECK(fileSpecMatches("SweetFX\\SMAA.fx", "sweetfx/Shaders/SweetFX/SMAA.fx"));
    CHECK(!fileSpecMatches("FXAA.fx", "sweetfx/Shaders/SweetFX/SMAA.fx"));
    CHECK(!fileSpecMatches("x/SMAA.fx", "sweetfx/Shaders/SweetFX/SMAA.fx"));

    TechniqueRef r{"/r/a b/V 2%.fx", "a b/V 2%.fx", "T"};
    CHECK(r.effectName() == "fx:a%20b/V%202%25.fx:T");
    std::string rel, tech;
    CHECK(parseEffectName(r.effectName(), rel, tech) && rel == "a b/V 2%.fx" && tech == "T");

    // Neutral stand-ins: identity LUT strip, white mask.
    reshadefx::effect::texture_desc lut;
    lut.width = 16 * 16; lut.height = 16; lut.format = reshadefx::effect::texture_format::rgba8;
    TextureData td;
    neutralTexture(lut, "texLUT", "lut.png", td);
    CHECK(td.bytes.size() == size_t(256) * 16 * 4);
    if (td.bytes.size() == size_t(256) * 16 * 4) {
      const uint8_t* p = &td.bytes[(size_t(5) * 256 + 3 * 16 + 15) * 4];  // y=5, tile 3, x=15
      CHECK(p[0] == 255 && p[1] == 85 && p[2] == 51);
    }
    reshadefx::effect::texture_desc mask;
    mask.width = 4; mask.height = 4; mask.format = reshadefx::effect::texture_format::r8;
    neutralTexture(mask, "MaskTex", "UIMask.png", td);
    CHECK(td.bytes.size() == 16 && td.bytes[0] == 255);
    neutralTexture(mask, "Dirt", "Dirt.png", td);
    CHECK(td.bytes.size() == 16 && td.bytes[0] == 0);
  }

  if (failures) std::fprintf(stderr, "%d failure(s)\n", failures);
  else std::printf("all fx compiler tests passed\n");
  return failures ? 1 : 0;
}
