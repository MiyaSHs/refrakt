// SPDX-License-Identifier: MIT-0
// Unit tests for engine profiles: detection, SPIR-V analysis, rules, replacement checks,
// boundary counting with post / UI roles.
#include "engine_profile.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace refrakt::layer::eng;

static int g_fail = 0;
#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
      ++g_fail;                                                                  \
    }                                                                            \
  } while (0)

// Tiny hand-built SPIR-V module: one entry point, float constants, names, texture reads.
struct Spv {
  std::vector<uint32_t> w{0x07230203u, 0x00010000u, 0u, 100u, 0u};
  void op(uint32_t code, std::vector<uint32_t> a) {
    w.push_back(uint32_t(a.size() + 1) << 16 | code);
    w.insert(w.end(), a.begin(), a.end());
  }
  static std::vector<uint32_t> str(const char* s) {
    std::vector<uint32_t> o;
    const size_t n = std::strlen(s) + 1;
    for (size_t i = 0; i < n; i += 4) {
      uint32_t x = 0;
      for (size_t b = 0; b < 4 && i + b < n; ++b) x |= uint32_t(uint8_t(s[i + b])) << (8 * b);
      o.push_back(x);
    }
    return o;
  }
  void entry(uint32_t model, const char* name) {
    std::vector<uint32_t> a{model, 1u};
    auto s = str(name);
    a.insert(a.end(), s.begin(), s.end());
    op(15, a);
  }
  void name(uint32_t id, const char* n) {
    std::vector<uint32_t> a{id};
    auto s = str(n);
    a.insert(a.end(), s.begin(), s.end());
    op(5, a);
  }
  void fconst(uint32_t id, float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    op(43, {2u, id, b});
  }
};

static Spv tonemapLike() {
  Spv s;
  s.op(17, {1u});  // OpCapability Shader
  s.entry(4, "main");
  s.name(1, "PostProcessTonemap_MainPS");
  s.op(22, {2u, 32u});  // %2 = OpTypeFloat 32
  s.op(22, {3u, 64u});  // a double type: its constants are not floats
  s.fconst(10, 0.2125f);
  s.fconst(11, 0.7154f);
  s.fconst(12, 0.0721f);
  s.fconst(13, 0.2125f);  // duplicate
  s.op(43, {3u, 14u, 0u, 0x3ff00000u});  // 1.0 as double (2 words): ignored
  s.op(59, {5u, 20u, 3u});              // Output variable
  s.op(87, {6u, 21u, 22u, 23u});        // OpImageSampleImplicitLod
  s.op(87, {6u, 24u, 22u, 23u});
  s.op(95, {6u, 25u, 22u, 23u});        // OpImageFetch
  s.op(252, {});                        // OpKill
  return s;
}

int main() {
  // ---- detection
  {
    EngineHints h;
    h.process = "gmod.exe";
    CHECK(detectEngine(h) == Engine::Source);
    h = {};
    h.process = "tf_linux64";
    CHECK(detectEngine(h) == Engine::Source);
    h = {};
    h.appName = "Palworld-Win64-Shipping.exe";
    CHECK(detectEngine(h) == Engine::Unreal);
    h = {};
    h.exePath = "Z:\\home\\x\\Cyberpunk 2077\\bin\\x64\\Cyberpunk2077.exe";
    CHECK(detectEngine(h) == Engine::RedEngine);
    h = {};
    h.engineName = "UnrealEngine 5";
    CHECK(detectEngine(h) == Engine::Unreal);
    h = {};
    h.process = "vkcube";
    h.engineName = "DXVK";
    CHECK(detectEngine(h) == Engine::Unknown);
    CHECK(engineFromName("UE5") == Engine::Unreal);
    CHECK(engineFromName("none") == Engine::Unknown);
  }

  // ---- SPIR-V analysis
  const Spv t = tonemapLike();
  const SpvInfo si = analyseSpirv(t.w.data(), t.w.size());
  CHECK(si.valid);
  CHECK(si.stages == 0x10u);
  CHECK(si.entries.size() == 1 && si.entries[0] == "main");
  CHECK(si.names.size() == 1 && si.names[0] == "PostProcessTonemap_MainPS");
  CHECK(si.fconsts.size() == 3);
  CHECK(si.texReads == 3);
  CHECK(si.outputs == 1);
  CHECK(si.kill);
  CHECK(si.hash == spirvHash(t.w.data(), t.w.size()));
  {
    std::vector<uint32_t> bad = t.w;
    bad[0] = 0;
    CHECK(!analyseSpirv(bad.data(), bad.size()).valid);
    std::vector<uint32_t> trunc(t.w.begin(), t.w.end() - 1);  // OpKill fine, last OpImageFetch? cut mid-instruction
    trunc.pop_back();
    CHECK(!analyseSpirv(trunc.data(), trunc.size()).valid);
    CHECK(!analyseSpirv(nullptr, 0).valid);
  }

  // ---- rules
  {
    ShaderRule r;
    r.engine = Engine::Unreal;
    r.role = Role::Tonemap;
    r.stage = 0x10;
    r.consts = {0.2125f, 0.7154f};
    CHECK(ruleMatches(r, Engine::Unreal, si));
    CHECK(!ruleMatches(r, Engine::Source, si));  // other engine
    r.consts.push_back(0.5f);
    CHECK(!ruleMatches(r, Engine::Unreal, si));  // a constant missing
    r.consts = {};
    CHECK(!ruleMatches(r, Engine::Unreal, si));  // empty rule never matches
    r.nameAny = {"posTPROCESStonemap"};          // case-insensitive substring
    CHECK(ruleMatches(r, Engine::Unreal, si));
    r.minReads = 4;
    CHECK(!ruleMatches(r, Engine::Unreal, si));
    r.minReads = 0;
    r.stage = 0x1;  // vertex only
    CHECK(!ruleMatches(r, Engine::Unreal, si));
    ShaderRule h;
    h.role = Role::ScenePost;
    h.hashes = {si.hash};
    std::string why;
    h.name = "hash";
    const std::vector<ShaderRule> rs{r, h};
    CHECK(matchRoles(rs, Engine::Source, si, &why) == Role::ScenePost && why == "hash");
  }
  {
    int bad = -1;
    char text[256];
    std::snprintf(text, sizeof text,
                  "# comment\nsource post fs hash=%016llx\nunreal ui fs names=SlateElementPixelShader reads=1-4\n"
                  "any tonemap fs consts=0.2125,0.7154 fingerprint\nbogus post fs hash=1\nsource post fs\n"
                  "unity post xs hash=2\nsource post fs hash=zz\n",
                  (unsigned long long)si.hash);
    const auto rs = parseRules(text, &bad);
    CHECK(rs.size() == 3);
    CHECK(bad == 4);
    if (rs.size() == 3) {
      CHECK(rs[0].engine == Engine::Source && rs[0].role == Role::ScenePost && rs[0].hashes.size() == 1);
      CHECK(rs[1].role == Role::UiStart && rs[1].minReads == 1 && rs[1].maxReads == 4);
      CHECK(rs[2].engine == Engine::Unknown && rs[2].fingerprint && rs[2].consts.size() == 2);
      CHECK(matchRoles(rs, Engine::Source, si) == (Role::ScenePost | Role::Tonemap));
    }
  }
  {
    FingerprintVote v;
    v.add(Engine::Unreal, 1);
    CHECK(v.winner() == Engine::Unknown);
    v.add(Engine::Unreal, 1);  // same module twice: one vote
    CHECK(v.winner() == Engine::Unknown);
    v.add(Engine::Unreal, 2);
    CHECK(v.winner() == Engine::Unreal);
    v.add(Engine::Source, 3);  // conflicting evidence: no winner
    CHECK(v.winner() == Engine::Unknown);
  }

  // ---- replacement checks
  {
    Spv same = tonemapLike();
    same.fconst(30, 2.0f);
    CHECK(replacementProblem(si, same.w.data(), same.w.size() * 4).empty());
    Spv vs;
    vs.entry(0, "main");
    CHECK(!replacementProblem(si, vs.w.data(), vs.w.size() * 4).empty());  // other stage
    Spv other;
    other.entry(4, "PSMain");
    CHECK(!replacementProblem(si, other.w.data(), other.w.size() * 4).empty());  // other entry point
    CHECK(!replacementProblem(si, same.w.data(), 7).empty());
  }

  // ---- boundaries
  {
    BoundaryState b;
    CHECK(boundaryIndex(b, Role::None, false) == -1);  // not armed
    b.scene();
    CHECK(boundaryIndex(b, Role::None, false) == 0);   // generic: first draw after the scene
    CHECK(boundaryIndex(b, Role::ScenePost, false) == -1);  // the post composite re-arms
    CHECK(b.posts == 1);
    CHECK(boundaryIndex(b, Role::None, false) == 0);   // first UI draw after the post pass
    CHECK(boundaryIndex(b, Role::None, false) == 1);
    b.scene();
    CHECK(boundaryIndex(b, Role::None, true) == -1);   // UI rule: not yet the UI shader
    CHECK(boundaryIndex(b, Role::UiStart, true) == 0);
    CHECK(boundaryIndex(b, Role::None, true) == 1);    // once the UI started, every draw counts
  }
  {
    // Source structure: scene, 2 fullscreen draws, bloom at 1/4 res, post composite, UI
    BoundaryState b;
    b.scene();
    CHECK(boundaryIndex(b, Role::None, false, true) == -1);  // before the bloom: not a boundary
    CHECK(boundaryIndex(b, Role::None, false, true) == -1);
    noteTarget(b, 1920, 1080, 1920, 1080);  // full-size: not bloom
    CHECK(!b.small);
    noteTarget(b, 480, 270, 1920, 1080);
    CHECK(b.small);
    CHECK(boundaryIndex(b, Role::None, false, true) == -1);  // post composite
    CHECK(b.posts == 1 && !b.small);
    CHECK(boundaryIndex(b, Role::None, false, true) == 0);   // first HUD draw
    const BoundaryState u = BoundaryState::unpack(b.pack());
    CHECK(u.armed && u.posts == 1 && u.j == 1 && !u.small && !u.uiSeen);
    CHECK(b.sceneEnded());
    b.snapped = true;
    CHECK(BoundaryState::unpack(b.pack()).snapped);
    BoundaryState n;
    noteTarget(n, 480, 270, 1920, 1080);  // not armed: nothing
    CHECK(!n.small);
  }

  if (g_fail) std::fprintf(stderr, "%d failure(s)\n", g_fail);
  {  // built-in Unreal rules, on summaries shaped like the Palworld modules (spv_scan.py output)
    SpvInfo tm;
    tm.valid = true;
    tm.words = 3442;
    tm.stages = 0x10;  // fragment
    tm.fconsts = {-0.5f, -0.055f, 0.0f, 0.015625f, 0.5f, 0.96875f, 1.0f, 1.055f, 12.92f};
    tm.texReads = 4;
    tm.img3d = 1;
    const auto& rules = builtinRules();
    CHECK(matchRoles(rules, Engine::Unreal, tm) == (Role::ScenePost | Role::Tonemap));
    CHECK(matchRoles(rules, Engine::Source, tm) == Role::None);
    SpvInfo slate;
    slate.valid = true;
    slate.words = 898;
    slate.stages = 0x10;  // fragment
    slate.fconsts = {-2.0f, -0.25f, -0.055f, 0.0f, 0.00313067f, 0.25f, 0.416667f, 1.0f, 1.055f, 12.92f};
    slate.texReads = 1;
    CHECK(matchRoles(rules, Engine::Unreal, slate) == Role::UiStart);
    SpvInfo tm2 = tm;  // the tonemapper also has the sRGB literals but 4 reads: not UI
    CHECK(!has(matchRoles(rules, Engine::Unreal, tm2), Role::UiStart));
    SpvInfo lut = tm;  // CombineLUTs: no texture reads, no 3D sampled image
    lut.texReads = 0;
    lut.img3d = 0;
    CHECK(matchRoles(rules, Engine::Unreal, lut) == Role::None);
  }
  return g_fail ? 1 : 0;
}
