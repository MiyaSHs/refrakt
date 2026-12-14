// SPDX-License-Identifier: MIT-0
#include "engine_profile.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

namespace refrakt::layer::eng {

namespace {

std::string lower(std::string_view s) {
  std::string o(s);
  for (char& c : o) c = char(std::tolower(static_cast<unsigned char>(c)));
  return o;
}

std::string_view base(std::string_view p) {
  const size_t i = p.find_last_of("/\\");
  return i == std::string_view::npos ? p : p.substr(i + 1);
}

bool contains(std::string_view hay, std::string_view needle) { return hay.find(needle) != std::string_view::npos; }

bool icontains(std::string_view hay, std::string_view needle) {
  if (needle.empty()) return true;
  if (needle.size() > hay.size()) return false;
  for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
    size_t k = 0;
    while (k < needle.size() &&
           std::tolower(static_cast<unsigned char>(hay[i + k])) == std::tolower(static_cast<unsigned char>(needle[k])))
      ++k;
    if (k == needle.size()) return true;
  }
  return false;
}

// SPIR-V literal string at words [w, end): returns it and the words it used.
std::string spvString(const uint32_t* w, size_t n, size_t* used) {
  std::string s;
  size_t i = 0;
  for (; i < n; ++i) {
    const uint32_t x = w[i];
    bool end = false;
    for (int b = 0; b < 4; ++b) {
      const char c = char((x >> (8 * b)) & 0xffu);
      if (!c) {
        end = true;
        break;
      }
      s.push_back(c);
    }
    if (end) {
      ++i;
      break;
    }
  }
  if (used) *used = i;
  return s;
}

uint32_t stageOfModel(uint32_t m) {
  switch (m) {
    case 0: return 0x1;      // Vertex
    case 1: return 0x2;      // TessellationControl
    case 2: return 0x4;      // TessellationEvaluation
    case 3: return 0x8;      // Geometry
    case 4: return 0x10;     // Fragment
    case 5: return 0x20;     // GLCompute
    case 5267: case 5364: return 0x40;  // Task NV / EXT
    case 5268: case 5365: return 0x80;  // Mesh NV / EXT
    default: return 0;
  }
}

constexpr size_t kMaxNames = 256, kMaxConsts = 512;

}  // namespace

const char* engineName(Engine e) {
  switch (e) {
    case Engine::Source: return "Source";
    case Engine::Unreal: return "Unreal";
    case Engine::RedEngine: return "REDengine";
    case Engine::Unity: return "Unity";
    default: return "unknown";
  }
}

Engine engineFromName(std::string_view s) {
  const std::string l = lower(s);
  if (l == "source" || l == "source1") return Engine::Source;
  if (l == "unreal" || l == "ue" || l == "ue4" || l == "ue5") return Engine::Unreal;
  if (l == "red" || l == "redengine" || l == "red4") return Engine::RedEngine;
  if (l == "unity") return Engine::Unity;
  return Engine::Unknown;
}

Engine detectEngine(const EngineHints& h) {
  const std::string names[3] = {lower(base(h.process)), lower(base(h.appName)), lower(base(h.exePath))};
  const std::string path = lower(h.exePath), eng = lower(h.engineName);
  for (const std::string& n : names) {
    if (n.empty()) continue;
    // Source 1 (SDK 2013 and branches): hl2 launcher names, per-game launchers
    static const char* const src[] = {"hl2.exe", "hl2_win64.exe", "hl2_linux", "hl2_osx", "gmod.exe",
                                      "tf.exe", "tf_win64.exe", "tf_linux64", "portal2.exe", "portal2_linux",
                                      "left4dead2.exe", "left4dead2_linux", "bms.exe", "hl2mp_win64.exe"};
    for (const char* s : src)
      if (n == s) return Engine::Source;
    // Unreal 4/5: <Project>-<Platform>-Shipping(.exe) is the packaged game binary
    if (contains(n, "-win64-shipping") || contains(n, "-wingdk-shipping") || contains(n, "-linux-shipping") ||
        contains(n, "-win64-test") || contains(n, "-wingdk-test"))
      return Engine::Unreal;
    if (n == "cyberpunk2077.exe" || n == "witcher3.exe") return Engine::RedEngine;
    if (n == "sons of the forest.exe" || n == "sonsoftheforest.exe") return Engine::Unity;
  }
  if (contains(path, "/garrysmod/bin/") || contains(path, "/team fortress 2/")) return Engine::Source;
  if (contains(eng, "unreal")) return Engine::Unreal;
  if (eng == "unity") return Engine::Unity;
  return Engine::Unknown;
}

uint64_t spirvHash(const uint32_t* code, size_t words) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < words; ++i)
    for (int b = 0; b < 4; ++b) {
      h ^= (code[i] >> (8 * b)) & 0xffu;
      h *= 1099511628211ull;
    }
  return h;
}

SpvInfo analyseSpirv(const uint32_t* code, size_t words) {
  SpvInfo s;
  if (!code || words < 5 || code[0] != 0x07230203u) return s;
  s.words = uint32_t(words);
  s.hash = spirvHash(code, words);
  std::vector<uint32_t> f32;  // ids of 32-bit float types
  auto isF32 = [&](uint32_t id) { return std::find(f32.begin(), f32.end(), id) != f32.end(); };
  auto addName = [&](std::string n) {
    if (!n.empty() && s.names.size() < kMaxNames) s.names.push_back(std::move(n));
  };
  size_t i = 5;
  while (i < words) {
    const uint32_t op = code[i] & 0xffffu, n = code[i] >> 16;
    if (n == 0 || i + n > words) return s;  // malformed: valid stays false
    const uint32_t* a = code + i + 1;       // operands
    const size_t na = n - 1;
    ++s.instrs;
    switch (op) {
      case 15:  // OpEntryPoint model id name interface...
        if (na >= 3) {
          s.stages |= stageOfModel(a[0]);
          s.entries.push_back(spvString(a + 2, na - 2, nullptr));
        }
        break;
      case 5:  // OpName target name
        if (na >= 2) addName(spvString(a + 1, na - 1, nullptr));
        break;
      case 6:  // OpMemberName type member name
        if (na >= 3) addName(spvString(a + 2, na - 2, nullptr));
        break;
      case 7:  // OpString id string
        if (na >= 2) addName(spvString(a + 1, na - 1, nullptr));
        break;
      case 3:  // OpSource lang version [file] [source]
        if (na >= 4) addName(spvString(a + 3, na - 3, nullptr).substr(0, 4096));
        break;
      case 22:  // OpTypeFloat result width
        if (na >= 2 && a[1] == 32) f32.push_back(a[0]);
        break;
      case 43:  // OpConstant type result value
      case 50:  // OpSpecConstant
        if (na == 3 && isF32(a[0]) && s.fconsts.size() < kMaxConsts) {
          float f;
          std::memcpy(&f, &a[2], 4);
          if (std::isfinite(f)) s.fconsts.push_back(f);
        }
        break;
      case 25:  // OpTypeImage result sampledType Dim depth arrayed MS sampled format
        if (na >= 7 && a[2] == 2) (a[6] == 2 ? s.storage3d : s.img3d) += 1;
        break;
      case 59:  // OpVariable type result storage
        if (na >= 3 && a[2] == 3) ++s.outputs;
        break;
      case 87: case 88: case 89: case 90: case 91: case 92: case 93: case 94:  // OpImageSample*
      case 95: case 96: case 97: case 98:                                        // Fetch, Gather, DrefGather, Read
      case 305: case 306: case 307: case 308: case 309: case 310: case 311: case 312: case 313: case 314:
      case 315: case 320:  // sparse variants
        ++s.texReads;
        break;
      case 99:  // OpImageWrite
        ++s.texWrites;
        break;
      case 252: case 4416: case 5380:
        s.kill = true;
        break;
      default: break;
    }
    i += n;
  }
  std::sort(s.fconsts.begin(), s.fconsts.end());
  s.fconsts.erase(std::unique(s.fconsts.begin(), s.fconsts.end()), s.fconsts.end());
  s.valid = true;
  return s;
}

std::string roleNames(Role r) {
  std::string o;
  auto add = [&](Role x, const char* n) {
    if (!has(r, x)) return;
    if (!o.empty()) o += '|';
    o += n;
  };
  add(Role::ScenePost, "post");
  add(Role::Tonemap, "tonemap");
  add(Role::UiStart, "ui");
  return o.empty() ? "-" : o;
}

bool ruleMatches(const ShaderRule& r, Engine e, const SpvInfo& s) {
  if (!s.valid) return false;
  if (r.engine != Engine::Unknown && r.engine != e) return false;
  if (r.stage && !(s.stages & r.stage)) return false;
  if (!r.hashes.empty() && std::find(r.hashes.begin(), r.hashes.end(), s.hash) == r.hashes.end()) return false;
  if (s.texReads < r.minReads || s.texReads > r.maxReads) return false;
  if (s.words < r.minWords || s.words > r.maxWords) return false;
  if (s.img3d < r.minImg3d || s.storage3d < r.minStorage3d) return false;
  for (float c : r.consts) {
    const float tol = std::max(r.tol * std::fabs(c), 1e-7f);
    auto it = std::lower_bound(s.fconsts.begin(), s.fconsts.end(), c - tol);
    if (it == s.fconsts.end() || *it > c + tol) return false;
  }
  if (!r.nameAny.empty()) {
    bool any = false;
    for (const std::string& want : r.nameAny) {
      for (const std::string& n : s.entries) any = any || icontains(n, want);
      for (const std::string& n : s.names) any = any || icontains(n, want);
      if (any) break;
    }
    if (!any) return false;
  }
  // a rule must say something: an empty rule never matches
  return !r.hashes.empty() || !r.consts.empty() || !r.nameAny.empty() || r.minImg3d || r.minStorage3d;
}

Role matchRoles(std::span<const ShaderRule> rules, Engine e, const SpvInfo& s, std::string* why) {
  Role out = Role::None;
  for (const ShaderRule& r : rules)
    if (ruleMatches(r, e, s)) {
      if (why && out == Role::None) *why = r.name;
      out = out | r.role;
    }
  return out;
}

std::vector<ShaderRule> parseRules(std::string_view text, int* errors) {
  std::vector<ShaderRule> out;
  int bad = 0;
  size_t pos = 0, lineNo = 0;
  auto splitList = [](std::string_view v) {
    std::vector<std::string> o;
    size_t p = 0;
    while (p <= v.size()) {
      size_t q = v.find(',', p);
      if (q == std::string_view::npos) q = v.size();
      if (q > p) o.emplace_back(v.substr(p, q - p));
      p = q + 1;
    }
    return o;
  };
  while (pos < text.size()) {
    size_t e = text.find('\n', pos);
    if (e == std::string_view::npos) e = text.size();
    std::string_view line = text.substr(pos, e - pos);
    pos = e + 1;
    ++lineNo;
    if (size_t c = line.find('#'); c != std::string_view::npos) line = line.substr(0, c);
    std::vector<std::string> tok;
    {
      size_t p = 0;
      while (p < line.size()) {
        while (p < line.size() && std::isspace(static_cast<unsigned char>(line[p]))) ++p;
        size_t q = p;
        while (q < line.size() && !std::isspace(static_cast<unsigned char>(line[q]))) ++q;
        if (q > p) tok.emplace_back(line.substr(p, q - p));
        p = q;
      }
    }
    if (tok.empty()) continue;
    if (tok.size() < 4) {
      ++bad;
      continue;
    }
    ShaderRule r;
    r.name = "user:" + std::to_string(lineNo);
    const std::string en = lower(tok[0]);
    r.engine = en == "any" ? Engine::Unknown : engineFromName(en);
    const std::string ro = lower(tok[1]);
    r.role = ro == "post" ? Role::ScenePost : ro == "tonemap" ? Role::Tonemap : ro == "ui" ? Role::UiStart : Role::None;
    const std::string st = lower(tok[2]);
    r.stage = st == "vs" ? 0x1u : st == "fs" ? 0x10u : st == "cs" ? 0x20u : st == "any" ? 0u : 0xffffffffu;
    bool ok = (en == "any" || r.engine != Engine::Unknown) && r.role != Role::None && r.stage != 0xffffffffu;
    for (size_t t = 3; ok && t < tok.size(); ++t) {
      const std::string& kv = tok[t];
      const size_t eq = kv.find('=');
      const std::string k = lower(kv.substr(0, eq)), v = eq == std::string::npos ? "" : kv.substr(eq + 1);
      char* end = nullptr;
      if (k == "fingerprint") {
        r.fingerprint = true;
      } else if (k == "hash") {
        for (const std::string& h : splitList(v)) {
          const uint64_t x = std::strtoull(h.c_str(), &end, 16);
          if (!end || *end || h.empty()) ok = false;
          else r.hashes.push_back(x);
        }
      } else if (k == "consts") {
        for (const std::string& f : splitList(v)) {
          const float x = std::strtof(f.c_str(), &end);
          if (!end || *end || f.empty()) ok = false;
          else r.consts.push_back(x);
        }
      } else if (k == "names") {
        r.nameAny = splitList(v);
      } else if (k == "reads" || k == "words") {
        const size_t d = v.find('-');
        const uint32_t lo = uint32_t(std::strtoul(v.substr(0, d).c_str(), nullptr, 10));
        const uint32_t hi = d == std::string::npos ? lo : uint32_t(std::strtoul(v.substr(d + 1).c_str(), nullptr, 10));
        (k == "reads" ? r.minReads : r.minWords) = lo;
        (k == "reads" ? r.maxReads : r.maxWords) = hi;
      } else if (k == "img3d" || k == "storage3d") {
        (k == "img3d" ? r.minImg3d : r.minStorage3d) = uint32_t(std::strtoul(v.c_str(), &end, 10));
        if (!end || *end || v.empty()) ok = false;
      } else if (k == "tol") {
        r.tol = std::strtof(v.c_str(), &end);
        if (!end || *end) ok = false;
      } else {
        ok = false;
      }
    }
    ok = ok && (!r.hashes.empty() || !r.consts.empty() || !r.nameAny.empty() || r.minImg3d || r.minStorage3d);
    if (ok) out.push_back(std::move(r));
    else ++bad;
  }
  if (errors) *errors = bad;
  return out;
}

void FingerprintVote::add(Engine e, uint64_t h) {
  for (const E& x : seen_)
    if (x.e == e && x.h == h) return;
  if (seen_.size() < 4096) seen_.push_back({e, h});
}

Engine FingerprintVote::winner(int need) const {
  int n[5] = {};
  for (const E& x : seen_) ++n[int(x.e)];
  int best = 0;
  for (int i = 1; i < 5; ++i)
    if (n[i] > n[best]) best = i;
  int others = 0;
  for (int i = 1; i < 5; ++i)
    if (i != best) others += n[i];
  return best && n[best] >= need && others == 0 ? Engine(best) : Engine::Unknown;
}

std::string replacementProblem(const SpvInfo& orig, const uint32_t* code, size_t bytes) {
  if (!code || bytes < 20 || bytes % 4) return "not word-aligned SPIR-V";
  const SpvInfo r = analyseSpirv(code, bytes / 4);
  if (!r.valid) return "invalid SPIR-V (magic or instruction stream)";
  if (r.stages != orig.stages) return "different shader stages";
  std::vector<std::string> a = orig.entries, b = r.entries;
  std::sort(a.begin(), a.end());
  std::sort(b.begin(), b.end());
  if (a != b) return "different entry points";
  return {};
}

uint64_t BoundaryState::pack() const {
  return uint64_t(armed) | uint64_t(uiSeen) << 1 | uint64_t(small) << 2 | uint64_t(snapped) << 3 |
         uint64_t(std::min(posts, 255u)) << 8 |
         uint64_t(std::min(j, 0xffffffu)) << 16;
}
BoundaryState BoundaryState::unpack(uint64_t v) {
  BoundaryState b;
  b.armed = v & 1;
  b.uiSeen = (v >> 1) & 1;
  b.small = (v >> 2) & 1;
  b.snapped = (v >> 3) & 1;
  b.posts = uint32_t(v >> 8) & 0xffu;
  b.j = uint32_t(v >> 16) & 0xffffffu;
  return b;
}

void noteTarget(BoundaryState& st, uint32_t w, uint32_t h, uint32_t uw, uint32_t uh) {
  if (st.armed && w && h && uw && uh && 2 * w <= uw && 2 * h <= uh) st.small = true;
}

int boundaryIndex(BoundaryState& st, Role roles, bool uiRule, bool postAfterSmall) {
  if (has(roles, Role::ScenePost) || (postAfterSmall && st.small)) {
    st.post();
    return -1;
  }
  if (!st.armed) return -1;
  // with the structural post rule the UI only starts after the post composite: draws between the
  // scene and the bloom (Source: 2 fullscreen passes) are not boundaries
  if (postAfterSmall && !st.posts) return -1;
  if (uiRule && !st.uiSeen) {
    if (!has(roles, Role::UiStart)) return -1;
    st.uiSeen = true;
  }
  return int(st.j++);
}

}  // namespace refrakt::layer::eng
