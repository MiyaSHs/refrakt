// SPDX-License-Identifier: MIT-0
// refrakt-fx-check [root] [-D NAME=VALUE ...] [-I DIR ...] [-v] [--spirv 1.0|1.3|auto]
//                  [--validate] [--tsv FILE] [--size WxH]
// Compiles every .fx under the shader root (default ~/.local/share/refrakt/shaders),
// loads their image textures and reports per file. No GPU needed.
//   --validate  run spirv-val (from $SPIRV_VAL or PATH) on every entry point,
//               with the Vulkan target env matching the SPIR-V version
//   --tsv FILE  one line per technique: status, file, technique, first error line
//   --params fx:<file>:<technique>
//               print the effect's UI uniforms (ui_min/ui_max/ui_type/ui_label)
//               as a JSON array and exit; the file is looked up under the root,
//               then the default and the bundled shader roots (used by refrakt-panel)
// Exit status 1 if anything failed.
#include "refrakt_fx/compiler.h"

#include "effect_module.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>

#include <unistd.h>

namespace fs = std::filesystem;
using namespace refrakt::fx;

static std::string firstErrorLine(const std::string& log) {
  size_t pos = 0;
  std::string first;
  while (pos < log.size()) {
    size_t e = log.find('\n', pos);
    if (e == std::string::npos) e = log.size();
    std::string l = log.substr(pos, e - pos);
    pos = e + 1;
    if (l.empty()) continue;
    if (first.empty()) first = l;
    if (l.find("error") != std::string::npos || l.find("failed") != std::string::npos ||
        l.find("needs SPIR-V") != std::string::npos) return l;
  }
  return first;
}

static std::string clean(std::string s, const fs::path& root) {
  const std::string r = root.string() + "/";
  for (size_t p; (p = s.find(r)) != std::string::npos;) s.erase(p, r.size());
  for (auto& c : s) if (c == '\t' || c == '\n' || c == '\r') c = ' ';
  if (s.size() > 300) s.resize(300);
  return s;
}

// spirv-val one module; returns "" if valid, else the first line of its output.
static std::string validate(const std::vector<uint32_t>& words) {
  static std::string val = [] {
    const char* v = std::getenv("SPIRV_VAL");
    return std::string(v && *v ? v : "spirv-val");
  }();
  const uint32_t ver = words.size() > 1 ? words[1] : 0x10000;
  const char* env = ver <= 0x10000 ? "vulkan1.0" : "vulkan1.1";
  char tmpl[] = "/tmp/refrakt-fx-check-XXXXXX";
  const int fd = mkstemp(tmpl);
  if (fd < 0) return "mkstemp failed";
  close(fd);
  { std::ofstream o(tmpl, std::ios::binary); o.write(reinterpret_cast<const char*>(words.data()), std::streamsize(words.size() * 4)); }
  const std::string cmd = val + " --target-env " + env + " '" + tmpl + "' 2>&1";
  std::string outText;
  int rc = -1;
  if (FILE* p = popen(cmd.c_str(), "r")) {
    char buf[512];
    while (fgets(buf, sizeof buf, p)) outText += buf;
    rc = pclose(p);
  }
  fs::remove(tmpl);
  if (rc == 0) return "";
  const std::string l = firstErrorLine(outText);
  return l.empty() ? "spirv-val failed" : l;
}

static std::string jsonStr(const std::string& s) {
  std::string o = "\"";
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += char(c); }
    else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o += char(c);
  }
  return o + "\"";
}

static std::string jsonNum(float v) {
  if (!std::isfinite(v)) return "0";
  char b[32];
  std::snprintf(b, sizeof b, "%.9g", double(v));
  return b;
}

// --params: one effect's sliders as JSON. Exit 1 if it can't be compiled.
static int printParams(const std::string& name, const std::vector<fs::path>& roots, CompileOptions opts,
                       const std::vector<fs::path>& extraIncludes) {
  std::string rel, tech;
  if (!parseEffectName(name, rel, tech)) {
    std::fprintf(stderr, "not an fx: effect name: %s\n", name.c_str());
    return 2;
  }
  for (const auto& root : roots) {
    if (root.empty() || !fs::is_regular_file(root / rel)) continue;
    opts.includePaths = includePathsFor(root);
    opts.includePaths.insert(opts.includePaths.end(), extraIncludes.begin(), extraIncludes.end());
    std::string err;
    auto fx = compileFile(root / rel, opts, &err);
    if (!fx) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    UniformBlock ub;
    ub.build(*fx->module, tech);
    std::printf("[");
    bool first = true;
    for (const auto& p : ub.params()) {
      const char* type = p.kind == FxParam::Bool ? "Bool" : p.kind == FxParam::Int ? "Int"
                       : p.kind == FxParam::Color ? "Color" : "Float";
      std::printf("%s\n {\"name\": %s, \"label\": %s, \"type\": \"%s\", \"default\": %s, \"min\": %s, \"max\": %s}",
                  first ? "" : ",", jsonStr(p.name).c_str(), jsonStr(p.label).c_str(), type,
                  jsonNum(p.def).c_str(), jsonNum(p.min).c_str(), jsonNum(p.max).c_str());
      first = false;
    }
    std::printf("\n]\n");
    return 0;
  }
  std::fprintf(stderr, "%s not found under the shader roots\n", rel.c_str());
  return 1;
}

int main(int argc, char** argv) {
  fs::path root = defaultShaderRoot();
  CompileOptions opts;
  bool verbose = false, doValidate = false;
  std::string tsvPath, paramsOf;
  bool rootGiven = false;
  std::vector<fs::path> extraIncludes;  // -I DIR: searched after the root's own dirs
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "-D") && i + 1 < argc) {
      auto d = parseDefineList(argv[++i]);
      opts.defines.insert(d.begin(), d.end());
    } else if (!std::strcmp(argv[i], "-I") && i + 1 < argc) {
      extraIncludes.push_back(argv[++i]);
    } else if (!std::strcmp(argv[i], "-v")) {
      verbose = true;
    } else if (!std::strcmp(argv[i], "--validate")) {
      doValidate = true;
    } else if (!std::strcmp(argv[i], "--params") && i + 1 < argc) {
      paramsOf = argv[++i];
    } else if (!std::strcmp(argv[i], "--tsv") && i + 1 < argc) {
      tsvPath = argv[++i];
    } else if (!std::strcmp(argv[i], "--size") && i + 1 < argc) {
      unsigned w = 0, h = 0;
      if (std::sscanf(argv[++i], "%ux%u", &w, &h) == 2 && w && h) { opts.width = w; opts.height = h; }
    } else if (!std::strcmp(argv[i], "--spirv") && i + 1 < argc) {
      auto v = parseSpirvVersion(argv[++i]);
      if (!v) { std::fprintf(stderr, "bad --spirv value %s\n", argv[i]); return 2; }
      opts.spirvVersion = *v;
    } else {
      root = argv[i];
      rootGiven = true;
    }
  }
  if (!paramsOf.empty()) {
    std::vector<fs::path> roots;
    if (rootGiven) roots.push_back(root);
    roots.push_back(defaultShaderRoot());
    roots.push_back(bundledShaderRoot());
    return printParams(paramsOf, roots, opts, extraIncludes);
  }
  opts.includePaths = includePathsFor(root);
  opts.includePaths.insert(opts.includePaths.end(), extraIncludes.begin(), extraIncludes.end());
  std::map<fs::path, std::vector<std::string>> files;
  for (const auto& t : scanTechniques(root)) files[t.file].push_back(t.technique);
  std::FILE* tsv = tsvPath.empty() ? nullptr : std::fopen(tsvPath.c_str(), "w");
  if (tsv) std::fprintf(tsv, "status\tfile\ttechnique\terror\n");
  int ok = 0, bad = 0, texBad = 0, valBad = 0;
  for (const auto& [f, techs] : files) {
    std::string err;
    auto fx = compileFile(f, opts, &err);
    const std::string rel = f.lexically_relative(root).generic_string();
    if (!fx) {
      ++bad;
      std::printf("FAIL %s\n", rel.c_str());
      if (verbose) std::printf("%s\n", err.c_str());
      if (tsv)
        for (const auto& t : techs)
          std::fprintf(tsv, "fail\t%s\t%s\t%s\n", rel.c_str(), t.c_str(), clean(firstErrorLine(err), root).c_str());
      continue;
    }
    std::string texIssues;
    for (const auto& t : fx->module->textures)
      for (const auto& a : t.annotations) {
        if (a.name != "source" || !a.type.is_string()) continue;
        auto p = findTextureFile(root, f, a.value.string_data);
        TextureData td;
        std::string e;
        if (!p) e = "not found, neutral stand-in";
        else if (!loadTextureFile(*p, t, td, &e)) {}
        else continue;
        texIssues += " [" + t.name + " <- " + a.value.string_data + ": " + e + "]";
      }
    if (!texIssues.empty()) ++texBad;
    std::string valErr;
    if (doValidate)
      for (const auto& [entry, words] : fx->spirv)
        if (std::string v = validate(words); !v.empty()) { valErr = entry + ": " + v; break; }
    if (!valErr.empty()) {
      ++valBad;
      std::printf("INVALID %s: %s\n", rel.c_str(), valErr.c_str());
    } else {
      ++ok;
      std::printf("ok   %s (%zu techniques)%s\n", rel.c_str(), fx->module->techniques.size(), texIssues.c_str());
    }
    if (tsv) {
      std::set<std::string> compiled, compiledHdr;
      for (const auto& t : fx->module->techniques) compiled.insert(t.name);
      // Techniques #if'd out here may exist in another colour space (refrakt
      // compiles with BUFFER_COLOR_SPACE 2 = scRGB on HDR swapchains).
      bool missing = false;
      for (const auto& t : techs) missing |= !compiled.count(t);
      if (missing) {
        CompileOptions hdr = opts;
        hdr.colorSpace = 2;
        hdr.colorBitDepth = 16;
        if (auto h = compileFile(f, hdr))
          for (const auto& t : h->module->techniques) compiledHdr.insert(t.name);
      }
      for (const auto& t : techs) {
        const bool hdrOnly = !compiled.count(t) && compiledHdr.count(t);
        const char* st = !valErr.empty() ? "invalid" : hdrOnly ? "ok-hdr" : !compiled.count(t) ? "conditional" : !texIssues.empty() ? "ok-tex" : "ok";
        std::string note = !valErr.empty() ? valErr : hdrOnly ? "only with BUFFER_COLOR_SPACE 2 (HDR swapchain)"
                         : !compiled.count(t) ? "technique not in compiled module (#if'd out?)" : texIssues;
        std::fprintf(tsv, "%s\t%s\t%s\t%s\n", st, rel.c_str(), t.c_str(), clean(note, root).c_str());
      }
    }
  }
  if (tsv) std::fclose(tsv);
  std::printf("%d compiled, %d failed, %d invalid SPIR-V, %d with texture problems (root %s)\n", ok, bad, valBad,
              texBad, root.c_str());
  return bad || valBad ? 1 : 0;
}
