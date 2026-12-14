// SPDX-License-Identifier: MIT-0
#include "refrakt_fx/compiler.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

namespace fs = std::filesystem;

namespace refrakt::fx {

fs::path defaultShaderRoot() {
  if (const char* x = std::getenv("REFRAKT_SHADER_DIR"); x && *x) return fs::path(x);
  if (const char* x = std::getenv("XDG_DATA_HOME"); x && *x) return fs::path(x) / "refrakt" / "shaders";
  if (const char* h = std::getenv("HOME"); h && *h) return fs::path(h) / ".local/share/refrakt/shaders";
  return {};
}

fs::path bundledShaderRoot() {
  std::error_code ec;
  if (const char* x = std::getenv("REFRAKT_FX_BUNDLED_DIR"); x && *x) return fs::path(x);
  std::vector<fs::path> c;
  if (const char* x = std::getenv("XDG_DATA_HOME"); x && *x) c.push_back(fs::path(x) / "refrakt/fx-bundled");
  else if (const char* h = std::getenv("HOME"); h && *h) c.push_back(fs::path(h) / ".local/share/refrakt/fx-bundled");
  c.push_back("/usr/local/share/refrakt/fx-bundled");
  c.push_back("/usr/share/refrakt/fx-bundled");
#ifdef REFRAKT_FX_SOURCE_BUNDLED
  c.push_back(REFRAKT_FX_SOURCE_BUNDLED);  // build-tree runs
#endif
  for (const auto& d : c)
    if (fs::is_directory(d, ec)) return d;
  return {};
}

std::vector<SearchPath> parseSearchPaths(std::string_view list, const fs::path& base) {
  std::vector<SearchPath> out;
  size_t start = 0;
  while (start <= list.size()) {
    size_t end = list.find(',', start);
    if (end == std::string_view::npos) end = list.size();
    std::string item(list.substr(start, end - start));
    start = end + 1;
    while (!item.empty() && std::isspace(static_cast<unsigned char>(item.front()))) item.erase(item.begin());
    while (!item.empty() && std::isspace(static_cast<unsigned char>(item.back()))) item.pop_back();
    if (item.size() >= 2 && (item.front() == '"' || item.front() == '\'') && item.back() == item.front())
      item = item.substr(1, item.size() - 2);
    std::replace(item.begin(), item.end(), '\\', '/');
    if (!item.empty()) {
      SearchPath sp;
      sp.recursive = false;
      if (item.size() >= 2 && item.compare(item.size() - 2, 2, "**") == 0) {
        sp.recursive = true;
        item.resize(item.size() - 2);
      }
      while (item.size() > 1 && item.back() == '/') item.pop_back();
      if (item.empty()) item = ".";
      if (item.rfind("~/", 0) == 0 || item == "~") {
        const char* h = std::getenv("HOME");
        item = std::string(h ? h : "") + item.substr(1);
      }
      fs::path p(item);
      if (p.is_relative() && !base.empty()) p = base / p;
      std::string n = p.lexically_normal().generic_string();
      while (n.size() > 1 && n.back() == '/') n.pop_back();
      sp.dir = n;
      if (std::find(out.begin(), out.end(), sp) == out.end()) out.push_back(std::move(sp));
    }
    if (end == list.size()) break;
  }
  return out;
}

static std::string stripComments(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    if (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '/') {
      while (i < s.size() && s[i] != '\n') ++i;
    } else if (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '*') {
      i += 2;
      while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/')) { if (s[i] == '\n') out += '\n'; ++i; }
      i += 2;
    } else if (s[i] == '"') {
      // String contents are blanked ("place this technique before ..." in a tooltip).
      out += s[i++];
      while (i < s.size() && s[i] != '"' && s[i] != '\n') { if (s[i] == '\\') { out += ' '; ++i; } if (i < s.size()) { out += ' '; ++i; } }
      if (i < s.size()) out += s[i++];
    } else if (s[i] == '#' && (i == 0 || s.find_last_not_of(" \t", i - 1) == std::string_view::npos ||
                               s[s.find_last_not_of(" \t", i - 1)] == '\n')) {
      // Preprocessor directives (and their '\' continuations) are dropped:
      // a technique inside a #define is not a technique name.
      while (i < s.size() && s[i] != '\n') {
        if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == '\n') { out += '\n'; i += 2; continue; }
        ++i;
      }
    } else {
      out += s[i++];
    }
  }
  return out;
}

static bool isIdent(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }

std::vector<std::string> findTechniqueNames(std::string_view source) {
  const std::string s = stripComments(source);
  std::vector<std::string> names;
  std::set<std::string> seen;
  static constexpr std::string_view kw = "technique";
  for (size_t pos = s.find(kw); pos != std::string::npos; pos = s.find(kw, pos + kw.size())) {
    if (pos > 0 && isIdent(s[pos - 1])) continue;
    size_t i = pos + kw.size();
    if (i >= s.size() || !std::isspace(static_cast<unsigned char>(s[i]))) continue;
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    size_t b = i;
    while (i < s.size() && isIdent(s[i])) ++i;
    if (i == b || std::isdigit(static_cast<unsigned char>(s[b]))) continue;
    std::string n(s.substr(b, i - b));
    if (seen.insert(n).second) names.push_back(std::move(n));
  }
  return names;
}

// A file without a lexical technique may declare it in an included header
// under a macro name it #defines first (prod80's LUT packs: `#define
// PD80_Technique_Name prod80_02_Cinetools_LUT` + `#include "PD80_LUT_v2.fxh"`,
// whose `technique PD80_Technique_Name` is the real one). Follow the quoted
// includes next to the file (one level) and substitute simple object-like
// #defines of the file itself; a name that stays a macro is dropped.
static std::string readFile(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) return {};
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

std::vector<std::string> findTechniqueNamesViaIncludes(std::string_view source, const fs::path& dir) {
  std::map<std::string, std::string> defs;
  std::vector<std::string> includes;
  std::istringstream lines{std::string(source)};
  for (std::string l; std::getline(lines, l);) {
    size_t i = l.find_first_not_of(" \t");
    if (i == std::string::npos || l[i] != '#') continue;
    i = l.find_first_not_of(" \t", i + 1);
    if (i == std::string::npos) continue;
    if (l.compare(i, 6, "define") == 0) {
      std::istringstream w(l.substr(i + 6));
      std::string k, v;
      w >> k >> v;
      if (!k.empty() && k.find('(') == std::string::npos && !v.empty() &&
          std::all_of(v.begin(), v.end(), isIdent))
        defs[k] = v;
    } else if (l.compare(i, 7, "include") == 0) {
      size_t a = l.find('"', i), b = a == std::string::npos ? a : l.find('"', a + 1);
      if (b != std::string::npos) includes.push_back(l.substr(a + 1, b - a - 1));
    }
  }
  std::vector<std::string> out;
  for (const auto& inc : includes) {
    const std::string src = readFile(dir / inc);
    if (src.empty()) continue;
    for (auto n : findTechniqueNames(src)) {
      for (int k = 0; k < 4 && defs.count(n); ++k) n = defs[n];
      if (!defs.count(n) && std::find(out.begin(), out.end(), n) == out.end()) {
        // still a macro of the header itself (not set by the file): not a usable name
        bool headerMacro = src.find("#define " + n) != std::string::npos;
        if (!headerMacro) out.push_back(std::move(n));
      }
    }
  }
  return out;
}

static bool isFxFile(const fs::path& p) {
  std::string e = p.extension().string();
  for (auto& c : e) c = char(std::tolower(static_cast<unsigned char>(c)));
  return e == ".fx";
}

std::vector<TechniqueRef> scanTechniques(const fs::path& root, bool recursive) {
  std::vector<TechniqueRef> out;
  std::error_code ec;
  if (root.empty() || !fs::is_directory(root, ec)) return out;
  std::vector<fs::path> files;
  if (recursive) {
    for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::follow_directory_symlink |
                                                              fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
      if (it->is_regular_file(ec) && isFxFile(it->path())) files.push_back(it->path());
    }
  } else {
    for (auto it = fs::directory_iterator(root, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::directory_iterator(); it.increment(ec))
      if (it->is_regular_file(ec) && isFxFile(it->path())) files.push_back(it->path());
  }
  std::sort(files.begin(), files.end());
  for (const auto& f : files) {
    std::ifstream in(f, std::ios::binary);
    if (!in) continue;
    std::stringstream ss;
    ss << in.rdbuf();
    // Lexical: a symlinked repo keeps its link name (fs::relative resolves links).
    const std::string rel = f.lexically_relative(root).generic_string();
    auto names = findTechniqueNames(ss.str());
    if (names.empty()) names = findTechniqueNamesViaIncludes(ss.str(), f.parent_path());
    for (auto& t : names) out.push_back({f, rel, std::move(t)});
  }
  return out;
}

std::vector<fs::path> includePathsFor(const fs::path& root, bool recursive) {
  std::vector<fs::path> out;
  std::error_code ec;
  if (root.empty() || !fs::is_directory(root, ec)) return out;
  out.push_back(root);
  if (!recursive) return out;
  std::set<fs::path> dirs;
  for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::follow_directory_symlink |
                                                            fs::directory_options::skip_permission_denied, ec);
       !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
    if (!it->is_regular_file(ec)) continue;
    const auto ext = it->path().extension();
    if (ext == ".fxh" || ext == ".fx") dirs.insert(it->path().parent_path());
  }
  for (const auto& d : dirs)
    if (d != root) out.push_back(d);
  return out;
}

std::vector<fs::path> orderIncludePaths(std::vector<fs::path> paths, const fs::path& effectFile) {
  if (effectFile.empty()) return paths;
  const fs::path dir = effectFile.parent_path().lexically_normal();
  auto common = [&](const fs::path& p) {
    size_t n = 0;
    auto a = dir.begin();
    for (auto b = p.begin(); a != dir.end() && b != p.end() && *a == *b; ++a, ++b) ++n;
    return n;
  };
  auto official = [](const fs::path& p) {
    for (const auto& c : p)
      if (c == "reshade-core") return true;
    return false;
  };
  std::vector<std::pair<size_t, bool>> key(paths.size());
  for (size_t i = 0; i < paths.size(); ++i) {
    const fs::path n = paths[i].lexically_normal();
    key[i] = {common(n), official(n)};
  }
  std::vector<size_t> idx(paths.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  // Only directories deeper than the shared shader root get a prefix bonus:
  // the root itself (and its parents) keep their place.
  size_t rootDepth = SIZE_MAX;
  for (const auto& k : key) rootDepth = std::min(rootDepth, k.first);
  std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
    const size_t ca = key[a].first > rootDepth ? key[a].first : 0;
    const size_t cb = key[b].first > rootDepth ? key[b].first : 0;
    if (ca != cb) return ca > cb;
    return key[a].second && !key[b].second;
  });
  std::vector<fs::path> out;
  out.reserve(paths.size());
  for (size_t i : idx) out.push_back(std::move(paths[i]));
  return out;
}

std::string TechniqueRef::encodeEffectPath(std::string_view rel) {
  std::string out;
  for (char c : rel) {
    if (c == ' ') out += "%20";
    else if (c == ',') out += "%2C";
    else if (c == '%') out += "%25";
    else out += c;
  }
  return out;
}

static std::string decodeEffectPath(std::string_view s) {
  std::string out;
  auto hex = [](char c) {
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
  };
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '%' && i + 2 < s.size() && hex(s[i + 1]) >= 0 && hex(s[i + 2]) >= 0) {
      out += static_cast<char>(hex(s[i + 1]) * 16 + hex(s[i + 2]));
      i += 2;
    } else {
      out += s[i];
    }
  }
  return out;
}

bool parseEffectName(std::string_view name, std::string& relFile, std::string& technique) {
  if (name.substr(0, 3) != "fx:") return false;
  name.remove_prefix(3);
  const size_t c = name.rfind(':');
  if (c == std::string_view::npos || c == 0 || c + 1 >= name.size()) return false;
  relFile = decodeEffectPath(name.substr(0, c));
  technique = std::string(name.substr(c + 1));
  return true;
}

}  // namespace refrakt::fx
