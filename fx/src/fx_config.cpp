// SPDX-License-Identifier: MIT-0
// [fx] ini section -> preprocessor defines (pure, no Vulkan).
#include "refrakt_fx/compiler.h"

#include <algorithm>
#include <cctype>

namespace refrakt::fx {

static std::string trim(std::string_view s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

// The core ini parser lower-cases keys, so one-key-per-macro entries are
// upper-cased back (ReShade macros are upper case by convention). Use
// `defines = ...` for mixed-case macro names.
static bool isReservedKey(std::string_view k) {
  return k == "defines" || k == "shader_dir" || k == "enabled" || k == "spirv" || k == "depth_ratio" || k == "search_paths" ||
         k == "texture_paths" || k.rfind("defines.", 0) == 0;
}
static std::optional<std::string> macroName(std::string_view k) {
  if (k.empty() || isReservedKey(k) || std::isdigit(static_cast<unsigned char>(k[0]))) return std::nullopt;
  std::string out;
  for (char c : k) {
    const auto u = static_cast<unsigned char>(c);
    if (!(std::isalnum(u) || c == '_')) return std::nullopt;
    out += static_cast<char>(std::toupper(u));
  }
  return out;
}

std::map<std::string, std::string> parseDefineList(std::string_view list) {
  std::map<std::string, std::string> out;
  int depth = 0;
  size_t start = 0;
  auto flush = [&](size_t end) {
    const std::string item = trim(list.substr(start, end - start));
    if (item.empty()) return;
    const size_t eq = item.find('=');
    std::string k = trim(std::string_view(item).substr(0, eq));
    std::string v = eq == std::string::npos ? "1" : trim(std::string_view(item).substr(eq + 1));
    if (v.empty()) v = "1";
    if (!k.empty()) out[k] = v;
  };
  for (size_t i = 0; i < list.size(); ++i) {
    if (list[i] == '(') ++depth;
    else if (list[i] == ')' && depth > 0) --depth;
    else if (list[i] == ',' && depth == 0) { flush(i); start = i + 1; }
  }
  flush(list.size());
  return out;
}

std::map<std::string, std::string> definesFromFxSection(const std::map<std::string, std::string>& section) {
  std::map<std::string, std::string> out;
  if (auto it = section.find("defines"); it != section.end()) out = parseDefineList(it->second);
  for (const auto& [k, v] : section)
    if (auto m = macroName(k)) out[*m] = trim(v).empty() ? "1" : trim(v);
  return out;
}

std::map<std::string, std::map<std::string, std::string>> fileDefinesFromFxSection(
    const std::map<std::string, std::string>& section) {
  std::map<std::string, std::map<std::string, std::string>> out;
  for (const auto& [k, v] : section) {
    if (k.rfind("defines.", 0) != 0 || k.size() <= 8) continue;
    auto d = parseDefineList(v);
    if (!d.empty()) out[k.substr(8)] = std::move(d);
  }
  return out;
}

static std::vector<std::string> pathParts(std::string_view p) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : p) {
    if (c == '/' || c == '\\') {
      if (!cur.empty() && cur != ".") out.push_back(cur);
      cur.clear();
    } else {
      cur += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
  }
  if (!cur.empty() && cur != ".") out.push_back(cur);
  return out;
}

bool fileSpecMatches(std::string_view spec, std::string_view relFile) {
  const auto a = pathParts(spec), b = pathParts(relFile);
  if (a.empty() || a.size() > b.size()) return false;
  return std::equal(a.rbegin(), a.rend(), b.rbegin());
}

}  // namespace refrakt::fx
