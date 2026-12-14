// SPDX-License-Identifier: MIT-0
// Locale-independent number parsing / formatting. The layer runs inside the game's
// process, and some games set the process locale (the JVM calls setlocale(LC_ALL, ""):
// Minecraft under a pt_BR/de_DE locale made strtod() stop at the '.' of "0.45", so every
// effects.json entry and ini number failed to parse and all effects were dropped).
// std::from_chars / std::to_chars never look at the locale.
#pragma once

#include <charconv>
#include <cstring>
#include <string>
#include <string_view>

namespace refrakt {

// strtod-like: skips leading blanks and one '+', parses a decimal number with '.'.
// Returns the end of the number, or `s` if there is none (like strtod's endptr).
inline const char* parseDouble(const char* s, double* out) {
  const char* p = s;
  while (*p == ' ' || *p == '\t') ++p;
  if (*p == '+' && p[1] != '-') ++p;
  double v = 0;
  auto r = std::from_chars(p, p + std::strlen(p), v);
  if (r.ec != std::errc()) return s;
  *out = v;
  return r.ptr;
}

// Whole string must be a number (surrounding blanks allowed).
inline bool parseDoubleFull(std::string_view sv, double* out) {
  std::string t(sv);
  double v = 0;
  const char* e = parseDouble(t.c_str(), &v);
  if (e == t.c_str()) return false;
  while (*e == ' ' || *e == '\t') ++e;
  if (*e) return false;
  *out = v;
  return true;
}

// Fixed-point with `decimals` digits, always '.'.
inline std::string formatFixed(double v, int decimals) {
  char b[64];
  auto r = std::to_chars(b, b + sizeof b, v, std::chars_format::fixed, decimals);
  return r.ec == std::errc() ? std::string(b, r.ptr) : std::string("0");
}

}  // namespace refrakt
