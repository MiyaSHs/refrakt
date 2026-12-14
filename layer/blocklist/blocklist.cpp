// SPDX-License-Identifier: MIT-0
// Injection blocklist implementation. No allocation-heavy work per frame: the
// layer calls this once per process (see layer/src/blockguard.cpp).
#include "blocklist.h"

#include "blocklist_checksum.h"
#include "blocklist_data.h"

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>

extern char** environ;

namespace refrakt::blocklist {

namespace {

// ---------------------------------------------------------------------------
// Checksum. One implementation, used both at compile time (static_assert) and
// at run time through volatile reads so the compiler cannot fold it away.

constexpr uint64_t kFnvOffset = 0xcbf29ce484222325ull;
constexpr uint64_t kFnvPrime = 0x100000001b3ull;

template <bool Volatile>
struct Hasher {
  uint64_t h = kFnvOffset;
  constexpr void byte(uint8_t b) {
    h ^= b;
    h *= kFnvPrime;
  }
  constexpr void str(std::string_view s) {
    for (size_t i = 0; i < s.size(); ++i) {
      if constexpr (Volatile) {
        const volatile char* p = s.data();
        byte(static_cast<uint8_t>(p[i]));
      } else {
        byte(static_cast<uint8_t>(s[i]));
      }
    }
    byte(0);
  }
  constexpr void u32(uint32_t v) {
    if constexpr (Volatile) {
      const volatile uint32_t* p = &v;
      v = *p;
    }
    for (int i = 0; i < 4; ++i) byte(static_cast<uint8_t>(v >> (8 * i)));
  }
  template <typename Arr>
  constexpr void strList(uint8_t tag, const Arr& a) {
    byte(tag);
    u32(static_cast<uint32_t>(std::size(a)));
    for (std::string_view s : a) str(s);
  }
};

template <bool Volatile>
constexpr uint64_t computeChecksum() {
  using namespace data;
  Hasher<Volatile> h;
  h.strList(1, kExeNames);
  h.byte(2);
  h.u32(static_cast<uint32_t>(std::size(kSteamAppIds)));
  for (uint32_t id : kSteamAppIds) h.u32(id);
  h.strList(3, kFlatpakIds);
  h.strList(4, kMappedLibSubstrings);
  h.strList(5, kAntiCheatDirs);
  h.strList(6, kAntiCheatEnv);
  h.strList(7, kRequiredMarkers);
  return h.h;
}

template <typename Arr>
constexpr bool contains(const Arr& a, std::string_view s) {
  for (std::string_view e : a)
    if (e == s) return true;
  return false;
}

constexpr bool markersPresent() {
  using namespace data;
  for (std::string_view m : kRequiredMarkers)
    if (!contains(kExeNames, m) && !contains(kFlatpakIds, m) && !contains(kMappedLibSubstrings, m) &&
        !contains(kAntiCheatDirs, m))
      return false;
  return true;
}

constexpr bool noEmptyEntries() {
  using namespace data;
  for (std::string_view s : kExeNames) if (s.empty()) return false;
  for (std::string_view s : kFlatpakIds) if (s.empty()) return false;
  for (std::string_view s : kMappedLibSubstrings) if (s.empty()) return false;
  for (std::string_view s : kAntiCheatDirs) if (s.empty()) return false;
  for (uint32_t id : kSteamAppIds) if (id == 0) return false;
  return true;
}

static_assert(markersPresent(), "blocklist: required markers (Sober, Roblox, EAC) missing");
static_assert(noEmptyEntries(), "blocklist: empty entries are not allowed");
static_assert(std::size(data::kExeNames) >= 60 && std::size(data::kSteamAppIds) >= 30 &&
                  std::size(data::kFlatpakIds) >= 1 && std::size(data::kMappedLibSubstrings) >= 4 &&
                  std::size(data::kAntiCheatDirs) >= 3 && std::size(data::kAntiCheatEnv) >= 2,
              "blocklist: list shrank below the minimum size");
static_assert(computeChecksum<false>() == kBlocklistChecksum,
              "blocklist_data.h changed: kBlocklistChecksum in blocklist_checksum.h must match");

// ---------------------------------------------------------------------------
// Helpers

std::string lower(std::string_view s) {
  std::string o(s);
  for (char& c : o) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return o;
}

bool ieq(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
      return false;
  return true;
}

bool endsWithI(std::string_view s, std::string_view suf) {
  return s.size() >= suf.size() && ieq(s.substr(s.size() - suf.size()), suf);
}

std::string readFile(const std::string& path, size_t max = 16u << 20) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  std::string out;
  char buf[65536];
  while (f && out.size() < max) {
    f.read(buf, sizeof buf);
    out.append(buf, static_cast<size_t>(f.gcount()));
  }
  return out;
}

std::vector<std::string> splitNul(const std::string& s) {
  std::vector<std::string> v;
  size_t b = 0;
  while (b < s.size()) {
    size_t e = s.find('\0', b);
    if (e == std::string::npos) e = s.size();
    if (e > b) v.emplace_back(s, b, e - b);
    b = e + 1;
  }
  return v;
}

std::string readLink(const std::string& p) {
  char buf[PATH_MAX];
  ssize_t n = ::readlink(p.c_str(), buf, sizeof buf - 1);
  if (n <= 0) return {};
  return std::string(buf, static_cast<size_t>(n));
}

std::string dirName(const std::string& p) {
  size_t s = p.find_last_of('/');
  if (s == std::string::npos) return {};
  return s == 0 ? "/" : p.substr(0, s);
}

const std::string* envGet(const std::vector<std::string>& env, std::string_view key) {
  // last assignment wins
  for (auto it = env.rbegin(); it != env.rend(); ++it)
    if (it->size() > key.size() && it->compare(0, key.size(), key) == 0 && (*it)[key.size()] == '=')
      return &*it;
  return nullptr;
}

std::string envValue(const std::vector<std::string>& env, std::string_view key) {
  const std::string* e = envGet(env, key);
  return e ? e->substr(key.size() + 1) : std::string();
}

bool parseU32(std::string_view s, uint32_t& out) {
  if (s.empty() || s.size() > 10) return false;
  uint64_t v = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    v = v * 10 + static_cast<uint64_t>(c - '0');
  }
  if (v == 0 || v > 0xffffffffull) return false;
  out = static_cast<uint32_t>(v);
  return true;
}

bool isWinPath(std::string_view s) {
  return (s.size() >= 3 && std::isalpha(static_cast<unsigned char>(s[0])) && s[1] == ':' &&
          (s[2] == '\\' || s[2] == '/')) ||
         s.find('\\') != std::string_view::npos;
}

std::string winePrefix(const std::vector<std::string>& env) {
  std::string p = envValue(env, "WINEPREFIX");
  if (!p.empty()) return p;
  p = envValue(env, "STEAM_COMPAT_DATA_PATH");
  if (!p.empty()) return p + "/pfx";
  std::string home = envValue(env, "HOME");
  return home.empty() ? std::string() : home + "/.wine";
}

int pathDepth(const std::string& p) {
  int d = 0;
  for (size_t i = 0; i < p.size(); ++i)
    if (p[i] == '/' && i + 1 < p.size() && p[i + 1] != '/') ++d;
  return d;
}

// Add an executable candidate: its name and (resolved) directory.
void addExe(Facts& f, const std::string& raw, const std::vector<std::string>& env) {
  if (raw.empty()) return;
  f.exeNames.push_back(raw);
  std::string unixPath;
  if (isWinPath(raw)) unixPath = winePathToUnix(raw, winePrefix(env));
  else if (raw.find('/') != std::string::npos) unixPath = raw;
  if (!unixPath.empty()) {
    std::string d = dirName(unixPath);
    if (!d.empty()) f.dirs.push_back(d);
  }
}

void addEnvFacts(Facts& f) {
  for (const char* k : {"SteamAppId", "SteamGameId", "STEAM_COMPAT_APP_ID"}) {
    uint32_t id;
    if (parseU32(envValue(f.env, k), id)) f.steamAppIds.push_back(id);
  }
  std::string fp = envValue(f.env, "FLATPAK_ID");
  if (!fp.empty()) f.flatpakIds.push_back(fp);
  std::string inst = envValue(f.env, "STEAM_COMPAT_INSTALL_PATH");
  if (!inst.empty()) f.dirs.push_back(inst);
}

std::string flatpakInfoName(const std::string& text) {
  std::istringstream in(text);
  std::string line;
  bool app = false;
  while (std::getline(in, line)) {
    if (!line.empty() && line[0] == '[') {
      app = line.rfind("[Application]", 0) == 0;
      continue;
    }
    if (app && line.rfind("name=", 0) == 0) return line.substr(5);
  }
  return {};
}

std::string which(const std::string& prog, const std::vector<std::string>& env) {
  if (prog.find('/') != std::string::npos) return prog;
  std::string path = envValue(env, "PATH");
  size_t b = 0;
  while (b <= path.size()) {
    size_t e = path.find(':', b);
    if (e == std::string::npos) e = path.size();
    std::string cand = path.substr(b, e - b) + "/" + prog;
    if (e > b && ::access(cand.c_str(), X_OK) == 0) return cand;
    b = e + 1;
  }
  return {};
}

// Quoted tokens of a Valve KeyValues (.vdf/.acf) text, "\\" unescaped.
std::vector<std::string> vdfTokens(const std::string& text) {
  std::vector<std::string> out;
  for (size_t i = 0; i < text.size(); ++i) {
    if (text[i] != '"') continue;
    std::string t;
    for (++i; i < text.size() && text[i] != '"'; ++i) {
      if (text[i] == '\\' && i + 1 < text.size()) ++i;
      t.push_back(text[i]);
    }
    out.push_back(std::move(t));
  }
  return out;
}

std::string vdfValue(const std::vector<std::string>& toks, std::string_view key) {
  for (size_t i = 0; i + 1 < toks.size(); ++i)
    if (ieq(toks[i], key)) return toks[i + 1];
  return {};
}

void pushUnique(std::vector<std::string>& v, std::string s) {
  while (s.size() > 1 && s.back() == '/') s.pop_back();
  if (!s.empty() && std::find(v.begin(), v.end(), s) == v.end()) v.push_back(std::move(s));
}

// Steam library roots: the usual client locations + every "path" in libraryfolders.vdf.
std::vector<std::string> steamLibraries(const std::vector<std::string>& env) {
  std::vector<std::string> roots;
  std::string home = envValue(env, "HOME");
  pushUnique(roots, envValue(env, "STEAM_COMPAT_CLIENT_INSTALL_PATH"));
  if (!home.empty()) {
    for (const char* r : {"/.local/share/Steam", "/.steam/steam", "/.steam/root",
                          "/.var/app/com.valvesoftware.Steam/.local/share/Steam"})
      pushUnique(roots, home + r);
  }
  std::vector<std::string> libs;
  for (const std::string& r : roots) {
    pushUnique(libs, r);
    for (const char* f : {"/steamapps/libraryfolders.vdf", "/config/libraryfolders.vdf"}) {
      std::vector<std::string> t = vdfTokens(readFile(r + f, 1u << 20));
      for (size_t i = 0; i + 1 < t.size(); ++i)
        if (ieq(t[i], "path")) pushUnique(libs, t[i + 1]);
    }
  }
  return libs;
}

// "<...>/compatdata/<id>[/pfx]" -> id
bool compatDataAppId(std::string p, uint32_t& id) {
  while (p.size() > 1 && p.back() == '/') p.pop_back();
  if (p.size() > 4 && p.compare(p.size() - 4, 4, "/pfx") == 0) p.resize(p.size() - 4);
  size_t s = p.find_last_of('/');
  if (s == std::string::npos || s < 11 || p.compare(s - 11, 11, "/compatdata") != 0) return false;
  return parseU32(std::string_view(p).substr(s + 1), id);
}

// Steam AppIDs (+ STEAM_COMPAT_DATA_PATH) -> installed game folders, so the
// anti-cheat folder scan also covers `steam -applaunch <id>` style launches.
void addSteamFacts(Facts& f) {
  uint32_t cid;
  if (compatDataAppId(envValue(f.env, "STEAM_COMPAT_DATA_PATH"), cid)) f.steamAppIds.push_back(cid);
  if (f.steamAppIds.empty()) return;
  for (uint32_t id : f.steamAppIds)
    for (const std::string& d : steamInstallDirs(id, f.env)) f.dirs.push_back(d);
}

}  // namespace

// ---------------------------------------------------------------------------

std::vector<std::string> listSubdirsFs(const std::string& dir) {
  std::vector<std::string> out;
  DIR* d = ::opendir(dir.c_str());
  if (!d) return out;
  while (dirent* e = ::readdir(d)) {
    if (e->d_name[0] == '.') continue;
    bool isDir = e->d_type == DT_DIR;
    if (e->d_type == DT_UNKNOWN || e->d_type == DT_LNK) {
      struct stat st{};
      isDir = ::stat((dir + "/" + e->d_name).c_str(), &st) == 0 && S_ISDIR(st.st_mode);
    }
    if (isDir) out.emplace_back(e->d_name);
  }
  ::closedir(d);
  return out;
}

std::vector<std::string> steamInstallDirs(uint32_t appId, const std::vector<std::string>& env) {
  std::vector<std::string> out;
  for (const std::string& lib : steamLibraries(env)) {
    std::string acf = readFile(lib + "/steamapps/appmanifest_" + std::to_string(appId) + ".acf", 1u << 20);
    if (acf.empty()) continue;
    std::string dir = vdfValue(vdfTokens(acf), "installdir");
    if (dir.empty() || dir.find('/') != std::string::npos || dir == "." || dir == "..") continue;
    pushUnique(out, lib + "/steamapps/common/" + dir);
  }
  return out;
}

std::string normalizeExeName(std::string_view path) {
  size_t s = path.find_last_of("/\\");
  std::string_view b = s == std::string_view::npos ? path : path.substr(s + 1);
  std::string o = lower(b);
  if (endsWithI(o, ".exe")) o.resize(o.size() - 4);
  return o;
}

std::string winePathToUnix(std::string_view w, std::string_view prefix) {
  if (!isWinPath(w)) return {};
  std::string p(w);
  std::replace(p.begin(), p.end(), '\\', '/');
  if (p.size() >= 2 && std::isalpha(static_cast<unsigned char>(p[0])) && p[1] == ':') {
    if (prefix.empty()) return {};
    char drive = static_cast<char>(std::tolower(static_cast<unsigned char>(p[0])));
    return std::string(prefix) + "/dosdevices/" + drive + ":" + p.substr(2);
  }
  return {};  // relative windows path: no directory to resolve
}

uint64_t listChecksumRuntime() { return computeChecksum<true>(); }

bool integrityOk(std::string* why) {
  const volatile uint64_t expected = kBlocklistChecksum;
  uint64_t got = listChecksumRuntime();
  if (got != expected) {
    if (why) {
      char b[96];
      std::snprintf(b, sizeof b, "blocklist checksum mismatch (%016llx != %016llx)",
                    static_cast<unsigned long long>(got), static_cast<unsigned long long>(expected));
      *why = b;
    }
    return false;
  }
  if (!markersPresent()) {
    if (why) *why = "blocklist required entries missing";
    return false;
  }
  return true;
}

Verdict evaluate(const Facts& f, const ListSubdirs& subdirs) {
  using namespace data;
  Verdict v;
  std::string why;
  if (!integrityOk(&why)) {
    v.blocked = true;
    v.integrityFailure = true;
    v.reason = why;
    return v;
  }
  auto block = [&](std::string r) {
    v.blocked = true;
    v.reason = std::move(r);
    return v;
  };

  for (const std::string& raw : f.flatpakIds)
    for (std::string_view id : kFlatpakIds)
      if (ieq(raw, id)) return block("flatpak app '" + raw + "' is on the built-in blocklist");

  for (uint32_t id : f.steamAppIds)
    for (uint32_t b : kSteamAppIds)
      if (id == b) return block("Steam AppID " + std::to_string(id) + " is on the built-in blocklist");

  for (const std::string& raw : f.exeNames) {
    std::string n = normalizeExeName(raw);
    if (n.empty()) continue;
    for (std::string_view e : kExeNames) {
      // comm is truncated to 15 bytes: accept a 15-char prefix match too
      if (n == e || (n.size() == 15 && e.size() > 15 && e.substr(0, 15) == n))
        return block("executable '" + n + "' is on the built-in blocklist");
    }
  }

  for (std::string_view k : kAntiCheatEnv)
    if (!envValue(f.env, k).empty())
      return block("Proton anti-cheat runtime is enabled (" + std::string(k) + ")");

  for (const std::string& p : f.mappedPaths) {
    std::string l = lower(p);
    for (std::string_view s : kMappedLibSubstrings)
      if (l.find(s) != std::string::npos) return block("anti-cheat library loaded: " + p);
  }

  std::vector<std::string> seen;
  for (const std::string& d0 : f.dirs) {
    std::string d = d0;
    while (d.size() > 1 && d.back() == '/') d.pop_back();
    // the directory itself and up to 3 parents, never shallower than /a/b/c
    for (int up = 0; up < 4 && pathDepth(d) >= 3; ++up) {
      if (std::find(seen.begin(), seen.end(), d) == seen.end()) {
        seen.push_back(d);
        for (const std::string& sub : subdirs(d))
          for (std::string_view ac : kAntiCheatDirs)
            if (ieq(sub, ac)) return block("anti-cheat folder found: " + d + "/" + sub);
      }
      d = dirName(d);
    }
  }
  return v;
}

Facts gatherProcess(const std::string& pid) {
  Facts f;
  const std::string proc = "/proc/" + pid;
  f.env = splitNul(readFile(proc + "/environ", 1u << 20));
  if (pid == "self" && environ) {  // include setenv() changes made in-process
    for (char** e = environ; *e; ++e) f.env.emplace_back(*e);
  }
  addEnvFacts(f);

  std::string exe = readLink(proc + "/exe");
  addExe(f, exe, f.env);
  std::string comm = readFile(proc + "/comm", 64);
  while (!comm.empty() && (comm.back() == '\n' || comm.back() == '\0')) comm.pop_back();
  if (!comm.empty()) f.exeNames.push_back(comm);

  std::vector<std::string> args = splitNul(readFile(proc + "/cmdline", 1u << 20));
  for (size_t i = 0; i < args.size(); ++i)
    if (i == 0 || endsWithI(args[i], ".exe")) addExe(f, args[i], f.env);

  std::string cwd = readLink(proc + "/cwd");
  if (!cwd.empty()) f.dirs.push_back(cwd);
  addSteamFacts(f);

  std::string fp = flatpakInfoName(readFile(proc + "/root/.flatpak-info", 1u << 16));
  if (!fp.empty()) f.flatpakIds.push_back(fp);

  std::istringstream maps(readFile(proc + "/maps", 64u << 20));
  std::string line;
  while (std::getline(maps, line)) {
    size_t s = line.find('/');
    if (s == std::string::npos) continue;
    std::string p = line.substr(s);
    if (f.mappedPaths.empty() || f.mappedPaths.back() != p) f.mappedPaths.push_back(std::move(p));
  }
  std::sort(f.mappedPaths.begin(), f.mappedPaths.end());
  f.mappedPaths.erase(std::unique(f.mappedPaths.begin(), f.mappedPaths.end()), f.mappedPaths.end());
  return f;
}

Facts gatherCommand(const std::vector<std::string>& argv, const std::vector<std::string>& envIn) {
  Facts f;
  f.env = envIn;
  // leading `env [-u X] [-i] K=V ...` and inline K=V assignments anywhere before the program
  size_t i = 0;
  bool program = false;
  for (; i < argv.size(); ++i) {
    const std::string& a = argv[i];
    if (!program && a == "env") continue;
    if (!program && (a == "-u" || a == "--unset") && i + 1 < argv.size()) { ++i; continue; }
    if (!program && !a.empty() && a[0] == '-') continue;
    size_t eq = a.find('=');
    if (!program && eq != std::string::npos && eq > 0 && a.find('/') > eq) {
      f.env.push_back(a);
      continue;
    }
    break;
  }
  addEnvFacts(f);

  for (size_t k = i; k < argv.size(); ++k) {
    const std::string& a = argv[k];
    uint32_t id;
    for (std::string_view pre : {"steam://rungameid/", "steam://run/", "steam://launch/"}) {
      if (a.rfind(pre, 0) == 0) {
        std::string rest = a.substr(pre.size());
        rest = rest.substr(0, rest.find_first_of("/?"));
        if (parseU32(rest, id)) f.steamAppIds.push_back(id);
      }
    }
    if ((a == "-applaunch" || a == "-rungameid") && k + 1 < argv.size() && parseU32(argv[k + 1], id))
      f.steamAppIds.push_back(id);
    if (a.rfind("AppId=", 0) == 0 && parseU32(a.substr(6), id)) f.steamAppIds.push_back(id);
    if (a == "run" && k > i && normalizeExeName(argv[k - 1]) == "flatpak") {
      for (size_t j = k + 1; j < argv.size(); ++j) {
        if (!argv[j].empty() && argv[j][0] == '-') continue;
        f.flatpakIds.push_back(argv[j]);
        break;
      }
    }
    if (k == i) {
      std::string w = which(a, f.env);
      addExe(f, w.empty() ? a : w, f.env);
    } else if (endsWithI(a, ".exe")) {
      addExe(f, a, f.env);
      // relative "game.exe" (proton/wine run from the game folder): scan the cwd
      if (a.find_first_of("/\\") == std::string::npos) {
        char cwd[PATH_MAX];
        if (::getcwd(cwd, sizeof cwd)) f.dirs.emplace_back(cwd);
      }
    } else if (a.find('/') != std::string::npos && a.find("://") == std::string::npos) {
      struct stat st{};
      if (::stat(a.c_str(), &st) == 0 && S_ISREG(st.st_mode) && (st.st_mode & 0111)) addExe(f, a, f.env);
    }
  }
  addSteamFacts(f);
  return f;
}

bool isCompositorProcess(const std::string& pid) {
  std::string exe = readLink("/proc/" + pid + "/exe");
  if (exe.empty()) return false;
  // " (deleted)" suffix after an upgrade
  const std::string_view del = " (deleted)";
  if (exe.size() > del.size() && exe.compare(exe.size() - del.size(), del.size(), del) == 0)
    exe.resize(exe.size() - del.size());
  std::string n = normalizeExeName(exe);
  return n == "gamescope";
}

}  // namespace refrakt::blocklist
