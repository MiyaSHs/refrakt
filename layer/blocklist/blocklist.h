// SPDX-License-Identifier: MIT-0
// Injection blocklist: detection of blocked processes (built-in list + anti-cheat
// auto-detection). Shared by the layer (in-process, once per process) and the
// refrakt-blockcheck helper used by the CLI / injector launcher.
// There is intentionally no override (env, config or CLI).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace refrakt::blocklist {

// Everything the decision looks at, collected from a process or a command line.
struct Facts {
  std::vector<std::string> exeNames;     // raw names/paths (unix or windows); normalised in evaluate
  std::vector<std::string> dirs;         // unix dirs to scan (+3 parents) for anti-cheat folders
  std::vector<uint32_t> steamAppIds;
  std::vector<std::string> flatpakIds;
  std::vector<std::string> mappedPaths;  // /proc/<pid>/maps file paths
  std::vector<std::string> env;          // "KEY=VALUE"
};

struct Verdict {
  bool blocked = false;
  bool integrityFailure = false;  // list checksum mismatch: refuse everything
  std::string reason;             // human readable, empty when not blocked
};

// Subdirectory names of `dir` (any case). Injected for tests.
using ListSubdirs = std::function<std::vector<std::string>(const std::string& dir)>;
std::vector<std::string> listSubdirsFs(const std::string& dir);

// basename on '/' and '\\', lower case, ".exe" stripped.
std::string normalizeExeName(std::string_view path);

// "C:\\Games\\x.exe" -> "<prefix>/dosdevices/c:/Games/x.exe". Empty if not a windows path.
std::string winePathToUnix(std::string_view winPath, std::string_view prefix);

// FNV-1a 64 over the compiled-in list, computed at runtime (not constant folded).
uint64_t listChecksumRuntime();
// Checksum matches blocklist_checksum.h and required markers are present.
bool integrityOk(std::string* why = nullptr);

Verdict evaluate(const Facts& f, const ListSubdirs& subdirs = listSubdirsFs);

// Collect facts from /proc/<pid> ("self" for the calling process).
Facts gatherProcess(const std::string& pid = "self");
// Collect facts from a launch command line (wrappers like env, flatpak run,
// steam -applaunch, reaper AppId=, proton/wine run are understood) + environment.
Facts gatherCommand(const std::vector<std::string>& argv, const std::vector<std::string>& env);

// Installed folders (steamapps/common/<installdir>) of a Steam AppID across all
// Steam libraries known from env (HOME, STEAM_COMPAT_CLIENT_INSTALL_PATH).
std::vector<std::string> steamInstallDirs(uint32_t appId, const std::vector<std::string>& env);

// True if the real executable of /proc/<pid> is gamescope (post mode host).
bool isCompositorProcess(const std::string& pid = "self");

}  // namespace refrakt::blocklist
