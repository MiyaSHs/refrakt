// SPDX-License-Identifier: MIT-0
// Per-game profiles: ~/.config/refrakt/profiles/<id>.ini merged over refrakt.ini.
//
// <id> is one of (first existing file wins):
//   $REFRAKT_PROFILE (set by `refrakt run` for gamescope in post mode),
//   steam_<AppID> and <AppID> ($SteamAppId / $SteamGameId),
//   $FLATPAK_ID, the exe name (process name, ".exe" stripped, lower-case).
//
// Merge rules: every key of every section in the profile replaces the base
// value. [general] also understands
//   chain_add    = a, b    ; appended to the base chain (if not present)
//   chain_remove = c       ; removed from the base chain
#pragma once

#include <refrakt/config.h>

#include <chrono>
#include <ctime>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace refrakt {

// Lower-cases and keeps [a-z0-9._-]; everything else becomes '_'. "" stays "".
std::string sanitizeProfileId(std::string_view id);

// $REFRAKT_PROFILE_DIR, else $XDG_CONFIG_HOME/refrakt/profiles, else
// ~/.config/refrakt/profiles. If $REFRAKT_CONFIG is set and no profile dir env is,
// the dir is <dirname($REFRAKT_CONFIG)>/profiles (keeps test configs isolated).
std::string profileDir();

struct ProfileIdentity {
    std::string explicitId;  // REFRAKT_PROFILE
    std::string steamAppId;
    std::string flatpakId;
    std::string exe;
};
// Reads the environment (+ the given process name).
ProfileIdentity profileIdentityFromEnv(std::string_view processName);
// Candidate ids in priority order (sanitized, de-duplicated). An explicit id
// is the only candidate.
std::vector<std::string> profileCandidates(const ProfileIdentity& who);

// Merge `profile` (only its raw sections are used) over `base`.
Config mergeProfile(const Config& base, const Config& profile,
                    std::vector<std::string>* warnings = nullptr);

// Serialise raw sections back into ini text (used by mergeProfile).
std::string sectionsToIni(const std::map<std::string, std::map<std::string, std::string>>& s);

// ConfigWatcher for the base file + the first existing profile candidate.
// Same interface subset as ConfigWatcher.
class LayeredConfigWatcher {
public:
    explicit LayeredConfigWatcher(std::string basePath = defaultConfigPath(),
                                  std::vector<std::string> profileIds = {},
                                  std::chrono::milliseconds interval = std::chrono::milliseconds(1000));
    const Config& current() const { return merged_; }
    bool poll();
    bool poll(std::chrono::steady_clock::time_point now);
    bool forceReload();
    // "base" or "base + profile <path>".
    const std::string& path() const { return desc_; }
    const std::vector<std::string>& warnings() const { return warnings_; }
    const std::string& activeProfile() const { return profilePath_; }

private:
    void remerge();
    std::string pickProfile() const;
    ConfigWatcher base_;
    std::vector<std::string> ids_;
    std::string dir_;
    std::chrono::milliseconds interval_;
    std::chrono::steady_clock::time_point lastCheck_{};
    std::string profilePath_;
    std::unique_ptr<ConfigWatcher> profile_;
    Config merged_;
    std::string desc_;
    std::vector<std::string> warnings_;
};

}  // namespace refrakt
