// SPDX-License-Identifier: MIT-0
// ~/.config/refrakt/refrakt.ini parser + mtime-polling hot reload.
#pragma once

#include <chrono>
#include <ctime>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace refrakt {

enum class LowLatency { Off, Limiter, NvSleep, Auto };

struct Config {
    bool enabled = true;
    bool manualOrder = false;           // order = manual
    std::vector<std::string> chain;     // effect names as listed
    double fpsLimit = 0;                // 0 = unlimited
    LowLatency lowLatency = LowLatency::Auto;  // injector: nv_sleep or limiter; post: off
    bool smoothMotion = false;          // read by CLI only
    // [effect.<name>] key = value (numbers; true/false -> 1/0)
    std::map<std::string, std::map<std::string, float>> effectParams;
    // Every section verbatim: sections["general"]["chain"] = "taa, sharpen".
    // Lets other modules read keys core doesn't know about.
    std::map<std::string, std::map<std::string, std::string>> sections;

    std::optional<std::string> get(const std::string& section, const std::string& key) const;
    bool operator==(const Config&) const = default;
};

// Parse ini text. Comments: lines starting with ';' or '#', and inline " ;" / " #".
// Unknown/invalid values produce warnings and keep defaults. Never fails.
Config parseConfig(std::string_view text, std::vector<std::string>* warnings = nullptr);

// Default path: $REFRAKT_CONFIG, else $XDG_CONFIG_HOME/refrakt/refrakt.ini,
// else ~/.config/refrakt/refrakt.ini.
std::string defaultConfigPath();

// Load file; missing file -> default Config (nullopt only if unreadable but present).
std::optional<Config> loadConfigFile(const std::string& path,
                                     std::vector<std::string>* warnings = nullptr);

bool parseBool(std::string_view v, bool* out);
std::vector<std::string> splitList(std::string_view v);  // comma/space separated

// Hot reload: poll() at most once per `interval` stats the file and reloads it
// when mtime/size/existence changed. Cheap enough to call every present.
class ConfigWatcher {
public:
    explicit ConfigWatcher(std::string path = defaultConfigPath(),
                           std::chrono::milliseconds interval = std::chrono::milliseconds(1000));
    // Loads immediately. Returns current config.
    const Config& current() const { return config_; }
    // True if the config changed (reloaded and differs from the previous one).
    bool poll();
    bool poll(std::chrono::steady_clock::time_point now);
    bool forceReload();
    const std::string& path() const { return path_; }
    const std::vector<std::string>& warnings() const { return warnings_; }

private:
    bool reload();
    std::string path_;
    std::chrono::milliseconds interval_;
    std::chrono::steady_clock::time_point lastCheck_{};
    bool exists_ = false;
    struct timespec mtime_ {};
    long long size_ = -1;
    Config config_;
    std::vector<std::string> warnings_;
};

}  // namespace refrakt
