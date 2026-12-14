// SPDX-License-Identifier: MIT-0
// Logging to $XDG_RUNTIME_DIR/refrakt/layer.log (thread-safe, printf-style).
#pragma once

#include <string>

namespace refrakt {

enum class Level : int { Debug = 0, Info = 1, Warn = 2, Error = 3 };

// printf-style. Lazily opens the log file on first use.
// Env: REFRAKT_LOG_LEVEL=debug|info|warn|error (default info),
//      REFRAKT_LOG_STDERR=1 mirrors to stderr,
//      REFRAKT_LOG_FILE=<path> overrides the file path.
void log(Level level, const char* fmt, ...) __attribute__((format(printf, 2, 3)));

void setLogLevel(Level level);
Level logLevel();
// Override the log file path (closes the current file). Empty = default.
void setLogPath(const std::string& path);

// $XDG_RUNTIME_DIR/refrakt (falls back to /tmp/refrakt-<uid>); created on demand.
std::string runtimeDir();
// Where stats.json goes: $REFRAKT_STATS_DIR if set; else, for background /
// capture processes ($REFRAKT_BACKGROUND=1), runtimeDir()/background/<pid>
// (never the user's stats.json the panel reads); else runtimeDir().
std::string statsDir();
// $REFRAKT_BACKGROUND=1: a capture/background instance, not the user's game.
bool isBackgroundProcess();

}  // namespace refrakt
