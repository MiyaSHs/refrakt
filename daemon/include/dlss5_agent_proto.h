// SPDX-License-Identifier: MIT-0
// DLSS5 helper auto-start: files shared by the `dlss5` effect (layer and
// gamescope hook, inside game/compositor processes) and the agent in refraktd
// (daemon/src/dlss5_agent.cpp). Header only, no dependencies.
//
// The effect never starts anything itself. While `dlss5` runs in an active
// chain, every effect instance keeps a "want" file fresh (rewritten about once
// a second); refraktd scans them, runs the user's `dlssnr-helper start` when
// one is fresh and no helper runs, and `dlssnr-helper stop` when none has been
// fresh for ~60 s and the helper is one it started. refraktd writes its state
// to agent.status, which the effect turns into a stats.json warning.
//
// Directory: $REFRAKT_DLSS5_AGENT_DIR, else /tmp/refrakt-<uid>/dlss5 (/tmp, not
// $XDG_RUNTIME_DIR: Steam's pressure-vessel gives games a private runtime dir,
// /tmp is shared, the same reason dlssnr-helper keeps its channel there).
// Mode 0700, must be owned by the user; files are key=value lines.
//   want-<pid>-<n>  written by the effect: pid, client (layer|gamescope),
//                   alive (helper answers), helper_state, reason
//   agent.status    written by refraktd: state, message, owned, auto_start,
//                   time (CLOCK_REALTIME seconds; stale after kStatusStaleS)
//   owned           written by refraktd: pid of the helper it started
#ifndef REFRAKT_DLSS5_AGENT_PROTO_H
#define REFRAKT_DLSS5_AGENT_PROTO_H

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace refrakt::dlss5agent {

inline constexpr double kWantFreshS = 10.0;    // a want file older than this does not count
inline constexpr double kWantDeleteS = 120.0;  // refraktd removes want files older than this
inline constexpr double kStatusStaleS = 10.0;  // agent.status older than this: refraktd is not running

inline double realtimeS()
{
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}

inline std::string agentDir()
{
    if (const char* d = std::getenv("REFRAKT_DLSS5_AGENT_DIR"); d && *d) return d;
    return "/tmp/refrakt-" + std::to_string(::getuid()) + "/dlss5";
}

// Directory exists (created 0700 if needed, parents too), is a real directory
// (no symlink) owned by us and not group/world writable.
inline bool ensureDir(const std::string& dir, std::string* why = nullptr)
{
    std::string cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        cur += dir[i];
        if ((dir[i] == '/' && i > 0) || i + 1 == dir.size()) ::mkdir(cur.c_str(), 0700);
    }
    struct stat sb{};
    if (::lstat(dir.c_str(), &sb) != 0 || !S_ISDIR(sb.st_mode)) {
        if (why) *why = dir + " is not a directory";
        return false;
    }
    if (sb.st_uid != ::getuid() || (sb.st_mode & 022)) {
        if (why) *why = dir + " is not a private directory of this user";
        return false;
    }
    return true;
}

using Fields = std::map<std::string, std::string>;

inline std::string oneLine(std::string s)
{
    for (auto& c : s)
        if (c == '\n' || c == '\r') c = ' ';
    return s;
}

// Atomic write (temp file + rename) of key=value lines.
inline bool writeFields(const std::string& path, const Fields& f)
{
    std::string body;
    for (const auto& [k, v] : f) body += k + "=" + oneLine(v) + "\n";
    const std::string tmp = path + ".tmp" + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    const bool ok = ::write(fd, body.data(), body.size()) == ssize_t(body.size());
    ::close(fd);
    if (!ok || ::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

// Reads key=value lines; `mtimeS` gets the file's modification time.
inline bool readFields(const std::string& path, Fields& out, double* mtimeS = nullptr)
{
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat sb{};
    if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_uid != ::getuid() || sb.st_size > 65536) {
        ::close(fd);
        return false;
    }
    std::string s(size_t(sb.st_size), '\0');
    const ssize_t n = ::read(fd, s.data(), s.size());
    ::close(fd);
    if (n < 0) return false;
    s.resize(size_t(n));
    out.clear();
    size_t p = 0;
    while (p < s.size()) {
        size_t e = s.find('\n', p);
        if (e == std::string::npos) e = s.size();
        const std::string line = s.substr(p, e - p);
        const size_t eq = line.find('=');
        if (eq != std::string::npos) out[line.substr(0, eq)] = line.substr(eq + 1);
        p = e + 1;
    }
    if (mtimeS) *mtimeS = double(sb.st_mtim.tv_sec) + double(sb.st_mtim.tv_nsec) * 1e-9;
    return true;
}

inline std::string get(const Fields& f, const char* k, const char* def = "")
{
    auto it = f.find(k);
    return it == f.end() ? def : it->second;
}

struct WantFile {
    std::string name;  // want-<pid>-<n>
    double ageS = 0;   // now - mtime
    Fields f;
};

// Every want-* file in `dir` (also stale ones; the caller decides).
inline std::vector<WantFile> listWants(const std::string& dir, double nowS)
{
    std::vector<WantFile> out;
    DIR* d = ::opendir(dir.c_str());
    if (!d) return out;
    while (dirent* e = ::readdir(d)) {
        if (std::strncmp(e->d_name, "want-", 5) != 0 || std::strstr(e->d_name, ".tmp")) continue;
        WantFile w;
        w.name = e->d_name;
        double m = 0;
        if (!readFields(dir + "/" + w.name, w.f, &m)) continue;
        w.ageS = nowS - m;
        out.push_back(std::move(w));
    }
    ::closedir(d);
    return out;
}

// Agent states (agent.status "state").
inline constexpr const char* kIdle = "idle";          // nobody wants the helper
inline constexpr const char* kStarting = "starting";  // we ran `start`, waiting for it to answer
inline constexpr const char* kRunning = "running";    // a helper runs (ours or the user's)
inline constexpr const char* kFailed = "failed";      // start failed / helper died / never answered
inline constexpr const char* kOff = "off";            // [dlss5] auto_start = false
inline constexpr const char* kMissing = "missing";    // dlssnr-helper not installed

}  // namespace refrakt::dlss5agent

#endif
