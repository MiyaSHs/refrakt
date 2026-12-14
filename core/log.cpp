// SPDX-License-Identifier: MIT-0
#include <refrakt/log.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>

#include <sys/stat.h>
#include <unistd.h>

namespace refrakt {
namespace {

struct LogState {
    std::mutex mu;
    FILE* file = nullptr;
    bool opened = false;
    bool envRead = false;
    bool toStderr = false;
    std::string pathOverride;
    int level = static_cast<int>(Level::Info);
};

LogState& state()
{
    static LogState* s = new LogState();  // never destroyed: usable during static teardown
    return *s;
}

void readEnv(LogState& s)
{
    if (s.envRead) return;
    s.envRead = true;
    if (const char* l = std::getenv("REFRAKT_LOG_LEVEL")) {
        if (!strcasecmp(l, "debug")) s.level = 0;
        else if (!strcasecmp(l, "info")) s.level = 1;
        else if (!strcasecmp(l, "warn") || !strcasecmp(l, "warning")) s.level = 2;
        else if (!strcasecmp(l, "error")) s.level = 3;
    }
    if (const char* e = std::getenv("REFRAKT_LOG_STDERR")) s.toStderr = e[0] && e[0] != '0';
    if (const char* f = std::getenv("REFRAKT_LOG_FILE"); f && f[0] && s.pathOverride.empty())
        s.pathOverride = f;
}

const char* levelName(Level l)
{
    switch (l) {
    case Level::Debug: return "debug";
    case Level::Info: return "info";
    case Level::Warn: return "warn";
    case Level::Error: return "error";
    }
    return "?";
}

void mkdirs(const std::string& dir)
{
    std::string cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        cur += dir[i];
        if ((dir[i] == '/' && i > 0) || i + 1 == dir.size()) ::mkdir(cur.c_str(), 0700);
    }
}

}  // namespace

std::string runtimeDir()
{
    std::string base;
    if (const char* x = std::getenv("XDG_RUNTIME_DIR"); x && x[0]) base = x;
    else base = "/tmp/refrakt-" + std::to_string(::getuid());
    std::string dir = base + "/refrakt";
    mkdirs(dir);
    return dir;
}

bool isBackgroundProcess()
{
    const char* b = std::getenv("REFRAKT_BACKGROUND");
    return b && b[0] && b[0] != '0';
}

std::string statsDir()
{
    if (const char* d = std::getenv("REFRAKT_STATS_DIR"); d && d[0]) {
        mkdirs(d);
        return d;
    }
    if (isBackgroundProcess()) {
        std::string dir = runtimeDir() + "/background/" + std::to_string(::getpid());
        mkdirs(dir);
        return dir;
    }
    return runtimeDir();
}

void setLogLevel(Level level)
{
    auto& s = state();
    std::lock_guard lk(s.mu);
    readEnv(s);
    s.level = static_cast<int>(level);
}

Level logLevel()
{
    auto& s = state();
    std::lock_guard lk(s.mu);
    readEnv(s);
    return static_cast<Level>(s.level);
}

void setLogPath(const std::string& path)
{
    auto& s = state();
    std::lock_guard lk(s.mu);
    readEnv(s);
    if (s.file) std::fclose(s.file);
    s.file = nullptr;
    s.opened = false;
    s.pathOverride = path;
}

void log(Level level, const char* fmt, ...)
{
    auto& s = state();
    std::lock_guard lk(s.mu);
    readEnv(s);
    if (static_cast<int>(level) < s.level) return;
    if (!s.opened) {
        s.opened = true;
        std::string path = s.pathOverride.empty() ? runtimeDir() + "/layer.log" : s.pathOverride;
        s.file = std::fopen(path.c_str(), "ae");
        if (s.file) std::setvbuf(s.file, nullptr, _IOLBF, 0);
    }
    char msg[2048];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);

    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm tm;
    localtime_r(&ts.tv_sec, &tm);
    char stamp[32];
    std::strftime(stamp, sizeof stamp, "%H:%M:%S", &tm);

    const int pid = static_cast<int>(::getpid());
    if (s.file)
        std::fprintf(s.file, "%s.%03ld [%d] %s: %s\n", stamp, ts.tv_nsec / 1000000, pid,
                     levelName(level), msg);
    if (s.toStderr || (!s.file && level >= Level::Warn))
        std::fprintf(stderr, "refrakt %s: %s\n", levelName(level), msg);
}

}  // namespace refrakt
