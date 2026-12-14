// SPDX-License-Identifier: MIT-0
#include "dlss5_agent.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "dlss5_agent_proto.h"

#ifdef REFRAKT_AGENT_HAVE_CORE
#include <refrakt/config.h>
#endif

extern char** environ;

namespace refrakt::depthd {

namespace da = refrakt::dlss5agent;

namespace {

double monoS()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool executable(const std::string& p) { return !p.empty() && ::access(p.c_str(), X_OK) == 0; }

std::string findHelper(const std::string& configured)
{
    if (!configured.empty()) return configured;
    if (const char* e = std::getenv("REFRAKT_DLSS5_HELPER"); e && *e) return e;
    if (const char* path = std::getenv("PATH")) {
        std::stringstream ss(path);
        std::string d;
        while (std::getline(ss, d, ':'))
            if (!d.empty() && executable(d + "/dlssnr-helper")) return d + "/dlssnr-helper";
    }
    if (const char* h = std::getenv("HOME"); h && *h)
        if (executable(std::string(h) + "/.local/bin/dlssnr-helper")) return std::string(h) + "/.local/bin/dlssnr-helper";
    return {};
}

std::string findInPath(const char* name)
{
    if (const char* path = std::getenv("PATH")) {
        std::stringstream ss(path);
        std::string d;
        while (std::getline(ss, d, ':'))
            if (!d.empty() && executable(d + "/" + name)) return d + "/" + name;
    }
    return {};
}

// The helper's own pid file (dlssnr-helper: RUNTIME_DIR=/tmp/dlssnr-${DLSSNR_UID:-$UID}),
// checked like its running_pid(): alive and a dlssnr_helper.exe command line.
int pidFileHelper()
{
    const char* u = std::getenv("DLSSNR_UID");
    const std::string dir = std::string("/tmp/dlssnr-") + (u && *u ? u : std::to_string(::getuid()));
    std::ifstream f(dir + "/helper.pid");
    long pid = 0;
    if (!(f >> pid) || pid <= 1) return 0;
    if (::kill(pid_t(pid), 0) != 0 && errno != EPERM) return 0;
    std::ifstream c("/proc/" + std::to_string(pid) + "/cmdline", std::ios::binary);
    std::string cmd((std::istreambuf_iterator<char>(c)), std::istreambuf_iterator<char>());
    if (cmd.find("dlssnr_helper.exe") == std::string::npos) return 0;
    return int(pid);
}

std::string trim(std::string s)
{
    while (!s.empty() && std::isspace((unsigned char)s.back())) s.pop_back();
    size_t i = 0;
    while (i < s.size() && std::isspace((unsigned char)s[i])) ++i;
    return s.substr(i);
}

std::vector<std::string> lines(const std::string& s)
{
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string l;
    while (std::getline(ss, l))
        if (!trim(l).empty()) out.push_back(trim(l));
    return out;
}

bool icontains(std::string s, const char* what)
{
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s.find(what) != std::string::npos;
}

// The most telling line: the last one that looks like an error, else the last one.
std::string pickReason(const std::vector<std::string>& ls)
{
    for (auto it = ls.rbegin(); it != ls.rend(); ++it)
        if (icontains(*it, "error") || icontains(*it, "fail") || icontains(*it, "cannot") ||
            icontains(*it, "not found") || icontains(*it, "missing"))
            return *it;
    return ls.empty() ? std::string() : ls.back();
}

std::string clip(std::string s, size_t n = 200)
{
    if (s.size() > n) s = s.substr(0, n - 3) + "...";
    return s;
}

int parsePid(const std::string& out, const char* after)
{
    const size_t p = out.find(after);
    if (p == std::string::npos) return 0;
    return std::atoi(out.c_str() + p + std::strlen(after));
}

}  // namespace

AgentOptions AgentOptions::fromEnv()
{
    AgentOptions o;
    if (const char* e = std::getenv("REFRAKT_DLSS5_STOP_DELAY_S"); e && *e) o.stopDelayS = std::max(0.0, atof(e));
    if (const char* e = std::getenv("REFRAKT_DLSS5_SCOPE"); e && *e) o.scope = e[0] != '0';
    return o;
}

CmdResult runCommand(const std::vector<std::string>& argv, double timeoutS)
{
    CmdResult r;
    if (argv.empty()) return r;
    int p[2];
    if (::pipe2(p, O_CLOEXEC) != 0) return r;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&fa, p[1], 1);
    posix_spawn_file_actions_adddup2(&fa, p[1], 2);
#if defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 34)
    posix_spawn_file_actions_addclosefrom_np(&fa, 3);  // the helper outlives us: no inherited sockets
#endif
    posix_spawnattr_t at;
    posix_spawnattr_init(&at);
    sigset_t none, all;
    sigemptyset(&none);
    sigfillset(&all);
    posix_spawnattr_setsigmask(&at, &none);
    posix_spawnattr_setsigdefault(&at, &all);
    posix_spawnattr_setflags(&at, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
    std::vector<char*> av;
    for (const auto& a : argv) av.push_back(const_cast<char*>(a.c_str()));
    av.push_back(nullptr);
    pid_t pid = -1;
    const int err = posix_spawn(&pid, av[0], &fa, &at, av.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    posix_spawnattr_destroy(&at);
    ::close(p[1]);
    if (err != 0) {
        ::close(p[0]);
        r.out = std::string("cannot run ") + argv[0] + ": " + std::strerror(err);
        return r;
    }
    const double t0 = monoS();
    bool exited = false;
    int status = 0;
    char buf[4096];
    // Read until the command exits (not until EOF: a background child that
    // kept the pipe open must not hang us), then drain what is left.
    for (;;) {
        pollfd pf{p[0], POLLIN, 0};
        if (::poll(&pf, 1, 100) > 0) {
            const ssize_t n = ::read(p[0], buf, sizeof buf);
            if (n > 0 && r.out.size() < 65536) r.out.append(buf, size_t(n));
        }
        if (!exited && ::waitpid(pid, &status, WNOHANG) == pid) exited = true;
        if (exited) break;
        if (monoS() - t0 > timeoutS) {
            ::kill(pid, SIGKILL);
            ::waitpid(pid, &status, 0);
            r.out += "\n(timed out)";
            ::close(p[0]);
            return r;
        }
    }
    ::fcntl(p[0], F_SETFL, O_NONBLOCK);
    for (ssize_t n; (n = ::read(p[0], buf, sizeof buf)) > 0;)
        if (r.out.size() < 65536) r.out.append(buf, size_t(n));
    ::close(p[0]);
    r.code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return r;
}

Dlss5Agent::Dlss5Agent(AgentOptions o) : o_(std::move(o))
{
    if (o_.dir.empty()) o_.dir = da::agentDir();
    helperPid = pidFileHelper;
    // A previous refraktd started the helper that runs now: keep managing it.
    da::Fields f;
    if (da::readFields(o_.dir + "/owned", f)) {
        const int pid = std::atoi(da::get(f, "pid").c_str());
        if (pid > 0 && pid == pidFileHelper()) {
            ownedPid_ = pid;
            lastWantS_ = monoS();  // full grace period before an idle stop
            fprintf(stderr, "refraktd: dlss5: adopting the helper we started earlier (pid %d)\n", pid);
        } else {
            ::unlink((o_.dir + "/owned").c_str());
        }
    }
}

bool Dlss5Agent::autoStart()
{
#ifdef REFRAKT_AGENT_HAVE_CORE
    const std::string path = o_.configPath.empty() ? refrakt::defaultConfigPath() : o_.configPath;
    struct stat sb{};
    const long long m = ::stat(path.c_str(), &sb) == 0
                            ? (long long)sb.st_mtim.tv_sec * 1000000000LL + sb.st_mtim.tv_nsec + sb.st_size
                            : -1;
    if (m != cfgMtimeNs_) {
        cfgMtimeNs_ = m;
        autoStart_ = true;
        if (auto c = refrakt::loadConfigFile(path)) {
            bool b = true;
            if (auto v = c->get("dlss5", "auto_start"); v && refrakt::parseBool(*v, &b)) autoStart_ = b;
        }
    }
#endif
    return autoStart_;
}

void Dlss5Agent::setState(const char* st, std::string msg)
{
    if (state_ != st || message_ != msg)
        fprintf(stderr, "refraktd: dlss5: %s%s%s\n", st, msg.empty() ? "" : ": ", msg.c_str());
    state_ = st;
    message_ = std::move(msg);
}

void Dlss5Agent::writeStatus(double nowS, bool force)
{
    da::Fields f{{"state", state_},
                 {"message", message_},
                 {"owned", ownedPid_ ? std::to_string(ownedPid_) : "0"},
                 {"auto_start", autoStart_ ? "1" : "0"}};
    std::string key;
    for (const auto& [k, v] : f) key += k + "=" + v + ";";
    if (!force && key == lastWritten_ && nowS - lastWriteS_ < 2.0) return;
    char t[32];
    std::snprintf(t, sizeof t, "%.0f", da::realtimeS());
    f["time"] = t;
    if (da::writeFields(o_.dir + "/agent.status", f)) {
        lastWritten_ = key;
        lastWriteS_ = nowS;
    }
}

void Dlss5Agent::saveOwned()
{
    if (ownedPid_) da::writeFields(o_.dir + "/owned", {{"pid", std::to_string(ownedPid_)}});
    else ::unlink((o_.dir + "/owned").c_str());
}

std::string Dlss5Agent::logReason()
{
    // The helper's log file as its config names it.
    std::string log;
    const std::string helper = findHelper(o_.helper);
    if (!helper.empty()) {
        const CmdResult c = run({helper, "config"}, 15);
        for (const auto& l : lines(c.out))
            if (l.rfind("log_file=", 0) == 0) log = l.substr(9);
    }
    if (log.empty()) {
        const char* sh = std::getenv("XDG_STATE_HOME");
        const char* h = std::getenv("HOME");
        log = sh && *sh ? std::string(sh) + "/dlssnr/helper.log" : std::string(h ? h : "") + "/.local/state/dlssnr/helper.log";
    }
    std::ifstream f(log, std::ios::binary);
    if (!f) return {};
    f.seekg(0, std::ios::end);
    const std::streamoff size = f.tellg();
    f.seekg(std::max<std::streamoff>(0, size - 4096));
    std::string tail((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto ls = lines(tail);
    if (size > 4096 && !ls.empty()) ls.erase(ls.begin());  // partial first line
    return pickReason(ls);
}

void Dlss5Agent::fail(double nowS, const std::string& why)
{
    ++failures_;
    const double backoff = std::min(300.0, 10.0 * std::pow(2.0, failures_ - 1));  // 10, 20, 40 ... 300 s
    nextTryS_ = nowS + backoff;
    failReason_ = clip(why.empty() ? "unknown error" : why);
    startedAtS_ = 0;
    fprintf(stderr, "refraktd: dlss5: helper failed (%d): %s; next try in %.0f s\n", failures_,
            failReason_.c_str(), backoff);
    setState(da::kFailed, failReason_);
}

void Dlss5Agent::startHelper(double nowS)
{
    const std::string helper = findHelper(o_.helper);
    setState(da::kStarting, "starting helper");
    writeStatus(nowS, true);  // the effect shows "starting" while `start` runs
    std::vector<std::string> argv{helper, "start"};
    std::string systemdRun = o_.scope ? findInPath("systemd-run") : std::string();
    if (!systemdRun.empty()) {
        // Own scope: the helper must not live in refraktd.service's cgroup,
        // or restarting refraktd would kill it.
        argv = {systemdRun, "--user", "--scope", "--quiet", "--collect",
                "--unit=refrakt-dlssnr-helper-" + std::to_string(::getpid()) + "-" +
                    std::to_string((long long)(nowS * 1000)),
                "--description=dlssnr-helper started by refraktd", helper, "start"};
    }
    fprintf(stderr, "refraktd: dlss5: running %s start%s\n", helper.c_str(),
            systemdRun.empty() ? "" : " (own systemd scope)");
    CmdResult r = run(argv, 180);
    if (r.code != 0 && !systemdRun.empty() && r.out.find("helper") == std::string::npos) {
        fprintf(stderr, "refraktd: dlss5: systemd-run failed (%s); starting directly\n", trim(r.out).c_str());
        o_.scope = false;
        r = run({helper, "start"}, 180);
    }
    const std::string out = trim(r.out);
    if (r.code != 0) {
        std::string why = pickReason(lines(out));
        if (why.find("check ") != std::string::npos || why.empty()) {
            const std::string l = logReason();
            if (!l.empty()) why = why.empty() ? l : why + " (log: " + l + ")";
        }
        fail(nowS, why.empty() ? "dlssnr-helper start exited with " + std::to_string(r.code) : why);
        return;
    }
    if (int pid = parsePid(out, "helper started (pid "); pid > 0) {
        ownedPid_ = pid;
        saveOwned();
        startedAtS_ = nowS;
        fprintf(stderr, "refraktd: dlss5: helper started (pid %d), waiting for it to answer\n", pid);
        setState(da::kStarting, "starting helper");
    } else {
        // "already running": the user's (or someone else's) helper, never ours to stop.
        fprintf(stderr, "refraktd: dlss5: %s\n", out.c_str());
        setState(da::kRunning, "helper running");
    }
}

void Dlss5Agent::stopHelper(const char* why)
{
    const std::string helper = findHelper(o_.helper);
    fprintf(stderr, "refraktd: dlss5: stopping the helper we started (pid %d): %s\n", ownedPid_, why);
    const CmdResult r = run({helper, "stop"}, 60);
    fprintf(stderr, "refraktd: dlss5: dlssnr-helper stop: %s (exit %d)\n", trim(r.out).c_str(), r.code);
    ownedPid_ = 0;
    startedAtS_ = 0;
    saveOwned();
}

void Dlss5Agent::tick(double nowS)
{
    std::string why;
    if (!da::ensureDir(o_.dir, &why)) {
        static bool warned = false;
        if (!warned) fprintf(stderr, "refraktd: dlss5: %s; auto-start disabled\n", why.c_str());
        warned = true;
        return;
    }
    const bool autoOn = autoStart();
    const double realNow = da::realtimeS();
    bool wanted = false, answering = false;
    std::string clientReason;
    for (const auto& w : da::listWants(o_.dir, realNow)) {
        if (w.ageS > da::kWantDeleteS) {
            ::unlink((o_.dir + "/" + w.name).c_str());
            continue;
        }
        if (w.ageS > da::kWantFreshS) continue;
        wanted = true;
        if (da::get(w.f, "alive") == "1") answering = true;
        else if (clientReason.empty()) clientReason = da::get(w.f, "reason");
    }
    int pid = helperPid ? helperPid() : 0;

    // Our helper went away (crash, or the user stopped it) or was replaced.
    if (ownedPid_ && pid != ownedPid_) {
        const bool died = pid == 0 && wanted;
        fprintf(stderr, "refraktd: dlss5: the helper we started (pid %d) is gone%s\n", ownedPid_,
                pid ? "; another one runs now (not ours)" : "");
        ownedPid_ = 0;
        saveOwned();
        if (died) {
            const std::string l = logReason();
            fail(nowS, "helper exited" + (l.empty() ? std::string() : ": " + l));
        }
        startedAtS_ = 0;
    }
    if (wanted) lastWantS_ = nowS;

    if (!wanted) {
        failures_ = 0;
        nextTryS_ = 0;
        if (ownedPid_ && pid == ownedPid_ && nowS - lastWantS_ >= o_.stopDelayS) {
            char b[96];
            std::snprintf(b, sizeof b, "no dlss5 in any active chain for %.0f s", nowS - lastWantS_);
            stopHelper(b);
            pid = helperPid ? helperPid() : 0;
        }
        if (pid && pid == ownedPid_) {
            setState(da::kRunning, "helper running (unused; stops after " +
                                       std::to_string(int(o_.stopDelayS)) + " s)");
        } else {
            setState(pid ? da::kRunning : da::kIdle, pid ? "helper running" : "");
        }
    } else if (pid || answering) {  // answering without a pid file: someone's helper runs anyway
        if (answering) {
            if (startedAtS_) fprintf(stderr, "refraktd: dlss5: helper answers (%.1f s after start)\n", nowS - startedAtS_);
            startedAtS_ = 0;
            failures_ = 0;
            setState(da::kRunning, "helper running");
        } else if (ownedPid_ && startedAtS_ && nowS - startedAtS_ > o_.answerTimeoutS) {
            // Running but never answering (NGX / model failure): report, no restart loop.
            if (state_ != da::kFailed || !clientReason.empty()) {  // the log is read once, not every tick
                const std::string l = clientReason.empty() ? logReason() : clientReason;
                setState(da::kFailed, "helper runs but does not answer" + (l.empty() ? std::string() : ": " + clip(l)));
            }
        } else if (ownedPid_ && startedAtS_) {
            setState(da::kStarting, "starting helper");
        } else {
            setState(da::kRunning, clientReason.empty() ? "helper running" : "helper running (" + clip(clientReason) + ")");
        }
    } else if (!autoOn) {
        setState(da::kOff, "auto_start is off ([dlss5] in refrakt.ini); start it with: dlssnr-helper start");
    } else if (findHelper(o_.helper).empty()) {
        setState(da::kMissing, "dlssnr-helper not found (install it, see docs/dlss5.md)");
    } else if (nowS >= nextTryS_) {
        startHelper(nowS);
    } else {
        setState(da::kFailed, failReason_ + " (retry in " + std::to_string(int(nextTryS_ - nowS + 0.5)) + " s)");
    }
    writeStatus(nowS, false);
}

void Dlss5Agent::shutdown(double nowS)
{
    if (!ownedPid_) return;
    const int pid = helperPid ? helperPid() : 0;
    if (pid != ownedPid_) return;
    bool wanted = false;
    for (const auto& w : da::listWants(o_.dir, da::realtimeS()))
        if (w.ageS <= da::kWantFreshS) wanted = true;
    if (wanted) {
        fprintf(stderr, "refraktd: dlss5: exiting; the helper (pid %d) stays for the running game\n", ownedPid_);
        return;
    }
    stopHelper("refraktd is exiting");
    setState(da::kIdle, "");
    writeStatus(nowS, true);
}

Dlss5AgentThread::Dlss5AgentThread(AgentOptions o) : agent_(std::move(o))
{
    th_ = std::thread([this] {
        std::unique_lock lk(m_);
        while (!quit_) {
            lk.unlock();
            agent_.tick(monoS());
            lk.lock();
            cv_.wait_for(lk, std::chrono::seconds(1), [this] { return quit_; });
        }
    });
}

Dlss5AgentThread::~Dlss5AgentThread() { stop(); }

void Dlss5AgentThread::stop()
{
    {
        std::lock_guard lk(m_);
        if (quit_ && !th_.joinable()) return;
        quit_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) {
        th_.join();
        agent_.shutdown(monoS());
    }
}

}  // namespace refrakt::depthd
