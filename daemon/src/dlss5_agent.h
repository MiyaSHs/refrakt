// SPDX-License-Identifier: MIT-0
// DLSS5 helper manager inside refraktd: starts the user's `dlssnr-helper`
// when a `dlss5` effect in an active chain wants it, stops it ~60 s after the
// last one went away, and only if refraktd started it. Talks to the effect
// through the files in daemon/include/dlss5_agent_proto.h and to the helper
// only through its CLI (start / stop / config). See docs/dlss5.md.
#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace refrakt::depthd {

struct AgentOptions {
    std::string dir;         // "" = dlss5agent::agentDir()
    std::string helper;      // dlssnr-helper ("" = $REFRAKT_DLSS5_HELPER, PATH, ~/.local/bin)
    std::string configPath;  // refrakt.ini ("" = refrakt's default path)
    double stopDelayS = 60;  // unused this long -> stop a helper we started ($REFRAKT_DLSS5_STOP_DELAY_S)
    double answerTimeoutS = 90;  // started but no client sees it answer -> failed
    bool scope = true;       // run `start` in its own systemd user scope ($REFRAKT_DLSS5_SCOPE=0 off)
    bool verbose = false;
    static AgentOptions fromEnv();
};

struct CmdResult {
    int code = -1;  // exit status; -1 could not run / timed out
    std::string out;  // stdout + stderr
};
// Runs argv (no shell), stdin /dev/null, output captured; kills it after timeoutS.
CmdResult runCommand(const std::vector<std::string>& argv, double timeoutS);

class Dlss5Agent {
public:
    explicit Dlss5Agent(AgentOptions o);
    // One step; nowS = monotonic seconds. Blocks while a helper command runs.
    void tick(double nowS);
    // refraktd is exiting: stop the helper if we started it and nobody wants it
    // (a restart while a game runs keeps it; the next refraktd adopts it).
    void shutdown(double nowS);

    const std::string& state() const { return state_; }
    const std::string& message() const { return message_; }
    int ownedPid() const { return ownedPid_; }

    // Test hooks.
    std::function<CmdResult(const std::vector<std::string>&, double)> run = runCommand;
    std::function<int()> helperPid;  // running helper (runner pid) or 0; default: the helper's pid file

private:
    bool autoStart();
    void startHelper(double nowS);
    void stopHelper(const char* why);
    void fail(double nowS, const std::string& why);
    std::string logReason();
    void setState(const char* st, std::string msg);
    void writeStatus(double nowS, bool force);
    void saveOwned();

    AgentOptions o_;
    std::string state_ = "idle", message_;
    std::string lastWritten_;
    double lastWriteS_ = -1e9;
    int ownedPid_ = 0;
    double lastWantS_ = -1e9;   // last tick with a fresh want
    double startedAtS_ = 0;     // our `start` succeeded at (0 = not waiting for an answer)
    double nextTryS_ = 0;       // backoff
    int failures_ = 0;
    std::string failReason_;
    // refrakt.ini [dlss5] auto_start, re-read when the file changes.
    bool autoStart_ = true;
    long long cfgMtimeNs_ = -2;
};

// Runs Dlss5Agent::tick about once a second on its own thread.
class Dlss5AgentThread {
public:
    explicit Dlss5AgentThread(AgentOptions o);
    ~Dlss5AgentThread();  // stop(): joins and runs Dlss5Agent::shutdown
    void stop();

private:
    Dlss5Agent agent_;
    std::mutex m_;
    std::condition_variable cv_;
    bool quit_ = false;
    std::thread th_;
};

}  // namespace refrakt::depthd
