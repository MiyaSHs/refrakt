// SPDX-License-Identifier: MIT-0
// DLSS5 helper agent (daemon/src/dlss5_agent.cpp) against a fake dlssnr-helper
// (command runner + pid hooks) and want files in a temp directory.
#include "dlss5_agent.h"
#include "dlss5_agent_proto.h"

#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace refrakt::depthd;
namespace da = refrakt::dlss5agent;

static int g_fail = 0;
#define CHECK(c)                                                                \
    do {                                                                        \
        if (!(c)) {                                                             \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                           \
        }                                                                       \
    } while (0)

struct Fake {
    int pid = 0;           // running helper
    int nextPid = 4242;
    int starts = 0, stops = 0;
    int startCode = 0;
    std::string startOut;
    std::vector<std::string> last;
    CmdResult operator()(const std::vector<std::string>& a, double)
    {
        last = a;
        const std::string cmd = a.back();
        if (cmd == "start") {
            ++starts;
            if (startCode) return {startCode, startOut};
            if (pid) return {0, "helper already running (pid " + std::to_string(pid) + ")\n"};
            pid = nextPid;
            return {0, "helper started (pid " + std::to_string(pid) + ")\n  runner: proton\n"};
        }
        if (cmd == "stop") {
            ++stops;
            pid = 0;
            return {0, "helper stopped\n"};
        }
        if (cmd == "config") return {0, "log_file=/nonexistent/helper.log\n"};
        return {1, "?"};
    }
};

static std::string tmpDir()
{
    char t[] = "/tmp/refrakt-agent-test-XXXXXX";
    return mkdtemp(t);
}

static void want(const std::string& dir, const char* name, bool alive, const char* reason = "")
{
    CHECK(da::writeFields(dir + "/" + name, {{"pid", "1"}, {"alive", alive ? "1" : "0"}, {"reason", reason}}));
}

static da::Fields status(const std::string& dir)
{
    da::Fields f;
    da::readFields(dir + "/agent.status", f);
    return f;
}

static Dlss5Agent make(const std::string& dir, Fake& fk, const std::string& cfg = "")
{
    AgentOptions o;
    o.dir = dir;
    o.helper = "/fake/dlssnr-helper";
    o.configPath = cfg.empty() ? dir + "/none.ini" : cfg;
    o.scope = false;
    o.stopDelayS = 60;
    o.answerTimeoutS = 90;
    Dlss5Agent a(o);
    a.run = [&fk](const std::vector<std::string>& v, double t) { return fk(v, t); };
    a.helperPid = [&fk] { return fk.pid; };
    return a;
}

static void testStartAnswerStop()
{
    const std::string dir = tmpDir();
    Fake fk;
    Dlss5Agent a = make(dir, fk);
    a.tick(100);
    CHECK(a.state() == "idle" && fk.starts == 0);
    CHECK(status(dir)["state"] == "idle");

    want(dir, "want-1-1", false);
    a.tick(101);
    CHECK(fk.starts == 1 && a.ownedPid() == 4242 && a.state() == "starting");
    CHECK(status(dir)["state"] == "starting" && status(dir)["owned"] == "4242");
    {
        da::Fields f;
        CHECK(da::readFields(dir + "/owned", f) && f["pid"] == "4242");
    }
    a.tick(102);  // still waiting, no second start
    CHECK(fk.starts == 1 && a.state() == "starting");

    want(dir, "want-1-1", true);
    a.tick(105);
    CHECK(a.state() == "running" && status(dir)["message"] == "helper running");

    // Out of the chain: kept for the stop delay, then stopped.
    ::unlink((dir + "/want-1-1").c_str());
    a.tick(106);
    CHECK(fk.stops == 0 && a.state() == "running");
    a.tick(150);
    CHECK(fk.stops == 0);
    a.tick(166);
    CHECK(fk.stops == 1 && a.ownedPid() == 0 && fk.pid == 0 && a.state() == "idle");
    CHECK(::access((dir + "/owned").c_str(), F_OK) != 0);

    // Back in a chain within the delay: no stop.
    want(dir, "want-1-2", false);
    a.tick(200);
    CHECK(fk.starts == 2 && a.ownedPid() == 4242);
    ::unlink((dir + "/want-1-2").c_str());
    a.tick(230);
    want(dir, "want-1-3", true);
    a.tick(250);
    ::unlink((dir + "/want-1-3").c_str());
    a.tick(300);  // 50 s since the last want
    CHECK(fk.stops == 1);
    a.tick(311);
    CHECK(fk.stops == 2);
}

static void testUserHelperNeverStopped()
{
    const std::string dir = tmpDir();
    Fake fk;
    fk.pid = 777;  // the user started it
    Dlss5Agent a = make(dir, fk);
    want(dir, "want-2-1", true);
    a.tick(10);
    CHECK(fk.starts == 0 && a.ownedPid() == 0 && a.state() == "running");
    ::unlink((dir + "/want-2-1").c_str());
    a.tick(100);
    a.tick(1000);
    a.shutdown(1001);
    CHECK(fk.stops == 0);

    // `start` says "already running" (pid file appeared between our check and start): not ours.
    Fake fk2;
    Dlss5Agent b = make(dir, fk2);
    b.helperPid = [] { return 0; };
    fk2.pid = 778;
    want(dir, "want-2-2", false);
    b.tick(10);
    CHECK(fk2.starts == 1 && b.ownedPid() == 0);
    ::unlink((dir + "/want-2-2").c_str());
    b.helperPid = [&fk2] { return fk2.pid; };
    b.tick(500);
    CHECK(fk2.stops == 0);
}

static void testFailureBackoff()
{
    const std::string dir = tmpDir();
    Fake fk;
    fk.startCode = 1;
    fk.startOut = "error: proton runner not executable: /x/proton\n";
    Dlss5Agent a = make(dir, fk);
    want(dir, "want-3-1", false);
    a.tick(10);
    CHECK(fk.starts == 1 && a.state() == "failed");
    CHECK(status(dir)["message"].find("proton runner not executable") != std::string::npos);
    for (double t = 11; t < 20; t += 1) a.tick(t);
    CHECK(fk.starts == 1);  // 10 s backoff
    CHECK(status(dir)["message"].find("retry in") != std::string::npos);
    a.tick(20.5);
    CHECK(fk.starts == 2);
    for (double t = 21; t < 40; t += 1) a.tick(t);
    CHECK(fk.starts == 2);  // 20 s backoff now
    a.tick(41);
    CHECK(fk.starts == 3);
    // Works again.
    fk.startCode = 0;
    a.tick(200);
    CHECK(fk.starts == 4 && a.ownedPid() == 4242);

    // Our helper dies while wanted (it never answered, so the failure count
    // keeps growing): failure with backoff (80 s now), no tight restart.
    fk.pid = 0;
    a.tick(201);
    CHECK(a.state() == "failed" && a.ownedPid() == 0);
    a.tick(212);
    CHECK(fk.starts == 4);
    a.tick(282);
    CHECK(fk.starts == 5);
}

static void testNoAnswer()
{
    const std::string dir = tmpDir();
    Fake fk;
    Dlss5Agent a = make(dir, fk);
    want(dir, "want-4-1", false, "helper not running (state 3): model failed");
    a.tick(10);
    CHECK(a.state() == "starting");
    a.tick(60);
    CHECK(a.state() == "starting");
    a.tick(101);
    CHECK(a.state() == "failed" && a.message().find("model failed") != std::string::npos);
    CHECK(fk.starts == 1);
}

static void testStaleWants()
{
    const std::string dir = tmpDir();
    Fake fk;
    Dlss5Agent a = make(dir, fk);
    want(dir, "want-5-1", true);
    timespec old[2] = {{0, UTIME_OMIT}, {std::time(nullptr) - 30, 0}};
    CHECK(utimensat(AT_FDCWD, (dir + "/want-5-1").c_str(), old, 0) == 0);
    a.tick(10);
    CHECK(fk.starts == 0 && a.state() == "idle");  // a dead game's want does not count
    timespec older[2] = {{0, UTIME_OMIT}, {std::time(nullptr) - 500, 0}};
    CHECK(utimensat(AT_FDCWD, (dir + "/want-5-1").c_str(), older, 0) == 0);
    a.tick(11);
    CHECK(::access((dir + "/want-5-1").c_str(), F_OK) != 0);  // cleaned up
}

static void testAutoStartOff()
{
#ifdef REFRAKT_AGENT_HAVE_CORE
    const std::string dir = tmpDir();
    const std::string ini = dir + "/refrakt.ini";
    std::ofstream(ini) << "[general]\nchain = dlss5\n\n[dlss5]\nauto_start = false ; manual\n";
    Fake fk;
    Dlss5Agent a = make(dir, fk, ini);
    want(dir, "want-6-1", false);
    a.tick(10);
    CHECK(fk.starts == 0 && a.state() == "off" && status(dir)["auto_start"] == "0");
    std::ofstream(ini) << "[general]\nchain = dlss5\n\n[dlss5]\nauto_start = true\n\n";
    a.tick(11);
    CHECK(fk.starts == 1 && a.state() == "starting");
#endif
}

static void testShutdown()
{
    const std::string dir = tmpDir();
    Fake fk;
    {
        Dlss5Agent a = make(dir, fk);
        want(dir, "want-7-1", false);
        a.tick(10);
        CHECK(a.ownedPid() == 4242);
        a.shutdown(11);  // a game still wants it: kept
        CHECK(fk.stops == 0);
    }
    {
        // The next refraktd adopts it (needs the real pid file check, so only the
        // owned file is checked here) and stops it on exit when nobody wants it.
        Dlss5Agent b = make(dir, fk);
        ::unlink((dir + "/want-7-1").c_str());
        b.shutdown(20);
        CHECK(fk.stops == 0);  // not adopted: the fake pid is not a real helper process
    }
    Dlss5Agent c = make(dir, fk);
    want(dir, "want-7-2", false);
    fk.pid = 0;
    c.tick(30);
    ::unlink((dir + "/want-7-2").c_str());
    c.shutdown(31);
    CHECK(fk.stops == 1 && fk.pid == 0);
}

static void testRunCommand()
{
    CmdResult r = runCommand({"/bin/sh", "-c", "echo out; echo err >&2; exit 3"}, 5);
    CHECK(r.code == 3 && r.out.find("out") != std::string::npos && r.out.find("err") != std::string::npos);
    // A background child holding the pipe must not block us.
    r = runCommand({"/bin/sh", "-c", "sleep 5 & echo started"}, 3);
    CHECK(r.code == 0 && r.out.find("started") != std::string::npos);
    r = runCommand({"/nonexistent/x"}, 1);
    CHECK(r.code != 0);
}

int main()
{
    testStartAnswerStop();
    testUserHelperNeverStopped();
    testFailureBackoff();
    testNoAnswer();
    testStaleWants();
    testAutoStartOff();
    testShutdown();
    testRunCommand();
    if (g_fail) std::fprintf(stderr, "%d check(s) failed\n", g_fail);
    else std::printf("dlss5_agent: ok\n");
    return g_fail ? 1 : 0;
}
