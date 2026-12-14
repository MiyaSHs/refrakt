// SPDX-License-Identifier: MIT-0
// dlss5 logic + NrClient against a fake helper on a sparse temp file.
#include "dlss5_logic.h"
#include "nr_client.h"
#include "nr_wire.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace refrakt::dlss5;
namespace off = refrakt::dlss5::wire::off;

static int g_fail = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                    \
        }                                                                \
    } while (0)

static uint32_t* u32(uint8_t* b, size_t o) { return reinterpret_cast<uint32_t*>(b + o); }
static uint32_t ld(uint8_t* b, size_t o) { return std::atomic_ref<uint32_t>(*u32(b, o)).load(); }
static void st(uint8_t* b, size_t o, uint32_t v) { std::atomic_ref<uint32_t>(*u32(b, o)).store(v); }

static void testParams()
{
    Params p;
    CHECK(p.model.style == 2 && p.model.passes == 1 && p.compose.mix == 1.f);
    CHECK(applyParam(p, "style", 0.4f) && p.model.style == 0);
    CHECK(applyParam(p, "style", 9.f) && p.model.style == 2);
    CHECK(applyParam(p, "passes", 0.f) && p.model.passes == 1);
    CHECK(applyParam(p, "passes", 7.f) && p.model.passes == 5);
    CHECK(applyParam(p, "intensity", 3.f) && p.model.intensity == 1.f);
    CHECK(applyParam(p, "skin", -5.f) && p.model.skin == -1.f);
    CHECK(applyParam(p, "motion", 0.f) && p.model.motion == 0);
    CHECK(applyParam(p, "ghost_guard", 10.f) && p.compose.ghostGuard == ComposeSettings::kGuardOff);
    CHECK(applyParam(p, "send_every", 0.f) && p.compose.sendEvery == 1);
    CHECK(!applyParam(p, "stabilize", 1.f));  // the helper's stabilizer is never exposed
    CHECK(p.helper == HelperChoice::Auto);
    CHECK(applyParam(p, "helper", 1.f) && p.helper == HelperChoice::Refrakt);
    CHECK(applyParam(p, "helper", 9.f) && p.helper == HelperChoice::External);
    CHECK(resolveHelper(HelperChoice::Auto, false) == HelperChoice::External);
    CHECK(resolveHelper(HelperChoice::Auto, true) == HelperChoice::Refrakt);
    CHECK(resolveHelper(HelperChoice::External, true) == HelperChoice::External);
    CHECK(std::string(helperName(HelperChoice::Refrakt)) == "refrakt");
    CHECK(!applyParam(p, "denoise", 1.f));
    ModelSettings a, b;
    b.sharpness = 0.5f;  // read every frame by the helper: not latched
    CHECK(a.sameLatched(b));
    b.tone = 2.f;
    CHECK(!a.sameLatched(b));
    CHECK(std::string(styleName(1)) == "Natural");
}

static void testSlots()
{
    SlotRing r(4);
    CHECK(r.pick(10, 2, -1) == 0);
    r.markUsed(0, 10);
    CHECK(r.pick(11, 2, -1) == 1);
    r.markBusy(1);
    CHECK(r.pick(11, 2, 2) == 3);
    r.markUsed(2, 11);
    r.markUsed(3, 11);
    CHECK(r.pick(12, 2, -1) == -1);  // 0 used at 10: 10 + 2 < 12 is false
    CHECK(r.pick(13, 2, -1) == 0);
    CHECK(r.pick(13, 2, 0) == -1);
    r.release(1);
    CHECK(r.pick(13, 2, 0) == 1);
    CHECK(!readbackDone(5, 7, 2) && readbackDone(5, 8, 2));
}

// Frame pairing (the 2026-12-13 ghosting): an answer is used only for the
// proxy it belongs to, only while young, never across a reset.
static void testPairing()
{
    using Skip = EditPairing::Skip;
    EditPairing pr;
    // Nothing answered yet: pass-through.
    auto d = pr.decide(1, 0, 250);
    CHECK(!d.apply && d.why == Skip::NoAnswer);

    // Proxy of frame 10 packed at t=1000, answered while frame 14 records.
    pr.submitted(10, 1000);
    CHECK(pr.returned(10, true, 14, 1040));
    d = pr.decide(14, 1040, 250);
    CHECK(d.apply && d.editFrame == 10 && d.age == 4);
    d = pr.decide(20, 1200, 250);
    CHECK(d.apply && d.editFrame == 10 && d.age == 10);
    // Too old (> 250 ms since frame 10 was packed): pass-through, not a stuck copy.
    d = pr.decide(30, 1251, 250);
    CHECK(!d.apply && d.why == Skip::Stale);

    // An answer that is not for our outstanding proxy is refused.
    pr.submitted(31, 1300);
    CHECK(!pr.returned(30, true, 33, 1320));
    CHECK(pr.holding() && pr.heldFrame() == 10);
    CHECK(pr.returned(31, true, 33, 1320));  // ours
    CHECK(!pr.returned(31, true, 34, 1330));  // answered once only
    // A failed exchange is refused and keeps nothing new.
    pr.submitted(40, 1400);
    CHECK(!pr.returned(40, false, 43, 1430));
    CHECK(pr.holding() && pr.heldFrame() == 31);
    // An answer can never be applied to its own or an earlier frame.
    pr.submitted(50, 1500);
    CHECK(!pr.returned(50, true, 50, 1500));

    // Reset (scene cut): held edit dropped, the answer in flight (packed
    // before the cut) is refused, the next one after the cut is used.
    pr.submitted(60, 2000);
    CHECK(pr.returned(60, true, 63, 2030));
    CHECK(pr.decide(63, 2030, 250).apply);
    pr.submitted(64, 2040);
    pr.reset(65);
    d = pr.decide(65, 2050, 250);
    CHECK(!d.apply && d.why == Skip::Reset);
    CHECK(!pr.returned(64, true, 67, 2070));  // proxy from before the cut
    CHECK(!pr.decide(67, 2070, 250).apply);
    pr.submitted(68, 2080);
    CHECK(pr.returned(68, true, 71, 2110));
    d = pr.decide(71, 2110, 250);
    CHECK(d.apply && d.editFrame == 68 && d.age == 3);

    // GPU feedback: a camera jump (most edited pixels stale) resets; feedback
    // about an edit that is no longer held, or a still scene, does not.
    CHECK(!pr.feedback(68, 75, 1000, 100));
    CHECK(pr.holding());
    CHECK(!pr.feedback(60, 75, 1000, 900));  // old edit
    CHECK(pr.holding());
    pr.submitted(72, 2120);  // in flight while the camera jumps
    CHECK(pr.feedback(68, 76, 1000, 600));
    d = pr.decide(76, 2150, 250);
    CHECK(!pr.holding() && !d.apply && d.why == Skip::Reset);
    // A jump is a soft reset: the answer in flight is still taken (the shader's
    // per-pixel gate judges it), so a scene that stops moving gets it at once.
    CHECK(pr.returned(72, true, 80, 2180));
    CHECK(pr.decide(80, 2180, 250).apply);
    CHECK(pr.stats().jumps == 1 && pr.stats().resets == 1);

    // Statistics: latency and age bookkeeping.
    EditPairing q;
    q.submitted(100, 0);
    CHECK(q.returned(100, true, 106, 60));
    for (uint64_t f = 106; f < 110; ++f) q.decide(f, 60 + (f - 106) * 16, 250);
    const auto st = q.takeStats();
    CHECK(st.submitted == 1 && st.answered == 1 && st.composited == 4);
    CHECK(st.latencyMsSum == 60.0 && st.latencyFramesSum == 6 && st.ageMax == 9 && st.ageSum == 6 + 7 + 8 + 9);
    CHECK(q.stats().composited == 0);
    CHECK(std::string(skipName(Skip::Stale)) == "answer too old");

    Params p;
    CHECK(p.compose.maxAgeMs == 500);
    CHECK(applyParam(p, "max_age_ms", 5000.f) && p.compose.maxAgeMs == 1000);
    CHECK(applyParam(p, "max_age_ms", 1.f) && p.compose.maxAgeMs == 20);
}

static void testPath()
{
    CHECK(wire::channelPath("/a", "/b", "7", 1000) == "/a");
    CHECK(wire::channelPath(nullptr, "/b", "7", 1000) == "/b");
    CHECK(wire::channelPath("", "", "7", 1000) == "/tmp/dlssnr-7/shm.bin");
    CHECK(wire::channelPath(nullptr, nullptr, nullptr, 1000) == "/tmp/dlssnr-1000/shm.bin");
}

static void testClient(const std::string& dir)
{
    const std::string path = dir + "/shm.bin";
    std::atomic<bool> stop{false};
    NrClient c;
    std::string why;
    CHECK(!c.attach(path, &why));  // missing: fail-open
    const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    CHECK(fd >= 0);
    CHECK(::ftruncate(fd, off_t(wire::kMinFileBytes + wire::kRegionBytes)) == 0);
    auto* b = static_cast<uint8_t*>(::mmap(nullptr, wire::kMinFileBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
    ::close(fd);
    CHECK(b != MAP_FAILED);
    CHECK(!c.attach(path, &why));  // zero header: not initialised
    st(b, off::magic, wire::kMagic);
    st(b, off::version, 18);
    CHECK(!c.attach(path, &why) && why.find("version") != std::string::npos);
    st(b, off::version, wire::kVersion);
    st(b, off::helperState, wire::kStateRunning);
    st(b, off::stabilize, 1);
    CHECK(c.attach(path, &why));
    CHECK(c.helperAlive(1000));
    CHECK(c.helperAlive(3000));
    CHECK(!c.helperAlive(5000));  // no heartbeat for 4 s
    st(b, off::heartbeat, 1);
    CHECK(c.helperAlive(5001));

    const uint32_t tuning0 = ld(b, off::tuningSeq);
    ModelSettings ms;
    ms.style = 1;
    ms.passes = 3;
    c.applySettings(ms);
    CHECK(ld(b, off::style) == 1 && ld(b, off::passes) == 3 && ld(b, off::enabled) == 1);
    CHECK(ld(b, off::stabilize) == 0);
    CHECK(ld(b, off::tuningSeq) == tuning0 + 1);
    ms.sharpness = 0.5f;  // not latched: no rebuild
    c.applySettings(ms);
    CHECK(ld(b, off::tuningSeq) == tuning0 + 1);

    // Fake helper: inverts the proxy.
    std::thread helper([b] {
        uint32_t last = ld(b, off::seqResp);
        for (int i = 0; i < 2000; ++i) {
            const uint32_t req = ld(b, off::seqReq);
            if (req != last) {
                const uint32_t w = ld(b, off::width), h = ld(b, off::height);
                for (size_t k = 0; k < size_t(w) * h * 4; ++k)
                    b[wire::kAnswerOffset + k] = uint8_t(255 - b[wire::kProxyOffset + k]);
                st(b, off::answeredW, w);
                st(b, off::answeredH, h);
                st(b, off::seqOk, req);
                std::atomic_thread_fence(std::memory_order_release);
                st(b, off::seqResp, req);
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
    std::vector<uint8_t> in(16 * 8 * 4), out(in.size());
    for (size_t k = 0; k < in.size(); ++k) in[k] = uint8_t(k);
    CHECK(c.exchange(in.data(), 16, 8, out.data(), 2000, stop) == NrClient::Result::Ok);
    helper.join();
    CHECK(out[0] == 255 && out[5] == 250);
    CHECK(ld(b, off::hdrActive) == 0 && ld(b, off::layerProxySeq) == 0);
    CHECK(!c.otherClientActive());
    // No helper answering: timeout, never hangs.
    CHECK(c.exchange(in.data(), 16, 8, out.data(), 50, stop) == NrClient::Result::Timeout);
    // The idle callback runs while waiting (keeps the auto-start request fresh).
    int idles = 0;
    CHECK(c.exchange(in.data(), 16, 8, out.data(), 700, stop, [&] { ++idles; }) == NrClient::Result::Timeout);
    CHECK(idles >= 2);
    // Another client bumps the client heartbeat.
    st(b, off::layerHeartbeat, ld(b, off::layerHeartbeat) + 5);
    CHECK(c.otherClientActive());
    ::munmap(b, wire::kMinFileBytes);
    c.detach();
    ::unlink(path.c_str());
}

int main()
{
    testParams();
    testSlots();
    testPairing();
    testPath();
    char tmpl[] = "/tmp/refrakt-dlss5-test-XXXXXX";
    const char* base = std::getenv("TMPDIR");
    std::string t = base && *base ? std::string(base) + "/refrakt-dlss5-XXXXXX" : std::string(tmpl);
    std::vector<char> buf(t.begin(), t.end());
    buf.push_back(0);
    if (::mkdtemp(buf.data())) {
        testClient(buf.data());
        ::rmdir(buf.data());
    } else {
        std::fprintf(stderr, "mkdtemp failed\n");
        ++g_fail;
    }
    if (g_fail) std::fprintf(stderr, "%d check(s) failed\n", g_fail);
    else std::puts("dlss5 tests ok");
    return g_fail ? 1 : 0;
}
