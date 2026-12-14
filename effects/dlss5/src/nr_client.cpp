// SPDX-License-Identifier: MIT-0
#include "nr_client.h"

#include "nr_wire.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#include <thread>

namespace refrakt::dlss5 {

using namespace wire;

static_assert(std::atomic_ref<uint32_t>::required_alignment <= 4);

// Client heartbeat value of this process's last exchange, shared by every
// NrClient in the process (one per swapchain), so only a foreign client counts
// as "another client".
static std::atomic<uint32_t> g_ourClientHb{0};
static std::atomic<bool> g_haveClientHb{false};

static uint64_t monoMs()
{
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000u + uint64_t(ts.tv_nsec) / 1000000u;
}

static uint32_t fbits(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

uint32_t NrClient::ld(size_t o) const
{
    return std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(base_ + o)).load();
}
void NrClient::st(size_t o, uint32_t v)
{
    std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(base_ + o)).store(v);
}
uint32_t NrClient::add(size_t o, uint32_t v)
{
    return std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t*>(base_ + o)).fetch_add(v) + v;
}

bool NrClient::attach(const std::string& path, std::string* why)
{
    detach();
    auto fail = [why](const char* m) {
        if (why) *why = m;
        return false;
    };
    const int fd = ::open(path.c_str(), O_RDWR | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return fail("no helper channel (dlssnr-helper not started)");
    struct stat sb{};
    if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_uid != ::getuid()) {
        ::close(fd);
        return fail("helper channel is not a regular file owned by this user");
    }
    if (size_t(sb.st_size) < kMinFileBytes) {
        ::close(fd);
        return fail("helper channel too small (helper never ran on it)");
    }
    void* m = ::mmap(nullptr, kMinFileBytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) return fail("mmap of the helper channel failed");
    base_ = static_cast<uint8_t*>(m);
    size_ = kMinFileBytes;
    if (ld(off::magic) != kMagic || ld(off::version) != kVersion) {
        const bool magicOk = ld(off::magic) == kMagic;
        detach();
        return fail(magicOk ? "helper channel has an unsupported protocol version (want 19)"
                            : "helper channel not initialised");
    }
    haveLast_ = false;
    primed_ = false;
    return true;
}

void NrClient::detach()
{
    if (base_) ::munmap(base_, size_);
    base_ = nullptr;
    size_ = 0;
}

uint32_t NrClient::helperState() const { return base_ ? ld(off::helperState) : kStateStopped; }

std::string NrClient::helperReason() const
{
    if (!base_) return {};
    char buf[off::helperReasonBytes];
    std::memcpy(buf, base_ + off::helperReason, sizeof buf);
    buf[sizeof buf - 1] = 0;
    return buf;
}

bool NrClient::helperAlive(uint64_t now, uint64_t staleMs)
{
    if (!base_ || ld(off::magic) != kMagic || ld(off::version) != kVersion) return false;
    if (helperState() != kStateRunning) return false;
    const uint32_t hb = ld(off::heartbeat), resp = ld(off::seqResp);
    if (!primed_ || hb != lastHb_ || resp != lastResp_) {
        lastHb_ = hb;
        lastResp_ = resp;
        lastMoveMs_ = now;
        primed_ = true;
    }
    return now - lastMoveMs_ <= staleMs;
}

bool NrClient::otherClientActive() const
{
    return base_ && g_haveClientHb.load() && ld(off::layerHeartbeat) != g_ourClientHb.load();
}

void NrClient::applySettings(const ModelSettings& s)
{
    if (!base_) return;
    ModelSettings cur;  // what the header holds now (the user's helper GUI may have changed it)
    cur.style = ld(off::style);
    cur.passes = ld(off::passes);
    auto bf = [this](size_t o) {
        float f;
        const uint32_t u = ld(o);
        std::memcpy(&f, &u, 4);
        return f;
    };
    cur.intensity = bf(off::intensity);
    cur.tone = bf(off::localTone);
    cur.structure = bf(off::localStructure);
    cur.skin = bf(off::skinStructure);
    cur.sharpness = bf(off::sharpness);
    cur.motion = ld(off::mvecEnabled);
    cur.motionQuality = ld(off::mvecQuality);
    const bool latchedChange = !cur.sameLatched(s) || ld(off::preset) != 0 || ld(off::autoMask) != 1;

    st(off::enabled, 1);
    st(off::passes, s.passes);
    st(off::preset, 0);
    st(off::style, s.style);
    st(off::autoMask, 1);
    st(off::intensity, fbits(s.intensity));
    st(off::localTone, fbits(s.tone));
    st(off::localStructure, fbits(s.structure));
    st(off::skinStructure, fbits(s.skin));
    st(off::sharpness, fbits(s.sharpness));
    st(off::mvecEnabled, s.motion);
    st(off::mvecQuality, s.motionQuality);
    st(off::stabilize, 0);  // the helper's stabilizer/denoiser stays off (it caused bloom)
    add(off::controlSeq, 1);
    if (latchedChange) add(off::tuningSeq, 1);
    last_ = s;
    haveLast_ = true;
}

void NrClient::announce(bool on, uint32_t w, uint32_t h)
{
    if (!base_) return;
    st(off::layerAttached, on ? 1 : 0);
    if (on) {
        st(off::layerWidth, w);
        st(off::layerHeight, h);
        char name[off::gameNameBytes] = {};
        std::strncpy(name, "refrakt dlss5", sizeof name - 1);
        std::memcpy(base_ + off::gameName, name, sizeof name);
        add(off::gameNameSeq, 1);
    }
}

NrClient::Result NrClient::exchange(const uint8_t* proxy, uint32_t w, uint32_t h, uint8_t* answer,
                                    int timeoutMs, const std::atomic<bool>& stop,
                                    const std::function<void()>& idle)
{
    if (!base_) return Result::Gone;
    if (!w || !h || w > kMaxW || h > kMaxH) return Result::Failed;
    if (ld(off::magic) != kMagic || ld(off::version) != kVersion) return Result::Gone;
    const size_t bytes = size_t(w) * h * 4;

    // SDR proxy over the shared memory (no HDR float proxy, no dma-buf, no
    // pipelined motion requests).
    st(off::hdrActive, 0);
    st(off::hdrEncode, 0);
    st(off::layerProxySeq, 0);
    st(off::layerAnswerSeq, 0);
    st(off::wantMotion, 0);
    st(off::pipeline, 0);
    st(off::format, 1);
    st(off::width, w);
    st(off::height, h);
    std::memcpy(base_ + kProxyOffset, proxy, bytes);
    g_ourClientHb.store(add(off::layerHeartbeat, 1));
    g_haveClientHb.store(true);
    add(off::layerFramesLo, 1);
    std::atomic_thread_fence(std::memory_order_release);
    const uint32_t req = add(off::seqReq, 1);

    const uint64_t t0 = monoMs();
    uint64_t lastIdle = t0;
    for (uint32_t spin = 0;; ++spin) {
        const uint32_t resp = ld(off::seqResp);
        if (int32_t(resp - req) >= 0) break;
        if (stop.load(std::memory_order_relaxed)) return Result::Stopped;
        if (ld(off::magic) != kMagic) return Result::Gone;
        if (spin > 64) {
            const uint64_t now = monoMs();
            if (now - t0 > uint64_t(timeoutMs)) return Result::Timeout;
            if (idle && now - lastIdle >= 250) {
                lastIdle = now;
                idle();
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    if (ld(off::seqOk) != req || ld(off::answeredW) != w || ld(off::answeredH) != h)
        return Result::Failed;
    std::memcpy(answer, base_ + kAnswerOffset, bytes);
    return Result::Ok;
}

}  // namespace refrakt::dlss5
