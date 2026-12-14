// SPDX-License-Identifier: MIT-0
#include "input_evdev.h"
#include "mouse_evdev.h"

#include <refrakt/log.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <linux/input.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

namespace refrakt::latewarp {
int64_t monotonicNs()
{
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return int64_t(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}
}  // namespace refrakt::latewarp

namespace refrakt::input {

using latewarp::monotonicNs;

namespace {

constexpr size_t kBits = sizeof(unsigned long) * 8;
bool testBit(const unsigned long* a, unsigned bit) { return (a[bit / kBits] >> (bit % kBits)) & 1ul; }

struct Dev {
    int fd = -1;
    dev_t rdev = 0;
    int id = 0;
    bool mouse = false;
    std::string path, name;
    int32_t dx = 0, dy = 0;  // pending until SYN_REPORT
};

class Reader {
public:
    latewarp::MotionHistory hist;
    std::atomic<int> mice{0}, keyboards{0};
    std::atomic<int> keysWanted{0};
    std::atomic<uint64_t> cfgGen{0};
    std::atomic<int64_t> wheel{0};
    std::atomic<uint32_t> buttons{0};
    std::atomic<uint64_t> keys[4] = {};
    std::mutex cfgMtx;
    Config cfg;

    void start()
    {
        stop_ = false;
        th_ = std::thread([this] { run(); });
    }
    void stop()
    {
        stop_ = true;
        if (th_.joinable()) th_.join();
    }
    bool running() const { return th_.joinable(); }

private:
    static void caps(int fd, bool* mouse, bool* keyboard)
    {
        unsigned long ev[(EV_MAX + kBits) / kBits] = {};
        unsigned long rel[(REL_MAX + kBits) / kBits] = {};
        unsigned long key[(KEY_MAX + kBits) / kBits] = {};
        *mouse = *keyboard = false;
        if (ioctl(fd, EVIOCGBIT(0, sizeof ev), ev) < 0) return;
        if (testBit(ev, EV_REL) && ioctl(fd, EVIOCGBIT(EV_REL, sizeof rel), rel) >= 0)
            *mouse = testBit(rel, REL_X) && testBit(rel, REL_Y);
        if (!*mouse && testBit(ev, EV_KEY) && ioctl(fd, EVIOCGBIT(EV_KEY, sizeof key), key) >= 0)
            *keyboard = testBit(key, KEY_A) && testBit(key, KEY_SPACE);
    }

    void closeDev(Dev& d)
    {
        if (d.fd >= 0) close(d.fd);
        d.fd = -1;
        if (d.mouse) picker_.forget(d.id);
    }

    void clearKeys()
    {
        for (auto& k : keys) k.store(0, std::memory_order_relaxed);
    }

    void scan(std::vector<Dev>& devs, const MouseFilter& filter, bool wantKeys)
    {
        // Drop keyboards that are no longer wanted.
        if (!wantKeys) {
            bool had = false;
            for (auto& d : devs)
                if (!d.mouse && d.fd >= 0) {
                    closeDev(d);
                    had = true;
                }
            if (had) clearKeys();
        }
        std::erase_if(devs, [](const Dev& d) { return d.fd < 0; });
        DIR* dir = opendir("/dev/input");
        if (!dir) return;
        int denied = 0;
        while (dirent* e = readdir(dir)) {
            if (std::strncmp(e->d_name, "event", 5) != 0) continue;
            std::string p = std::string("/dev/input/") + e->d_name;
            struct stat st;
            if (stat(p.c_str(), &st) != 0) continue;
            bool have = false;
            for (auto& v : devs) have |= v.rdev == st.st_rdev;
            if (have) continue;
            int fd = open(p.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if (fd < 0) {
                if (errno == EACCES || errno == EPERM) ++denied;
                continue;
            }
            bool mouse, kbd;
            caps(fd, &mouse, &kbd);
            char name[128] = {};
            ioctl(fd, EVIOCGNAME(sizeof name - 1), name);
            if ((mouse && !filter.admits(name)) || (!mouse && !(kbd && wantKeys))) {
                close(fd);
                continue;
            }
            int clk = CLOCK_MONOTONIC;
            ioctl(fd, EVIOCSCLOCKID, &clk);
            devs.push_back({fd, st.st_rdev, nextId_++, mouse, p, name});
            if (mouse) log(Level::Info, "input: reading mouse %s (%s)", p.c_str(), name);
            else log(Level::Info, "input: reading keyboard %s (%s) for .fx key uniforms", p.c_str(), name);
        }
        closedir(dir);
        int m = 0, k = 0;
        for (auto& d : devs) (d.mouse ? m : k)++;
        if (!m && denied && !warnedAccess_) {
            warnedAccess_ = true;
            log(Level::Warn,
                "input: no read access to /dev/input/event* (%d denied); add the user to the "
                "'input' group (usermod -aG input <user>, then log in again)", denied);
        }
        if (!m && !denied && filter.mode == MouseFilter::Names && !warnedFilter_) {
            warnedFilter_ = true;
            log(Level::Warn, "input: no mouse matches [input] mouse filter");
        }
        mice = m;
        keyboards = k;
    }

    void runFake(const char* spec)
    {
        double vx = 0, vy = 0;
        std::sscanf(spec, "%lf,%lf", &vx, &vy);
        log(Level::Info, "input: synthetic mouse %.1f,%.1f counts/s", vx, vy);
        mice = 1;
        double ax = 0, ay = 0;
        while (!stop_) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            ax += vx / 1000.0;
            ay += vy / 1000.0;
            const int32_t ix = int32_t(ax), iy = int32_t(ay);
            ax -= ix;
            ay -= iy;
            hist.push(monotonicNs(), ix, iy);
        }
    }

    void handle(Dev& d, const input_event& e, const MouseFilter& filter)
    {
        if (e.type == EV_REL) {
            if (e.code == REL_X) d.dx += e.value;
            else if (e.code == REL_Y) d.dy += e.value;
            else if (e.code == REL_WHEEL) wheel.fetch_add(e.value, std::memory_order_relaxed);
        } else if (e.type == EV_KEY) {
            if (d.mouse) {
                const int b = linuxButtonToFx(e.code);
                if (b >= 0) {
                    if (e.value) buttons.fetch_or(1u << b, std::memory_order_relaxed);
                    else buttons.fetch_and(~(1u << b), std::memory_order_relaxed);
                }
            } else if (e.value != 2) {  // 2 = autorepeat
                const int vk = linuxKeyToVk(e.code);
                if (vk > 0 && vk < 256) {
                    const uint64_t bit = uint64_t(1) << (vk & 63);
                    if (e.value) keys[vk >> 6].fetch_or(bit, std::memory_order_relaxed);
                    else keys[vk >> 6].fetch_and(~bit, std::memory_order_relaxed);
                }
            }
        } else if (e.type == EV_SYN && e.code == SYN_REPORT && (d.dx || d.dy)) {
            const int64_t t = int64_t(e.input_event_sec) * 1'000'000'000 + int64_t(e.input_event_usec) * 1000;
            if (filter.mode != MouseFilter::Auto || picker_.report(d.id, t)) hist.push(t, d.dx, d.dy);
            d.dx = d.dy = 0;
        }
    }

    void run()
    {
        if (const char* f = std::getenv("REFRAKT_LATEWARP_FAKE"); f && *f) return runFake(f);
        std::vector<Dev> devs;
        std::vector<pollfd> pfds;
        auto lastScan = std::chrono::steady_clock::now() - std::chrono::hours(1);
        uint64_t seenGen = ~uint64_t(0);
        bool seenKeys = false;
        MouseFilter filter;
        input_event evs[64];
        while (!stop_) {
            auto now = std::chrono::steady_clock::now();
            const uint64_t gen = cfgGen.load();
            const bool wantKeys = keysWanted.load() > 0;
            if (gen != seenGen) {  // filter changed: re-open the mice
                seenGen = gen;
                {
                    std::lock_guard lk(cfgMtx);
                    filter = cfg.mouse;
                }
                for (auto& d : devs)
                    if (d.mouse) closeDev(d);
                buttons = 0;
                warnedFilter_ = false;
                lastScan = now - std::chrono::hours(1);
            }
            if (wantKeys != seenKeys) {
                seenKeys = wantKeys;
                lastScan = now - std::chrono::hours(1);
            }
            if (now - lastScan > std::chrono::seconds(3)) {  // hotplug
                lastScan = now;
                scan(devs, filter, wantKeys);
            }
            pfds.clear();
            for (auto& v : devs) pfds.push_back({v.fd, POLLIN, 0});
            if (pfds.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                continue;
            }
            if (poll(pfds.data(), pfds.size(), 250) <= 0) continue;
            bool drop = false;
            for (size_t i = 0; i < pfds.size(); ++i) {
                Dev& d = devs[i];
                if (pfds[i].revents & (POLLERR | POLLHUP | POLLNVAL)) {
                    closeDev(d);
                    drop = true;
                    continue;
                }
                if (!(pfds[i].revents & POLLIN)) continue;
                for (;;) {
                    ssize_t n = read(d.fd, evs, sizeof evs);
                    if (n <= 0) {
                        if (n < 0 && errno != EAGAIN && errno != EINTR) {
                            closeDev(d);
                            drop = true;
                        }
                        break;
                    }
                    for (size_t k = 0; k < size_t(n) / sizeof(input_event); ++k) handle(d, evs[k], filter);
                }
            }
            if (drop) {
                bool lostKbd = false;
                for (auto& d : devs) lostKbd |= d.fd < 0 && !d.mouse;
                std::erase_if(devs, [](const Dev& d) { return d.fd < 0; });
                if (lostKbd) clearKeys();
                int m = 0, k = 0;
                for (auto& d : devs) (d.mouse ? m : k)++;
                mice = m;
                keyboards = k;
            }
        }
        for (auto& v : devs) closeDev(v);
        clearKeys();
        buttons = 0;
        mice = keyboards = 0;
    }

    std::thread th_;
    std::atomic<bool> stop_{false};
    bool warnedAccess_ = false, warnedFilter_ = false;
    int nextId_ = 0;
    ActivityPicker picker_;
};

std::mutex g_mtx;
int g_refs = 0;
Reader* g_reader = nullptr;  // leaked on purpose: readers may outlive release() by a frame
Config g_pendingCfg;

Reader* reader()
{
    if (!g_reader) {
        g_reader = new Reader();
        g_reader->cfg = g_pendingCfg;
    }
    return g_reader;
}

}  // namespace

void configure(const Config& c)
{
    std::lock_guard lk(g_mtx);
    if (c.mouse == g_pendingCfg.mouse && g_reader) return;
    g_pendingCfg = c;
    Reader* r = reader();
    {
        std::lock_guard lk2(r->cfgMtx);
        r->cfg = c;
    }
    r->cfgGen.fetch_add(1);
}

latewarp::MotionHistory* acquire(bool keys)
{
    std::lock_guard lk(g_mtx);
    Reader* r = reader();
    if (keys) r->keysWanted.fetch_add(1);
    if (g_refs++ == 0) r->start();
    return &r->hist;
}

void release(bool keys)
{
    std::lock_guard lk(g_mtx);
    if (!g_reader || g_refs <= 0) return;
    if (keys) g_reader->keysWanted.fetch_sub(1);
    if (--g_refs == 0) g_reader->stop();
}

void snapshot(Snapshot& s)
{
    Reader* r;
    {
        std::lock_guard lk(g_mtx);
        r = g_reader;
    }
    s = {};
    if (!r) return;
    const auto l = r->hist.latest();
    s.relX = l.x;
    s.relY = l.y;
    s.wheel = r->wheel.load(std::memory_order_relaxed);
    s.buttons = r->buttons.load(std::memory_order_relaxed);
    for (int i = 0; i < 4; ++i) s.keys[i] = r->keys[i].load(std::memory_order_relaxed);
    // Generic modifier codes from the left/right ones (VK_SHIFT/CONTROL/MENU).
    auto down = [&](int vk) { return (s.keys[vk >> 6] >> (vk & 63)) & 1; };
    if (down(0xA0) || down(0xA1)) s.keys[0] |= uint64_t(1) << 0x10;
    if (down(0xA2) || down(0xA3)) s.keys[0] |= uint64_t(1) << 0x11;
    if (down(0xA4) || down(0xA5)) s.keys[0] |= uint64_t(1) << 0x12;
}

int deviceCount()
{
    std::lock_guard lk(g_mtx);
    return g_reader ? g_reader->mice.load() : 0;
}

int keyboardCount()
{
    std::lock_guard lk(g_mtx);
    return g_reader ? g_reader->keyboards.load() : 0;
}

}  // namespace refrakt::input
