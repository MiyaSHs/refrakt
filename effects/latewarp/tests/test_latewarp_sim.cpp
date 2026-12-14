// SPDX-License-Identifier: MIT-0
// late_warp against a synthetic game (no GPU): a camera that turns with
// scripted 1 kHz mouse counts, rendered by a "game" at its own frame rate and
// latency, composited at 60 Hz, with the low-res luma the GPU pass would read
// back (5 frames late). Compares, per composited frame, the warp each method
// applies with the warp that would be exact (the turn between the input the
// shown game frame used and the input at composite time), in 4K pixels.
//
//   old:  counts of the last present interval * 0.022 deg/count (the pre-fix
//         behaviour, 2026-12-10), no gating
//   new:  LateWarpController (auto gain + latency, image-confirmed gating)
//
// Prints a table (meson test -v) and checks the new method beats the old one.
#include "calibration.h"
#include "motion_history.h"
#include "warp_math.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <memory>
#include <random>
#include <vector>

using namespace refrakt::latewarp;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) {                                                                      \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                                    \
        }                                                                                \
    } while (0)

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kW = 3840, kH = 2160;           // display
constexpr double kFovV = 70;                     // true vertical FOV (Roblox default)
const double kF = (kH / 2) / std::tan(kFovV * kPi / 360);  // true focal length, px
constexpr int kLW = 192, kLH = 108;              // luma readback size
constexpr int64_t kMs = 1'000'000;

// Smooth procedural texture (sum of sinusoids, wavelengths 5..60 luma px).
struct Texture {
    struct Wave {
        double fx, fy, ph, a;
    };
    std::vector<Wave> w;
    explicit Texture(uint32_t seed)
    {
        std::mt19937 r(seed);
        std::uniform_real_distribution<double> u(0, 1);
        for (int i = 0; i < 40; ++i) {
            const double lam = 5 + 55 * u(r), ang = 2 * kPi * u(r);
            w.push_back({std::cos(ang) * 2 * kPi / lam, std::sin(ang) * 2 * kPi / lam, 2 * kPi * u(r),
                         0.5 + u(r)});
        }
    }
    double at(double x, double y) const
    {
        double s = 0;
        for (const auto& v : w) s += v.a * std::sin(v.fx * x + v.fy * y + v.ph);
        return 0.5 + 0.03 * s;
    }
    // out[y*w+x] = at(x + ox, y + oy), separably (sin(a+b) = sin a cos b + cos a sin b).
    void render(double ox, double oy, int w, int h, float* out) const
    {
        std::vector<double> acc(size_t(w) * h, 0.0), sx(w), cx(w), sy(h), cy(h);
        for (const auto& v : this->w) {
            for (int x = 0; x < w; ++x) {
                sx[x] = std::sin(v.fx * (x + ox) + v.ph);
                cx[x] = std::cos(v.fx * (x + ox) + v.ph);
            }
            for (int y = 0; y < h; ++y) {
                sy[y] = v.a * std::sin(v.fy * (y + oy));
                cy[y] = v.a * std::cos(v.fy * (y + oy));
            }
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) acc[size_t(y) * w + x] += sx[x] * cy[y] + cx[x] * sy[y];
        }
        for (size_t i = 0; i < acc.size(); ++i) out[i] = float(0.5 + 0.03 * acc[i]);
    }
};

struct Scenario {
    const char* name;
    double gameFps;
    double renderMs;     // game: input sample -> frame ready for the compositor
    double degPerCount;  // true game mapping
    bool cursorFree;     // camera ignores the mouse (Roblox without right-drag)
    double seconds;
};

struct Result {
    double errNone = 0, errOld = 0, errNew = 0;  // mean |error| px over moving frames
    int frames = 0, warpedNew = 0, warpedOld = 0, warpedEarly = 0;  // early: first half
    double latencyMs = 0, gain = 0, trueLatMs = 0;
    bool calibrated = false;
};

// Mouse script: piecewise smooth velocities, a few pauses (counts/s).
struct MouseScript {
    std::mt19937 r;
    double vx = 0, vy = 0, tx = 0, ty = 0;
    int64_t next = 0;
    double ax = 0, ay = 0;
    explicit MouseScript(uint32_t seed) : r(seed) {}
    void step(int64_t t, int32_t* dx, int32_t* dy)
    {
        if (t >= next) {
            std::uniform_real_distribution<double> u(0, 1);
            const bool pause = u(r) < 0.2;
            tx = pause ? 0 : (u(r) < 0.5 ? -1 : 1) * (400 + 3600 * u(r));
            ty = pause ? 0 : (u(r) - 0.5) * 1200;
            next = t + int64_t((150 + 500 * u(r)) * kMs);
        }
        vx += (tx - vx) * 0.02;  // ~50 ms smoothing at 1 kHz
        vy += (ty - vy) * 0.02;
        ax += vx / 1000;
        ay += vy / 1000;
        *dx = int32_t(ax);
        *dy = int32_t(ay);
        ax -= *dx;
        ay -= *dy;
    }
};

Result run(const Scenario& sc, uint32_t seed, LateWarpController* ctl, MotionHistory* hist, int64_t* clock,
           std::vector<int64_t>* cumX, std::vector<int64_t>* cumY)
{
    static const Texture tex(1234);
    Result res;
    MouseScript ms(seed);
    const double fLow = kF * kLW / kW;
    const double fGuess = (kW / 2) / std::tan(45 * kPi / 180);  // old default: 90 deg horizontal
    const double presentMs = 1000.0 / 60;
    std::mt19937 noise(seed + 7);
    std::normal_distribution<double> nd(0, 0.004);
    struct Pending {
        uint64_t idx;
        std::vector<float> luma;
    };
    std::deque<Pending> pend;
    // Truth helpers on the cumulative per-ms record.
    auto cumAt = [&](int64_t t, bool y) {
        const int64_t i = std::clamp<int64_t>(t / kMs, 0, int64_t(cumX->size()) - 1);
        return double(y ? (*cumY)[i] : (*cumX)[i]);
    };
    const int64_t t0 = *clock;
    const int64_t tEnd = t0 + int64_t(sc.seconds * 1000) * kMs;
    const int64_t evalFrom = t0 + int64_t(sc.seconds * 1000 * 0.5) * kMs;
    double nextComposite = double(t0 + 3 * kMs);
    uint64_t idx = 0;
    static uint64_t gIdx = 0;
    std::vector<float> lumaBuf(kLW * kLH);
    int64_t lastFrameNo = INT64_MIN;
    std::vector<float> lastLuma;
    for (int64_t t = t0; t < tEnd; t += kMs) {
        int32_t dx, dy;
        ms.step(t, &dx, &dy);
        if (dx || dy) hist->push(t, dx, dy);
        cumX->push_back(cumX->back() + dx);
        cumY->push_back(cumY->back() + dy);
        if (double(t) < nextComposite) continue;
        nextComposite += presentMs * kMs;
        // Game frame shown: the latest whose render finished by t.
        const double gamePeriod = 1000.0 / sc.gameFps;
        const int64_t frameNo = int64_t(std::floor((double(t - t0) / kMs - sc.renderMs) / gamePeriod));
        const int64_t sampleT = t0 + int64_t(frameNo * gamePeriod * kMs);
        const double g = sc.cursorFree ? 0.0 : sc.degPerCount;
        const double yawC = g * cumAt(sampleT, false), pitC = g * cumAt(sampleT, true);
        const double yawNow = g * cumAt(t, false), pitNow = g * cumAt(t, true);
        // Luma of the shown frame.
        if (frameNo != lastFrameNo) {
            // Panorama: the image slides by f * angle (small per-frame steps).
            const double ox = fLow * yawC * kPi / 180, oy = fLow * pitC * kPi / 180;
            tex.render(ox, oy, kLW, kLH, lumaBuf.data());
            for (int y = 0; y < kLH; ++y)
                for (int x = 0; x < kLW; ++x) {
                    float& v = lumaBuf[size_t(y) * kLW + x];
                    v += float(nd(noise));
                    if (x > 150 && y > 85) v = 0.9f;  // static HUD box
                }
            lastLuma = lumaBuf;
            lastFrameNo = frameNo;
        }
        const uint64_t id = gIdx++;
        ++idx;
        ctl->beginFrame(id, t, 0, 0);
        pend.push_back({id, lastLuma});
        while (!pend.empty() && pend.front().idx + 5 <= id) {
            ctl->addLuma(pend.front().idx, pend.front().luma.data(), kLW, kLH);
            pend.pop_front();
        }
        const WarpDecision d = ctl->decide(t, kW, kH, presentMs / 1000);
        // Old: present interval window, 0.022 deg/count, 90 deg horizontal guess, 10 deg clamp.
        MouseCalib mc;
        double oyaw, opit;
        countsToAngles(mc, cumAt(t, false) - cumAt(t - int64_t(presentMs * kMs), false),
                       cumAt(t, true) - cumAt(t - int64_t(presentMs * kMs), true), &oyaw, &opit);
        if (t < evalFrom) {
            res.warpedEarly += d.warp;
            continue;
        }
        // Needed content shift (px) vs applied.
        const double needX = kF * std::tan((yawNow - yawC) * kPi / 180), needY = kF * std::tan((pitNow - pitC) * kPi / 180);
        const double oldX = fGuess * std::tan(oyaw * kPi / 180), oldY = fGuess * std::tan(opit * kPi / 180);
        const double newX = d.warp ? fGuess * std::tan(d.yawDeg * kPi / 180) : 0;
        const double newY = d.warp ? fGuess * std::tan(d.pitchDownDeg * kPi / 180) : 0;
        res.errNone += std::hypot(needX, needY);
        res.errOld += std::hypot(oldX - needX, oldY - needY);
        res.errNew += std::hypot(newX - needX, newY - needY);
        res.trueLatMs += double(t - sampleT) / kMs;
        res.warpedNew += d.warp;
        res.warpedOld += oyaw != 0 || opit != 0;
        ++res.frames;
    }
    *clock = tEnd;
    if (res.frames) {
        res.errNone /= res.frames;
        res.errOld /= res.frames;
        res.errNew /= res.frames;
        res.trueLatMs /= res.frames;
    }
    res.calibrated = ctl->calib().calibrated();
    res.latencyMs = ctl->calib().latencyMs();
    res.gain = ctl->calib().gainX();
    if (std::getenv("LW_DEBUG"))
        std::fprintf(stderr, "  dbg: r2 %.3f n %d gx %.6f gy %.6f (true %.6f) measured %llu identical %llu rejected %llu locked %d\n",
                     ctl->calib().r2(), ctl->calib().samples(), ctl->calib().gainX(), ctl->calib().gainY(),
                     -kF * sc.degPerCount * kPi / 180 / kW, (unsigned long long)ctl->measured,
                     (unsigned long long)ctl->identical, (unsigned long long)ctl->rejected, int(ctl->locked()));
    return res;
}

void print(const Scenario& sc, const Result& r)
{
    const double truthMs = r.trueLatMs;
    std::printf("%-34s | none %5.1f | old %5.1f | new %5.1f px | new/old %5.1f%% | warped old %3d new %3d of %3d"
                " | L %3.0f ms (true mean %.1f) %s\n",
                sc.name, r.errNone, r.errOld, r.errNew, r.errOld > 0 ? 100 * r.errNew / r.errOld : 0, r.warpedOld,
                r.warpedNew, r.frames, r.latencyMs, truthMs, r.calibrated ? "calibrated" : "NOT calibrated");
}

}  // namespace

int main()
{
    std::printf("late_warp synthetic test: mean |warp error| at 3840x2160 (px), second half of each run\n");
    const Scenario scs[] = {
        {"240fps game, 6ms render, 0.022d/c", 240, 6, 0.022, false, 8},
        {"240fps game, 6ms render, 0.008d/c", 240, 6, 0.008, false, 8},
        {"60fps game, 15ms render, 0.022d/c", 60, 15, 0.022, false, 8},
        {"144fps game, 10ms render, 0.05d/c", 144, 10, 0.05, false, 8},
    };
    for (const auto& sc : scs) {
        auto h = std::make_unique<MotionHistory>();
        auto ctl = std::make_unique<LateWarpController>(h.get());
        int64_t clock = 1000 * kMs;
        std::vector<int64_t> cx(1000, 0), cy(1000, 0);  // index = ms
        const Result r = run(sc, 42, ctl.get(), h.get(), &clock, &cx, &cy);
        print(sc, r);
        CHECK(r.calibrated);
        CHECK(r.errNew < 0.6 * r.errNone);  // the warp helps
        // and beats the old one (or is within 10% of perfect where the old guess
        // happened to match: 60 fps game, scale and window both right by chance)
        CHECK(r.errNew < std::max(r.errOld, 0.1 * r.errNone));
    }

    // Game below the display rate (repeated frames): known limit, printed only.
    {
        auto h = std::make_unique<MotionHistory>();
        auto ctl = std::make_unique<LateWarpController>(h.get());
        int64_t clock = 1000 * kMs;
        std::vector<int64_t> cx(1000, 0), cy(1000, 0);
        Scenario sc{"45fps game, 15ms render (limit)", 45, 15, 0.022, false, 8};
        const Result r = run(sc, 43, ctl.get(), h.get(), &clock, &cx, &cy);
        print(sc, r);
        CHECK(r.errNew < r.errNone);
    }

    // Free cursor after a locked phase (e.g. shift lock turned off with the
    // keyboard, which the gate cannot see): how fast does the warp stop?
    {
        auto h = std::make_unique<MotionHistory>();
        auto ctl = std::make_unique<LateWarpController>(h.get());
        int64_t clock = 1000 * kMs;
        std::vector<int64_t> cx(1000, 0), cy(1000, 0);
        Scenario locked{"locked 6 s", 240, 6, 0.022, false, 6};
        const Result a = run(locked, 7, ctl.get(), h.get(), &clock, &cx, &cy);
        CHECK(a.calibrated && ctl->locked());
        Scenario freeC{"then free cursor (keyboard toggle)", 240, 6, 0.022, true, 4};
        const Result b = run(freeC, 8, ctl.get(), h.get(), &clock, &cx, &cy);
        print(freeC, b);
        std::printf("  free cursor after lock: new warped %d frames in the first 2 s (gate delay), old %d\n",
                    b.warpedEarly, 120);
        CHECK(b.warpedEarly <= 12);
        CHECK(!ctl->locked());
        CHECK(b.warpedNew == 0);  // second half of the free phase: never warps
        CHECK(b.warpedOld > b.frames / 2);
        // With a right-button change the gate drops at once.
        ctl->beginFrame(999999, clock, 0x2, 0);
        CHECK(!ctl->locked());
    }

    // Cursor free from the start (Roblox menu / third person without right-drag).
    {
        auto h = std::make_unique<MotionHistory>();
        auto ctl = std::make_unique<LateWarpController>(h.get());
        int64_t clock = 1000 * kMs;
        std::vector<int64_t> cx(1000, 0), cy(1000, 0);
        Scenario freeC{"free cursor only", 240, 6, 0.022, true, 6};
        const Result b = run(freeC, 9, ctl.get(), h.get(), &clock, &cx, &cy);
        print(freeC, b);
        CHECK(!b.calibrated && b.warpedNew == 0);
    }

    // Shift estimator: known sub-pixel shift of the texture.
    {
        std::vector<float> a(kLW * kLH), b(kLW * kLH);
        const Texture t(99);
        for (double sx : {0.0, 0.37, -3.6, 12.25, -30.5})
            for (double sy : {0.0, -0.8, 6.4}) {
                for (int y = 0; y < kLH; ++y)
                    for (int x = 0; x < kLW; ++x) {
                        a[size_t(y) * kLW + x] = float(t.at(x, y));
                        b[size_t(y) * kLW + x] = float(t.at(x - sx, y - sy));
                    }
                const Shift s = estimateShift(a.data(), b.data(), kLW, kLH, kLW / 5);
                if (sx == 0 && sy == 0) {
                    CHECK(s.identical);
                    continue;
                }
                CHECK(s.ok);
                CHECK(std::fabs(s.dx - sx) < 0.15 && std::fabs(s.dy - sy) < 0.15);
                if (!(std::fabs(s.dx - sx) < 0.15 && std::fabs(s.dy - sy) < 0.15))
                    std::fprintf(stderr, "shift %.2f,%.2f -> %.2f,%.2f conf %.2f\n", sx, sy, s.dx, s.dy, s.conf);
            }
    }

    if (g_fail) {
        std::fprintf(stderr, "latewarp sim: %d failures\n", g_fail);
        return 1;
    }
    std::printf("latewarp sim: ok\n");
    return 0;
}
