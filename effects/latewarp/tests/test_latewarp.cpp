// SPDX-License-Identifier: MIT-0
// Unit tests: late-warp homography math + lock-free motion history.
#include "input_logic.h"
#include "motion_history.h"
#include "warp_math.h"

#include <cmath>
#include <cstdio>
#include <thread>

using namespace refrakt::latewarp;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)
static bool near(double a, double b, double eps = 1e-6) { return std::fabs(a - b) <= eps; }

static void project(const Mat3& H, double x, double y, double* ox, double* oy)
{
    Vec3 q = mul(H, Vec3{x, y, 1});
    *ox = q[0] / q[2];
    *oy = q[1] / q[2];
}

static void homography()
{
    WarpInput in;
    in.width = 1920;
    in.height = 1080;
    in.fovDeg = 90;
    // Identity.
    Mat3 H = lateWarpHomography(in);
    double x, y;
    project(H, 100, 200, &x, &y);
    CHECK(near(x, 100) && near(y, 200));

    // f for 90 deg hfov at 1920 = 960.
    Intrinsics k = intrinsicsFromFov(90, false, 1920, 1080);
    CHECK(near(k.f, 960, 1e-9));
    k = intrinsicsFromFov(90, true, 1920, 1080);
    CHECK(near(k.f, 540, 1e-9));

    // Turn right 10 deg: output centre samples f*tan(10deg) right of the old centre.
    in.yawDeg = 10;
    H = lateWarpHomography(in);
    project(H, 960, 540, &x, &y);
    CHECK(near(x, 960 + 960 * std::tan(10 * M_PI / 180)));
    CHECK(near(y, 540));
    // A point that was at +10 deg (old) appears at the centre: inverse check via
    // a point at the old centre now at -10 deg.
    project(H, 960 - 960 * std::tan(10 * M_PI / 180), 540, &x, &y);
    CHECK(near(x, 960, 1e-6) && near(y, 540, 1e-6));

    // Look down 5 deg: centre samples below.
    in.yawDeg = 0;
    in.pitchDownDeg = 5;
    H = lateWarpHomography(in);
    project(H, 960, 540, &x, &y);
    CHECK(near(x, 960) && near(y, 540 + 960 * std::tan(5 * M_PI / 180)));

    // Overscan only: zoom around the centre.
    in.pitchDownDeg = 0;
    in.overscan = 1.25;
    H = lateWarpHomography(in);
    project(H, 960, 540, &x, &y);
    CHECK(near(x, 960) && near(y, 540));
    project(H, 0, 0, &x, &y);
    CHECK(near(x, 960 - 960 / 1.25) && near(y, 540 - 540 / 1.25));

    // Pure rotation homographies compose: yaw a then yaw b == yaw a+b (no pitch).
    WarpInput a = in, b = in, ab = in;
    a.overscan = b.overscan = ab.overscan = 1;
    a.yawDeg = 3;
    b.yawDeg = 4;
    ab.yawDeg = 7;
    Mat3 Hab = mul(lateWarpHomography(a), lateWarpHomography(b));
    Mat3 H7 = lateWarpHomography(ab);
    for (int i = 0; i < 9; ++i) CHECK(near(Hab[i] / Hab[8], H7[i] / H7[8], 1e-9));

    // Mouse calibration.
    MouseCalib c;
    c.sens = 2;
    double yaw, pitch;
    countsToAngles(c, 100, -50, &yaw, &pitch);
    CHECK(near(yaw, 4.4) && near(pitch, -2.2));
    c.invertY = true;
    countsToAngles(c, 0, 10, &yaw, &pitch);
    CHECK(near(pitch, -0.44));
    c.maxDeg = 1;
    countsToAngles(c, 10000, 0, &yaw, &pitch);
    CHECK(near(yaw, 1));
}

static void history()
{
    static MotionHistory h;  // large: keep off the stack
    CHECK(h.latest().x == 0);
    CHECK(h.at(100).x == 0);
    h.push(1000, 5, 1);
    h.push(2000, 5, 1);
    h.push(3000, -2, 0);
    CHECK(h.latest().x == 8 && h.latest().y == 2);
    CHECK(h.at(2500).x == 10);
    CHECK(h.at(2000).x == 10);
    CHECK(h.at(999).x == 0);   // before the first sample: zero
    CHECK(h.at(5000).x == 8);
    // Wrap-around: old entries forgotten, lookups still monotone.
    for (int i = 0; i < 5000; ++i) h.push(4000 + i, 1, 0);
    CHECK(h.latest().x == 5008);
    CHECK(h.at(4000 + 4999).x == 5008);
    CHECK(h.at(4000 + 4000).x == 4009);
    CHECK(h.at(0).x <= h.at(4000 + 4500).x);

    // Concurrent reader sanity: values never go backwards / never torn.
    static MotionHistory c;
    std::thread w([] {
        for (int i = 1; i <= 200000; ++i) c.push(i, 1, 2);
    });
    int64_t last = 0;
    bool ok = true;
    for (int i = 0; i < 200000; ++i) {
        auto s = c.latest();
        if (s.y != 2 * s.x || s.x < last) ok = false;
        last = s.x;
    }
    w.join();
    CHECK(ok);
    CHECK(c.latest().x == 200000);
}

static void inputLogic()
{
    using namespace refrakt::input;
    auto f = MouseFilter::parse("  ");
    CHECK(f.mode == MouseFilter::Auto && f.admits("anything"));
    CHECK(MouseFilter::parse("ALL").mode == MouseFilter::All);
    f = MouseFilter::parse("Logitech G Pro, razer");
    CHECK(f.mode == MouseFilter::Names && f.names.size() == 2);
    CHECK(f.admits("Logitech G Pro Wireless"));
    CHECK(f.admits("Razer Viper Mini"));
    CHECK(!f.admits("ELAN Touchpad"));
    CHECK(MouseFilter::parse(" , ").mode == MouseFilter::Auto);

    // Auto picker: the first mover is selected; a jittery second device is ignored
    // while the first keeps moving; it takes over once the first is idle.
    ActivityPicker p;
    const int64_t ms = 1'000'000;
    CHECK(p.report(1, 0));
    for (int i = 1; i < 50; ++i) CHECK(p.report(1, i * ms));
    CHECK(!p.report(2, 50 * ms));
    CHECK(!p.report(2, 60 * ms));
    CHECK(p.selected() == 1);
    // device 1 idle for 400 ms, device 2 moves steadily -> switch
    bool switched = false;
    for (int i = 0; i < 10; ++i) switched |= p.report(2, (450 + i) * ms);
    CHECK(switched && p.selected() == 2);
    p.forget(2);
    CHECK(p.selected() == -1);
    CHECK(p.report(1, 1000 * ms));

    CHECK(linuxKeyToVk(30) == 'A');   // KEY_A
    CHECK(linuxKeyToVk(44) == 'Z');   // KEY_Z
    CHECK(linuxKeyToVk(11) == '0');   // KEY_0
    CHECK(linuxKeyToVk(2) == '1');    // KEY_1
    CHECK(linuxKeyToVk(57) == 0x20);  // space
    CHECK(linuxKeyToVk(59) == 0x70);  // F1
    CHECK(linuxKeyToVk(88) == 0x7B);  // F12
    CHECK(linuxKeyToVk(70) == 0x91);  // scroll lock
    CHECK(linuxKeyToVk(42) == 0xA0);  // left shift
    CHECK(linuxKeyToVk(103) == 0x26); // up
    CHECK(linuxKeyToVk(500) == 0);
    CHECK(linuxButtonToFx(0x110) == 0 && linuxButtonToFx(0x111) == 1 && linuxButtonToFx(0x112) == 2);
    CHECK(linuxButtonToFx(30) == -1);

    CursorEstimate c;
    c.update(100, 100, 1920, 1080);
    CHECK(near(c.x, 960) && near(c.y, 540));
    c.update(110, 95, 1920, 1080);
    CHECK(near(c.x, 970) && near(c.y, 535));
    c.update(100000, 100000, 1920, 1080);
    CHECK(near(c.x, 1919) && near(c.y, 1079));
}

int main()
{
    homography();
    history();
    inputLogic();
    if (g_fail) {
        std::fprintf(stderr, "latewarp: %d failures\n", g_fail);
        return 1;
    }
    std::printf("latewarp: ok\n");
    return 0;
}
