// SPDX-License-Identifier: MIT-0
#include "warp_math.h"

#include <algorithm>
#include <cmath>

namespace refrakt::latewarp {

namespace {
constexpr double kPi = 3.14159265358979323846;
double rad(double deg) { return deg * kPi / 180.0; }
}  // namespace

Mat3 mul(const Mat3& a, const Mat3& b)
{
    Mat3 r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
    return r;
}

Vec3 mul(const Mat3& a, const Vec3& v)
{
    return {a[0] * v[0] + a[1] * v[1] + a[2] * v[2], a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
            a[6] * v[0] + a[7] * v[1] + a[8] * v[2]};
}

Mat3 identity() { return {1, 0, 0, 0, 1, 0, 0, 0, 1}; }

Mat3 rotY(double t)
{
    const double c = std::cos(t), s = std::sin(t);
    return {c, 0, s, 0, 1, 0, -s, 0, c};
}

Mat3 rotX(double t)
{
    const double c = std::cos(t), s = std::sin(t);
    return {1, 0, 0, 0, c, -s, 0, s, c};
}

Intrinsics intrinsicsFromFov(double fovDeg, bool vertical, double width, double height)
{
    fovDeg = std::clamp(fovDeg, 1.0, 179.0);
    Intrinsics k;
    k.cx = width * 0.5;
    k.cy = height * 0.5;
    const double half = (vertical ? height : width) * 0.5;
    k.f = half / std::tan(rad(fovDeg) * 0.5);
    return k;
}

Mat3 lateWarpHomography(const WarpInput& in)
{
    const Intrinsics k = intrinsicsFromFov(in.fovDeg, in.fovVertical, in.width, in.height);
    const Mat3 K = {k.f, 0, k.cx, 0, k.f, k.cy, 0, 0, 1};
    const Mat3 Kinv = {1 / k.f, 0, -k.cx / k.f, 0, 1 / k.f, -k.cy / k.f, 0, 0, 1};
    // FPS camera: yaw about the vertical axis, then pitch about the local x axis.
    // rotX(-a) with y down looks down by a.
    const Mat3 R = mul(rotY(rad(in.yawDeg)), rotX(-rad(in.pitchDownDeg)));
    const double z = std::max(1.0, in.overscan);
    // S: output pixel -> zoomed output pixel (around the centre).
    const Mat3 S = {1 / z, 0, k.cx * (1 - 1 / z), 0, 1 / z, k.cy * (1 - 1 / z), 0, 0, 1};
    return mul(mul(mul(K, R), Kinv), S);
}

void countsToAngles(const MouseCalib& c, double dx, double dy, double* yawDeg, double* pitchDownDeg)
{
    double y = dx * c.sens * c.yawDegPerCount;
    double p = dy * c.sens * c.pitchDegPerCount * (c.invertY ? -1.0 : 1.0);
    const double m = std::max(0.0, c.maxDeg);
    *yawDeg = std::clamp(y, -m, m);
    *pitchDownDeg = std::clamp(p, -m, m);
}

}  // namespace refrakt::latewarp
