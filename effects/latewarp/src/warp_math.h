// SPDX-License-Identifier: MIT-0
// Rotation-only reprojection (late warp) math. Pure, no Vulkan.
//
// Camera convention (OpenCV): x right, y down, z forward; pixel (0,0) is the
// top-left corner, pixel centres at +0.5. A camera rotation R (new camera axes
// expressed in the old camera frame) maps an output pixel p_new to the source
// pixel of the rendered frame by   p_old ~ K * R * K^-1 * p_new.
#pragma once

#include <array>

namespace refrakt::latewarp {

using Mat3 = std::array<double, 9>;  // row-major
using Vec3 = std::array<double, 3>;

Mat3 mul(const Mat3& a, const Mat3& b);
Vec3 mul(const Mat3& a, const Vec3& v);
Mat3 identity();
Mat3 rotY(double rad);  // yaw: positive = turn right
Mat3 rotX(double rad);  // right-handed about +x (with y down: positive = look up)

struct Intrinsics {
    double f = 1, cx = 0, cy = 0;  // square pixels
};
// fovDeg is horizontal unless `vertical`.
Intrinsics intrinsicsFromFov(double fovDeg, bool vertical, double width, double height);

struct WarpInput {
    double width = 1920, height = 1080;
    double fovDeg = 90;
    bool fovVertical = false;
    double yawDeg = 0;        // + = view turned right since the frame was rendered
    double pitchDownDeg = 0;  // + = view turned down
    double overscan = 1.0;    // >= 1: zoom around the centre to hide exposed edges
};

// Homography output pixel -> source pixel (homogeneous, divide by z).
Mat3 lateWarpHomography(const WarpInput& in);

// Mouse counts -> view angles.
struct MouseCalib {
    double sens = 1.0;              // in-game sensitivity
    double yawDegPerCount = 0.022;  // m_yaw-like (Source/Quake: 0.022)
    double pitchDegPerCount = 0.022;
    bool invertY = false;
    double maxDeg = 10;  // clamp per frame (|yaw|, |pitch|)
};
void countsToAngles(const MouseCalib& c, double dx, double dy, double* yawDeg, double* pitchDownDeg);

}  // namespace refrakt::latewarp
