// SPDX-License-Identifier: MIT-0
// Camera uniforms: decomposition of a Source-style view-projection and the
// std140 packing effects read (refrakt_camera.glsl).
#include "check.h"

#include <refrakt/camera.h>

#include <cmath>
#include <cstddef>

using namespace refrakt;

namespace {

bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol * (1.0 + std::fabs(b)); }

// Source camera (z up): yaw/pitch in degrees, D3D projection (clip.w = view depth).
Mat4f sourceViewProj(const float eye[3], float yawDeg, float pitchDeg, float fovYDeg, float aspect, float n, float f,
                     bool reversed, float offX = 0.f)
{
    const double y = yawDeg * M_PI / 180, p = pitchDeg * M_PI / 180;
    const double F[3] = {std::cos(p) * std::cos(y), std::cos(p) * std::sin(y), -std::sin(p)};  // pitch down positive
    const double up[3] = {0, 0, 1};
    double R[3] = {F[1] * up[2] - F[2] * up[1], F[2] * up[0] - F[0] * up[2], F[0] * up[1] - F[1] * up[0]};  // F x up
    const double rl = std::sqrt(R[0] * R[0] + R[1] * R[1] + R[2] * R[2]);
    for (double& v : R) v /= rl;
    const double U[3] = {R[1] * F[2] - R[2] * F[1], R[2] * F[0] - R[0] * F[2], R[0] * F[1] - R[1] * F[0]};  // R x F
    Mat4f view{};
    for (int i = 0; i < 3; ++i) {
        view[0 * 4 + i] = float(R[i]);
        view[1 * 4 + i] = float(U[i]);
        view[2 * 4 + i] = float(F[i]);
    }
    view[3] = float(-(R[0] * eye[0] + R[1] * eye[1] + R[2] * eye[2]));
    view[7] = float(-(U[0] * eye[0] + U[1] * eye[1] + U[2] * eye[2]));
    view[11] = float(-(F[0] * eye[0] + F[1] * eye[1] + F[2] * eye[2]));
    view[15] = 1;
    const double sy = 1.0 / std::tan(fovYDeg * M_PI / 360), sx = sy / aspect;
    Mat4f proj{};
    proj[0] = float(sx);
    proj[2] = offX;  // off-centre (e.g. a jittered or asymmetric projection)
    proj[5] = float(sy);
    if (!reversed) {
        proj[10] = f / (f - n);
        proj[11] = -n * f / (f - n);
    } else {
        proj[10] = n / (n - f);
        proj[11] = n * f / (f - n);
    }
    proj[14] = 1;
    return mul4(proj, view);
}

void decomposition()
{
    const float eye[3] = {-1234.5f, 456.25f, 128.f};
    for (bool rev : {false, true})
        for (float off : {0.f, 0.01f}) {
            const Mat4f vp = sourceViewProj(eye, 126.f, -16.f, 74.f, 16.f / 9.f, 7.f, 28377.f, rev, off);
            const CameraDerived d = deriveCamera(vp);
            CHECK(d.ok);
            for (int i = 0; i < 3; ++i) CHECK(near(d.eye[i], eye[i], 1e-4));
            CHECK(near(d.nearZ, 7.0, 1e-3));
            CHECK(near(d.farZ, 28377.0, 1e-2));
            CHECK_EQ(d.reversedZ, rev);
            CHECK(near(d.fovY, 74.0 * M_PI / 180, 1e-4));
            // proj * view == vp
            const Mat4f pv = mul4(d.proj, d.view);
            for (int i = 0; i < 16; ++i) CHECK(std::fabs(pv[i] - vp[i]) < 1e-3f * (1.f + std::fabs(vp[i])));
            // the eye is at view origin, a point 100 units ahead at view depth 100
            const float* F = d.forward;
            const float pw[4] = {eye[0] + 100 * F[0], eye[1] + 100 * F[1], eye[2] + 100 * F[2], 1};
            float vz = 0, cw = 0;
            for (int k = 0; k < 4; ++k) vz += d.view[8 + k] * pw[k], cw += vp[12 + k] * pw[k];
            CHECK(near(vz, 100.0, 1e-4));
            CHECK(near(cw, 100.0, 1e-4));
            // inverse view-projection takes the NDC of that point back to world
            float c[4] = {0, 0, 0, 0};
            for (int r = 0; r < 4; ++r)
                for (int k = 0; k < 4; ++k) c[r] += vp[r * 4 + k] * pw[k];
            const float ndc[4] = {c[0] / c[3], c[1] / c[3], c[2] / c[3], 1};
            float w[4] = {0, 0, 0, 0};
            for (int r = 0; r < 4; ++r)
                for (int k = 0; k < 4; ++k) w[r] += d.invViewProj[r * 4 + k] * ndc[k];
            for (int i = 0; i < 3; ++i) CHECK(near(w[i] / w[3], pw[i], 1e-3));
        }
    // infinite far plane (standard Z: A = 1, B = -n)
    Mat4f vp = sourceViewProj(eye, 0, 0, 90, 1, 4, 1000, false);
    const CameraDerived base = deriveCamera(vp);
    Mat4f proj = base.proj;
    proj[10] = 1;
    proj[11] = -4;
    const CameraDerived inf = deriveCamera(mul4(proj, base.view));
    CHECK(inf.ok);
    CHECK(near(inf.nearZ, 4.0, 1e-4));
    CHECK_EQ(inf.farZ, 0.f);
    // uniformly scaled matrix (|forward| != 1): same camera
    for (float& v : vp) v *= 3.f;
    const CameraDerived sc = deriveCamera(vp);
    CHECK(sc.ok);
    for (int i = 0; i < 3; ++i) CHECK(near(sc.eye[i], eye[i], 1e-4));
    CHECK(near(sc.nearZ, 4.0, 1e-3));
    // not a camera
    Mat4f bad{};
    CHECK(!deriveCamera(bad).ok);
    bad[15] = 1;
    CHECK(!deriveCamera(bad).ok);
}

void packing()
{
    // std140 offsets as declared in refrakt_camera.glsl
    CHECK_EQ(offsetof(CameraUbo, viewProj), size_t(0));
    CHECK_EQ(offsetof(CameraUbo, invViewProj), size_t(64));
    CHECK_EQ(offsetof(CameraUbo, view), size_t(128));
    CHECK_EQ(offsetof(CameraUbo, invView), size_t(192));
    CHECK_EQ(offsetof(CameraUbo, proj), size_t(256));
    CHECK_EQ(offsetof(CameraUbo, invProj), size_t(320));
    CHECK_EQ(offsetof(CameraUbo, prevViewProj), size_t(384));
    CHECK_EQ(offsetof(CameraUbo, eye), size_t(448));
    CHECK_EQ(offsetof(CameraUbo, up), size_t(464));
    CHECK_EQ(offsetof(CameraUbo, forward), size_t(480));
    CHECK_EQ(offsetof(CameraUbo, nearFar), size_t(496));
    CHECK_EQ(offsetof(CameraUbo, depthDecode), size_t(512));
    CHECK_EQ(offsetof(CameraUbo, flags), size_t(528));
    CHECK_EQ(sizeof(CameraUbo), size_t(544));

    const float jit[2] = {0.25f, -0.125f};
    // unknown camera: flags 0, identity matrices, jitter + frame still there
    CameraUbo u = packCameraUbo(nullptr, 77, jit);
    CHECK_EQ(u.flags[0], 0u);
    CHECK_EQ(u.flags[1], 77u);
    CHECK_EQ(u.flags[3], kCameraUboVersion);
    CHECK_EQ(u.viewProj[0], 1.f);
    CHECK_EQ(u.viewProj[5], 1.f);
    CHECK_EQ(u.viewProj[1], 0.f);
    CHECK_EQ(u.depthDecode[2], 0.25f);
    CHECK_EQ(u.depthDecode[3], -0.125f);
    CameraInfo off;
    off.valid = false;
    off.viewProj = sourceViewProj(std::array<float, 3>{0, 0, 0}.data(), 0, 0, 90, 1, 4, 1000, false);
    CHECK_EQ(packCameraUbo(&off, 1, jit).flags[0], 0u);

    // a Source camera: column-major matrices, flags, decode, world frame
    const float eye[3] = {10.f, 20.f, 64.f};
    CameraInfo c;
    c.valid = true;
    c.prevValid = true;
    c.depthValid = true;
    c.engine = CameraEngine::Source;
    c.viewProj = sourceViewProj(eye, 30, 10, 70, 16.f / 9, 7, 30000, false);
    c.prevViewProj = sourceViewProj(eye, 31, 10, 70, 16.f / 9, 7, 30000, false);
    engineWorldFrame(c.engine, c.worldUp, c.unitsPerMeter);
    c.depthScale = -1.f / 0.8f;  // standard Z: z = 1 - inv / scale
    c.depthBias = 1.f;
    u = packCameraUbo(&c, 5, jit);
    CHECK_EQ(u.flags[0], kCamValid | kCamPrevValid | kCamDepthValid | kCamWorldUp);
    CHECK_EQ(u.flags[2], uint32_t(CameraEngine::Source));
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 4; ++k) {
            CHECK_EQ(u.viewProj[k * 4 + r], c.viewProj[r * 4 + k]);
            CHECK_EQ(u.prevViewProj[k * 4 + r], c.prevViewProj[r * 4 + k]);
        }
    for (int i = 0; i < 3; ++i) CHECK(near(u.eye[i], eye[i], 1e-4));
    CHECK(near(u.eye[3], 52.4934, 1e-4));
    CHECK_EQ(u.up[2], 1.f);
    CHECK_EQ(u.up[0], 0.f);
    CHECK(near(u.nearFar[0], 7, 1e-3));
    CHECK(near(u.nearFar[1], 30000, 1e-2));
    CHECK_EQ(u.nearFar[2], 0.f);
    CHECK_EQ(u.depthDecode[0], -1.25f);
    CHECK_EQ(u.depthDecode[1], 1.f);
    // GLSL reading: invViewProj (column-major) * ndc of a world point gives it back,
    // with ndc.z from the depth decode of the provider value
    const float pw[4] = {eye[0] + 300.f, eye[1] + 150.f, eye[2] - 20.f, 1};
    float clip[4] = {0, 0, 0, 0};
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 4; ++k) clip[r] += u.viewProj[k * 4 + r] * pw[k];
    const float zDev = clip[2] / clip[3];
    const float inv = (zDev - u.depthDecode[1]) / u.depthDecode[0];  // what the provider would hold
    const float ndc[4] = {clip[0] / clip[3], clip[1] / clip[3], u.depthDecode[0] * inv + u.depthDecode[1], 1};
    float w[4] = {0, 0, 0, 0};
    for (int r = 0; r < 4; ++r)
        for (int k = 0; k < 4; ++k) w[r] += u.invViewProj[k * 4 + r] * ndc[k];
    for (int i = 0; i < 3; ++i) CHECK(near(w[i] / w[3], pw[i], 1e-3));

    // no previous camera: prev = current (no motion), flag clear; no decode without depthValid
    c.prevValid = false;
    c.depthValid = false;
    u = packCameraUbo(&c, 6, nullptr);
    CHECK_EQ(u.flags[0], kCamValid | kCamWorldUp);
    for (int i = 0; i < 16; ++i) CHECK_EQ(u.prevViewProj[i], u.viewProj[i]);
    CHECK_EQ(u.depthDecode[0], 0.f);
    // unknown engine: no world up
    c.engine = CameraEngine::Unknown;
    engineWorldFrame(c.engine, c.worldUp, c.unitsPerMeter);
    u = packCameraUbo(&c, 7, nullptr);
    CHECK_EQ(u.flags[0], kCamValid);
    CHECK_EQ(u.eye[3], 0.f);
}

}  // namespace

int main()
{
    decomposition();
    packing();
    return finish("test_camera");
}
