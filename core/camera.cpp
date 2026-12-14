// SPDX-License-Identifier: MIT-0
// Engine camera for effects: decomposition + std140 packing (include/refrakt/camera.h).
// The world-position idea (inverse view-projection + eye for screen passes) is
// adapted from Photon (github.com/MiyaSHs/photon, MIT-0).
#include <refrakt/camera.h>

#include <cmath>
#include <cstring>

namespace refrakt {
namespace {

using Vec3 = std::array<double, 3>;
double dot3(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double len3(const Vec3& a) { return std::sqrt(dot3(a, a)); }

void identity(float* m)
{
    std::memset(m, 0, 16 * sizeof(float));
    m[0] = m[5] = m[10] = m[15] = 1.f;
}

void colMajor(const Mat4f& rm, float* out)
{
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) out[c * 4 + r] = rm[r * 4 + c];
}

bool finiteAll(const Mat4f& m)
{
    for (float v : m)
        if (!std::isfinite(v)) return false;
    return true;
}

}  // namespace

void engineWorldFrame(CameraEngine e, float up[3], float& unitsPerMeter)
{
    up[0] = up[1] = up[2] = 0.f;
    unitsPerMeter = 0.f;
    switch (e) {
        case CameraEngine::Source:  // +z up; 1 Hammer unit = 0.75 in = 1.905 cm
            up[2] = 1.f;
            unitsPerMeter = 1.f / 0.01905f;
            break;
        case CameraEngine::Unreal:  // +z up, centimetres
            up[2] = 1.f;
            unitsPerMeter = 100.f;
            break;
        case CameraEngine::RedEngine:  // +z up, metres
            up[2] = 1.f;
            unitsPerMeter = 1.f;
            break;
        case CameraEngine::Unity:  // +y up, metres
            up[1] = 1.f;
            unitsPerMeter = 1.f;
            break;
        default: break;
    }
}

Mat4f mul4(const Mat4f& a, const Mat4f& b)
{
    Mat4f o{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            double s = 0;
            for (int k = 0; k < 4; ++k) s += double(a[r * 4 + k]) * b[k * 4 + c];
            o[r * 4 + c] = float(s);
        }
    return o;
}

bool invert4(const Mat4f& mf, Mat4f& out)
{
    // Gauss-Jordan with partial pivoting, in double.
    double a[4][8];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 8; ++c) a[r][c] = c < 4 ? mf[r * 4 + c] : (c - 4 == r ? 1.0 : 0.0);
    for (int c = 0; c < 4; ++c) {
        int p = c;
        for (int r = c + 1; r < 4; ++r)
            if (std::fabs(a[r][c]) > std::fabs(a[p][c])) p = r;
        if (std::fabs(a[p][c]) < 1e-12) return false;
        if (p != c)
            for (int k = 0; k < 8; ++k) std::swap(a[p][k], a[c][k]);
        const double d = a[c][c];
        for (int k = 0; k < 8; ++k) a[c][k] /= d;
        for (int r = 0; r < 4; ++r) {
            if (r == c) continue;
            const double f = a[r][c];
            if (f == 0) continue;
            for (int k = 0; k < 8; ++k) a[r][k] -= f * a[c][k];
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) out[r * 4 + c] = float(a[r][c + 4]);
    return finiteAll(out);
}

CameraDerived deriveCamera(const Mat4f& vpIn)
{
    CameraDerived d;
    if (!finiteAll(vpIn)) return d;
    auto row = [&](int r) { return Vec3{vpIn[r * 4 + 0], vpIn[r * 4 + 1], vpIn[r * 4 + 2]}; };
    Vec3 F = row(3);
    const double fl = len3(F);
    if (!(fl > 1e-9)) return d;
    // Uniform scale of the whole matrix changes no NDC: make |forward| = 1 (clip.w = view depth).
    const double inv = 1.0 / fl;
    for (double& v : F) v *= inv;
    const double tF = vpIn[15] * inv;
    auto axis = [&](int r, Vec3& A, double& s, double& t) {
        Vec3 v = row(r);
        for (double& x : v) x *= inv;
        const double o = dot3(v, F);
        for (int i = 0; i < 3; ++i) v[i] -= o * F[i];
        s = len3(v);
        if (!(s > 1e-9)) return false;
        for (int i = 0; i < 3; ++i) A[i] = v[i] / s;
        t = (vpIn[r * 4 + 3] * inv - o * tF) / s;
        return true;
    };
    Vec3 R{}, U{};
    double sx = 0, sy = 0, tR = 0, tU = 0;
    if (!axis(0, R, sx, tR) || !axis(1, U, sy, tU)) return d;
    if (std::fabs(dot3(R, U)) > 0.02) return d;  // not a camera (skewed)
    Vec3 eye{};
    for (int i = 0; i < 3; ++i) eye[i] = -(tR * R[i] + tU * U[i] + tF * F[i]);

    Mat4f view{}, invView{};
    for (int i = 0; i < 3; ++i) {
        view[0 * 4 + i] = float(R[i]);
        view[1 * 4 + i] = float(U[i]);
        view[2 * 4 + i] = float(F[i]);
        invView[i * 4 + 0] = float(R[i]);  // columns: right, up, forward, eye
        invView[i * 4 + 1] = float(U[i]);
        invView[i * 4 + 2] = float(F[i]);
        invView[i * 4 + 3] = float(eye[i]);
    }
    view[3] = float(tR);
    view[7] = float(tU);
    view[11] = float(tF);
    view[15] = 1.f;
    invView[15] = 1.f;

    Mat4f proj = mul4(vpIn, invView);
    // Same normalisation as above, so proj's w row is (0, 0, 1, 0).
    for (float& v : proj) v = float(v * inv);
    Mat4f invProj{}, invVp{};
    if (!invert4(proj, invProj) || !invert4(vpIn, invVp)) return d;

    const double A = proj[10], B = proj[11];
    d.reversedZ = B > 0;
    if (d.reversedZ) {
        d.nearZ = std::fabs(1.0 - A) > 1e-9 ? float(B / (1.0 - A)) : 0.f;
        d.farZ = std::fabs(A) > 1e-9 ? float(-B / A) : 0.f;
    } else {
        d.nearZ = std::fabs(A) > 1e-9 ? float(-B / A) : 0.f;
        d.farZ = std::fabs(1.0 - A) > 1e-9 ? float(B / (1.0 - A)) : 0.f;
    }
    if (!(d.nearZ > 0) || !std::isfinite(d.nearZ)) return d;
    if (!(d.farZ > d.nearZ) || !std::isfinite(d.farZ) || d.farZ > 1e9f) d.farZ = 0.f;  // infinite far plane
    const double py = proj[5];
    d.fovY = py > 1e-9 ? float(2.0 * std::atan(1.0 / py)) : 0.f;

    d.view = view;
    d.invView = invView;
    d.proj = proj;
    d.invProj = invProj;
    d.invViewProj = invVp;
    for (int i = 0; i < 3; ++i) {
        d.eye[i] = float(eye[i]);
        d.right[i] = float(R[i]);
        d.up[i] = float(U[i]);
        d.forward[i] = float(F[i]);
    }
    d.ok = true;
    return d;
}

CameraUbo packCameraUbo(const CameraInfo* cam, uint64_t frame, const float jit[2])
{
    CameraUbo u{};
    for (float* m : {u.viewProj, u.invViewProj, u.view, u.invView, u.proj, u.invProj, u.prevViewProj}) identity(m);
    u.flags[1] = static_cast<uint32_t>(frame);
    u.flags[3] = kCameraUboVersion;
    if (jit) {
        u.depthDecode[2] = jit[0];
        u.depthDecode[3] = jit[1];
    }
    if (!cam || !cam->valid) return u;
    const CameraDerived d = deriveCamera(cam->viewProj);
    if (!d.ok) return u;
    colMajor(cam->viewProj, u.viewProj);
    colMajor(d.invViewProj, u.invViewProj);
    colMajor(d.view, u.view);
    colMajor(d.invView, u.invView);
    colMajor(d.proj, u.proj);
    colMajor(d.invProj, u.invProj);
    uint32_t f = kCamValid;
    if (cam->prevValid && finiteAll(cam->prevViewProj)) {
        colMajor(cam->prevViewProj, u.prevViewProj);
        f |= kCamPrevValid;
    } else {
        colMajor(cam->viewProj, u.prevViewProj);  // no previous camera: "did not move"
    }
    if (cam->depthValid && cam->depthScale != 0.f && std::isfinite(cam->depthScale) && std::isfinite(cam->depthBias)) {
        u.depthDecode[0] = cam->depthScale;
        u.depthDecode[1] = cam->depthBias;
        f |= kCamDepthValid;
    }
    const double ul = std::sqrt(double(cam->worldUp[0]) * cam->worldUp[0] + double(cam->worldUp[1]) * cam->worldUp[1] +
                                double(cam->worldUp[2]) * cam->worldUp[2]);
    if (ul > 1e-6 && std::isfinite(ul)) {
        for (int i = 0; i < 3; ++i) u.up[i] = float(cam->worldUp[i] / ul);
        f |= kCamWorldUp;
    }
    for (int i = 0; i < 3; ++i) {
        u.eye[i] = d.eye[i];
        u.forward[i] = d.forward[i];
    }
    u.eye[3] = cam->unitsPerMeter > 0 && std::isfinite(cam->unitsPerMeter) ? cam->unitsPerMeter : 0.f;
    u.nearFar[0] = d.nearZ;
    u.nearFar[1] = d.farZ;
    u.nearFar[2] = d.reversedZ ? 1.f : 0.f;
    u.nearFar[3] = d.fovY;
    u.flags[0] = f;
    u.flags[2] = static_cast<uint32_t>(cam->engine);
    return u;
}

}  // namespace refrakt
