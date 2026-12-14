// SPDX-License-Identifier: MIT-0
// Unit tests for the engine camera logic (cam_logic.h): matrix signature,
// compacted row orders, votes, reprojection math.
#include "cam_logic.h"

#include <cmath>
#include <cstdio>
#include <cstring>

using namespace refrakt::layer::inj;

static int g_fail = 0;
#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
      ++g_fail;                                                                  \
    }                                                                            \
  } while (0)

// Source-like camera: world z up, forward from yaw/pitch, D3D perspective
// (clip w = view depth, z = zf/(zf-zn) * (d - zn)). Rows of clip-from-world.
static std::array<float, 16> camera(const double eye[3], double yawDeg, double pitchDeg, double hfovDeg, double aspect,
                                    double zn, double zf) {
  const double y = yawDeg * M_PI / 180, p = pitchDeg * M_PI / 180;
  const double f[3] = {std::cos(p) * std::cos(y), std::cos(p) * std::sin(y), -std::sin(p)};
  double r[3] = {std::sin(y), -std::cos(y), 0};  // right
  double u[3] = {r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]};
  const double sx = 1.0 / std::tan(hfovDeg * M_PI / 360), sy = sx * aspect;
  const double A = zf / (zf - zn), B = -zn * zf / (zf - zn);
  auto dot = [&](const double* a) { return a[0] * eye[0] + a[1] * eye[1] + a[2] * eye[2]; };
  std::array<float, 16> m{};
  for (int i = 0; i < 3; ++i) {
    m[i] = float(sx * r[i]);
    m[4 + i] = float(sy * u[i]);
    m[8 + i] = float(A * f[i]);
    m[12 + i] = float(f[i]);
  }
  m[3] = float(-sx * dot(r));
  m[7] = float(-sy * dot(u));
  m[11] = float(-A * dot(f) + B);
  m[15] = float(-dot(f));
  return m;
}

int main() {
  const double eye[3] = {120.5, -340.25, 64.0};
  const auto vp = camera(eye, 37.0, -12.0, 90.0, 16.0 / 9.0, 7.0, 28000.0);

  // full layout: c4..c7 MVP (prop, scaled 2x: rejected), c8..c11 VP
  {
    float c[16 * 4] = {};
    for (int i = 0; i < 16; ++i) c[16 + i] = vp[i] * (i % 4 == 3 ? 1.f : 2.f);  // scaled model: |r3| = 2
    std::memcpy(c + 32, vp.data(), 64);
    std::array<float, 16> out[4];
    const size_t n = findViewProj(c, 16, out, 4);
    CHECK(n == 1);
    CHECK(n >= 1 && sameMatrix(out[0], vp));
  }
  // compacted (r0, r1, r3, rZ): c10 dropped, c13 after c11
  {
    float c[4 * 6] = {};
    std::memcpy(c + 4, vp.data(), 32);        // r0 r1
    std::memcpy(c + 12, vp.data() + 12, 16);  // r3
    std::memcpy(c + 16, vp.data() + 8, 16);   // z row (c13)
    std::array<float, 16> out[2];
    CHECK(findViewProj(c, 6, out, 2) == 1);
    CHECK(sameMatrix(out[0], vp));
  }
  // garbage / identity / affine model-view are not cameras
  {
    float id[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    CHECK(!isPerspectiveRows(id, id + 4, id + 8, id + 12));
    std::array<float, 16> out[1];
    float zero[64] = {};
    CHECK(findViewProj(zero, 16, out, 1) == 0);
  }
  // votes: mode wins, minority (viewmodel camera) loses
  {
    const auto vm = camera(eye, 37.0, -12.0, 54.0, 16.0 / 9.0, 1.0, 28000.0);
    CamVotes v;
    for (int i = 0; i < 10; ++i) v.add(vp);
    for (int i = 0; i < 3; ++i) v.add(vm);
    std::array<float, 16> w{};
    CHECK(v.winner(w) && sameMatrix(w, vp));
    CamVotes few;
    few.add(vp);
    CHECK(!few.winner(w));
  }
  // reprojection: same camera -> zero motion; known translation -> analytic
  {
    ReprojPC pc{};
    CHECK(makeReproj(toD(vp), toD(vp), pc));
    double dx, dy, pd;
    CHECK(reprojectPixel(pc, 1920, 1080, 300.5, 200.5, 0.9995, dx, dy, pd));
    CHECK(std::fabs(dx) < 1e-3 && std::fabs(dy) < 1e-3);

    // camera moved 10 units to its right between prev and cur, looking straight
    const double e0[3] = {0, 0, 0}, e1[3] = {0, -10, 0};  // yaw 0: forward +x, right -y
    const auto prev = camera(e0, 0, 0, 90, 16.0 / 9.0, 7, 28000);
    const auto cur = camera(e1, 0, 0, 90, 16.0 / 9.0, 7, 28000);
    CHECK(makeReproj(toD(cur), toD(prev), pc));
    // centre pixel at view depth 100: z = A + B / d
    const double zn = 7, zf = 28000, A = zf / (zf - zn), B = -zn * zf / (zf - zn), d = 100;
    const double z = A + B / d;
    CHECK(reprojectPixel(pc, 1920, 1080, 960, 540, z, dx, dy, pd));
    // the camera moved right: the point was 10 units right of the previous camera, x_ndc = 10 / 100
    CHECK(std::fabs(dx - 0.1 * 960) < 0.05);
    CHECK(std::fabs(dy) < 1e-3);
    CHECK(std::fabs(pd - 100) < 1e-3);
  }
  // jitter: Halton offsets centred, distinct; jittered depth -> unjittered motion
  {
    float j[2], j1[2];
    jitterOffset(0, 8, j);
    CHECK(std::fabs(j[0]) < 0.5f && std::fabs(j[1]) < 0.5f && std::fabs(j[0]) + std::fabs(j[1]) > 0.01f);
    jitterOffset(8, 8, j1);
    CHECK(j1[0] == j[0] && j1[1] == j[1]);
    double sx = 0, sy = 0;
    for (uint32_t k = 0; k < 16; ++k) {
      jitterOffset(k, 16, j);
      sx += j[0];
      sy += j[1];
    }
    CHECK(std::fabs(sx / 16) < 0.07 && std::fabs(sy / 16) < 0.07);

    const double e0[3] = {0, 0, 0}, e1[3] = {0, -10, 0};
    const auto prev = camera(e0, 0, 0, 90, 16.0 / 9.0, 7, 28000);
    const auto cur = camera(e1, 0, 0, 90, 16.0 / 9.0, 7, 28000);
    const double zn = 7, zf = 28000, A = zf / (zf - zn), B = -zn * zf / (zf - zn), d = 100, z = A + B / d;
    const float jc[2] = {0.3125f, -0.2222f}, jp[2] = {-0.4375f, 0.1111f};
    ReprojPC pc{};
    CHECK(makeReproj(toD(cur), toD(prev), pc));
    applyJitter(pc, jc, jp, 1920, 1080);
    // the point straight ahead: unjittered at (960, 540) now and (1056, 540) before; the jittered frames
    // show it at + jc / + jp
    double dx, dy, pd;
    CHECK(reprojectPixel(pc, 1920, 1080, 960 + jc[0], 540 + jc[1], z, dx, dy, pd));
    CHECK(std::fabs(dx - (1056 + jp[0] - 960 - jc[0])) < 0.02 && std::fabs(dy - (jp[1] - jc[1])) < 0.02);
    CHECK(std::fabs(dx + (jc[0] - jp[0]) - 96) < 0.02 && std::fabs(dy + (jc[1] - jp[1])) < 0.02);  // + mvOffset
    CHECK(std::fabs(pd - 100) < 1e-3);
    // static camera: the unjittered motion is zero for any jitter pair
    CHECK(makeReproj(toD(cur), toD(cur), pc));
    applyJitter(pc, jc, jp, 1920, 1080);
    CHECK(reprojectPixel(pc, 1920, 1080, 700.5 + jc[0], 300.5 + jc[1], 0.9995, dx, dy, pd));
    CHECK(std::fabs(dx + jc[0] - jp[0]) < 0.02 && std::fabs(dy + jc[1] - jp[1]) < 0.02);
  }
  CHECK(isSourceEngineProcess("gmod.exe") && isSourceEngineProcess("tf_linux64") && !isSourceEngineProcess("vkcube"));
  CHECK(isSourceAutoCameraProcess("gmod.exe") && isSourceAutoCameraProcess("hl2.exe") &&
        !isSourceAutoCameraProcess("tf_linux64") && !isSourceAutoCameraProcess("hl2_linux") &&
        !isSourceAutoCameraProcess("vkcube.exe"));
  if (g_fail) std::fprintf(stderr, "%d failure(s)\n", g_fail);
  else std::printf("cam_logic: all tests passed\n");
  return g_fail ? 1 : 0;
}
