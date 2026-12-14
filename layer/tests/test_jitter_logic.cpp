// SPDX-License-Identifier: MIT-0
// Unit tests for the jitter policy (jitter_logic.h): off-centre extraction,
// game-jitter detection, phase count, gate.
#include "cam_logic.h"
#include "jitter_logic.h"

#include <cmath>
#include <cstdio>

using namespace refrakt::layer::inj;

static int g_fail = 0;
#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #x); \
      ++g_fail;                                                                  \
    }                                                                            \
  } while (0)

static std::array<float, 16> camera(const double eye[3], double yawDeg, double pitchDeg, double jx, double jy) {
  const double y = yawDeg * M_PI / 180, p = pitchDeg * M_PI / 180;
  const double f[3] = {std::cos(p) * std::cos(y), std::cos(p) * std::sin(y), -std::sin(p)};
  double r[3] = {std::sin(y), -std::cos(y), 0};
  double u[3] = {r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]};
  const double sx = 1.0, sy = 16.0 / 9.0, zn = 7, zf = 28000, A = zf / (zf - zn), B = -zn * zf / (zf - zn);
  auto dot = [&](const double* a) { return a[0] * eye[0] + a[1] * eye[1] + a[2] * eye[2]; };
  std::array<float, 16> m{};
  for (int i = 0; i < 3; ++i) {
    m[i] = float(sx * r[i] + jx * f[i]);
    m[4 + i] = float(sy * u[i] + jy * f[i]);
    m[8 + i] = float(A * f[i]);
    m[12 + i] = float(f[i]);
  }
  m[3] = float(-sx * dot(r) - jx * dot(f));
  m[7] = float(-sy * dot(u) - jy * dot(f));
  m[11] = float(-A * dot(f) + B);
  m[15] = float(-dot(f));
  return m;
}

int main() {
  const double W = 1920, H = 1080;
  // off-centre: independent of the camera pose, px conversion and stripping
  for (int k = 0; k < 8; ++k) {
    float j[2];
    jitterOffset(uint32_t(k), 8, j);
    const double ndc[2] = {2.0 * j[0] / W, -2.0 * j[1] / H};
    const double eye[3] = {100.0 * k, -50.0 * k, 64.0};
    const auto m = camera(eye, 20.0 * k, -10.0 + k, ndc[0], ndc[1]);
    CHECK(isPerspectiveRows(m.data(), m.data() + 4, m.data() + 8, m.data() + 12));  // camera scan still finds it
    double o[2];
    CHECK(projOffCentreNdc(m, o));
    float px[2];
    offCentreToPx(o, W, H, px);
    CHECK(std::fabs(px[0] - j[0]) < 2e-3 && std::fabs(px[1] - j[1]) < 2e-3);
    const auto s = stripOffCentre(m, o);
    double o2[2];
    CHECK(projOffCentreNdc(s, o2) && std::fabs(o2[0]) < 1e-7 && std::fabs(o2[1]) < 1e-7);
    // a point projects to the same pixel shifted by exactly the jitter (content at p = unjittered at p - j)
    const double X[4] = {eye[0] + 500, eye[1] + 300, eye[2] - 20, 1};
    auto proj = [&](const std::array<float, 16>& M, double& u, double& v) {
      double c[4];
      for (int i = 0; i < 4; ++i) c[i] = M[i * 4] * X[0] + M[i * 4 + 1] * X[1] + M[i * 4 + 2] * X[2] + M[i * 4 + 3];
      u = (c[0] / c[3] * 0.5 + 0.5) * W;
      v = (0.5 - c[1] / c[3] * 0.5) * H;
    };
    double u0, v0, u1, v1;
    proj(s, u0, v0);
    proj(m, u1, v1);
    if (std::fabs(u0) < 1e5) CHECK(std::fabs((u1 - u0) - j[0]) < 0.02 && std::fabs((v1 - v0) - j[1]) < 0.02);
  }

  // detector: a static off-centre is no jitter; Halton 8 / 16 is; switching off is noticed
  {
    GameJitterDetector d;
    for (int i = 0; i < 100; ++i) d.feed(true, 0.0f, 0.0f);
    CHECK(!d.detected());
    for (int i = 0; i < 100; ++i) d.feed(true, 0.25f, -0.1f);  // constant asymmetric frustum
    CHECK(!d.detected());
    for (int i = 0; i < 40; ++i) {
      float j[2];
      jitterOffset(uint32_t(i), 8, j);
      d.feed(true, j[0], j[1]);
    }
    CHECK(d.detected());
    CHECK(d.phases() == 8);
    for (int i = 0; i < 20; ++i) d.feed(false, 0, 0);  // camera lost a while: keep the decision
    CHECK(d.detected());
    for (int i = 0; i < 100; ++i) d.feed(true, 0.0f, 0.0f);
    CHECK(!d.detected());
  }
  {
    GameJitterDetector d;  // camera motion noise without jitter (float rounding ~1e-3 px) is not jitter
    for (int i = 0; i < 200; ++i) d.feed(true, 0.0005f * float(i % 3), -0.0004f * float(i % 2));
    CHECK(!d.detected());
  }
  {
    GameJitterDetector d;  // 16-phase jitter with a few wrong-matrix frames (one frame off) still detected
    for (int i = 0; i < 64; ++i) {
      float j[2];
      jitterOffset(uint32_t(i), 16, j);
      d.feed(i % 11 != 3, j[0], j[1]);
    }
    CHECK(d.detected() && d.phases() >= 8);
  }

  CHECK(jitterPhasesForScale(1.0) == 8);
  CHECK(jitterPhasesForScale(1.5) == 18);
  CHECK(jitterPhasesForScale(2.0) == 32);
  CHECK(jitterPhasesForScale(3.0) == 64);
  CHECK(jitterPhasesForScale(0.5) == 8);

  CHECK(parseJitterMode(nullptr) == JitterMode::Auto);
  CHECK(parseJitterMode("auto") == JitterMode::Auto);
  CHECK(parseJitterMode("on") == JitterMode::On);
  CHECK(parseJitterMode("1") == JitterMode::On);
  CHECK(parseJitterMode("off") == JitterMode::Off);

  {
    JitterGateIn g;
    g.cameraFound = true;
    CHECK(!jitterGate(g, nullptr));  // auto without temporal consumer
    g.temporalConsumer = true;
    CHECK(jitterGate(g, nullptr));
    g.gameJitter = true;
    CHECK(!jitterGate(g, nullptr));
    g.gameJitter = false;
    g.gameTemporalAa = true;
    CHECK(!jitterGate(g, nullptr));
    g.gameTemporalAa = false;
    g.connects = true;
    CHECK(!jitterGate(g, nullptr));
    g.connects = false;
    g.cameraFound = false;
    CHECK(!jitterGate(g, nullptr));
    g.cameraFound = true;
    g.mode = JitterMode::On;
    g.temporalConsumer = false;
    CHECK(jitterGate(g, nullptr));  // forced on: no consumer needed
    g.mode = JitterMode::Off;
    CHECK(!jitterGate(g, nullptr));
  }

  if (g_fail) std::fprintf(stderr, "%d failure(s)\n", g_fail);
  else std::printf("jitter logic: all tests passed\n");
  return g_fail ? 1 : 0;
}
