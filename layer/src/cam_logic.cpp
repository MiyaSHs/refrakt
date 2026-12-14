// SPDX-License-Identifier: MIT-0
// Injector mode, engine camera: see cam_logic.h.
#include "cam_logic.h"

#include <cmath>
#include <cstring>
#include <strings.h>

namespace refrakt::layer::inj {

namespace {

double dot3(const float* a, const float* b) { return double(a[0]) * b[0] + double(a[1]) * b[1] + double(a[2]) * b[2]; }

bool finite4(const float* v) {
  return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]) && std::isfinite(v[3]);
}

}  // namespace

bool isPerspectiveRows(const float* r0, const float* r1, const float* r2, const float* r3) {
  if (!finite4(r0) || !finite4(r1) || !finite4(r2) || !finite4(r3)) return false;
  // w row: unit forward (clip w = view depth)
  const double f2 = dot3(r3, r3);
  if (std::fabs(f2 - 1.0) > 2e-3) return false;
  // z row parallel to the forward axis: r2.xyz = A * forward
  const double A = dot3(r2, r3) / f2;
  double e = 0;
  for (int i = 0; i < 3; ++i) e += (r2[i] - A * r3[i]) * (r2[i] - A * r3[i]);
  const double r2n = dot3(r2, r2);
  if (e > 1e-6 * std::max(r2n, 1e-6)) return false;
  if (std::fabs(A) < 1e-7 && std::fabs(r2[3]) < 1e-7) return false;  // all-zero z row
  // Standard depth (A ~ zf / (zf - zn) ~ 1) has z = 0 at the near plane: B = -A * zn < 0.
  // This also tells the true order from the swapped one (|A| ~ 1 makes both rows ~unit).
  const double B = r2[3] - A * r3[3];
  if (A > 0.5 && !(B < 0)) return false;
  // x / y rows: right / up axes scaled by the projection, plus an optional
  // forward part (off-centre projection); non-degenerate and orthogonal.
  double rx[3], ry[3];
  const double ax = dot3(r0, r3), ay = dot3(r1, r3);
  for (int i = 0; i < 3; ++i) {
    rx[i] = r0[i] - ax * r3[i];
    ry[i] = r1[i] - ay * r3[i];
  }
  const double nx = rx[0] * rx[0] + rx[1] * rx[1] + rx[2] * rx[2];
  const double ny = ry[0] * ry[0] + ry[1] * ry[1] + ry[2] * ry[2];
  if (nx < 1e-4 || ny < 1e-4 || nx > 1e6 || ny > 1e6) return false;
  const double xy = rx[0] * ry[0] + rx[1] * ry[1] + rx[2] * ry[2];
  if (xy * xy > 1e-6 * nx * ny) return false;
  // right / up orthogonal to forward too (removed above), and right x up ~ +-forward
  // already implied: three mutually orthogonal non-zero vectors in 3D.
  return true;
}

size_t findViewProj(const float* data, size_t nvec4, std::array<float, 16>* out, size_t max) {
  size_t n = 0;
  if (nvec4 < 4) return 0;
  for (size_t i = 0; i + 4 <= nvec4 && n < max; ++i) {
    const float* a = data + 4 * i;
    const float* b = a + 4;
    const float* c = a + 8;
    const float* d = a + 12;
    const float* rows[4] = {nullptr, nullptr, nullptr, nullptr};
    if (isPerspectiveRows(a, b, c, d)) {
      rows[0] = a, rows[1] = b, rows[2] = c, rows[3] = d;
    } else if (isPerspectiveRows(a, b, d, c)) {  // (r0, r1, r3, rZ): c10 / c6 compacted away
      rows[0] = a, rows[1] = b, rows[2] = d, rows[3] = c;
    } else {
      continue;
    }
    for (int r = 0; r < 4; ++r) std::memcpy(out[n].data() + 4 * r, rows[r], 16);
    ++n;
    i += 3;  // windows do not overlap a match
  }
  return n;
}

bool sameMatrix(const std::array<float, 16>& a, const std::array<float, 16>& b) {
  for (int i = 0; i < 16; ++i) {
    const double d = std::fabs(double(a[i]) - b[i]);
    if (d > 1e-5 * std::max(1.0, std::fabs(double(a[i])))) return false;
  }
  return true;
}

void CamVotes::add(const std::array<float, 16>& x) {
  ++total;
  for (size_t i = 0; i < used; ++i)
    if (sameMatrix(m[i], x)) {
      ++n[i];
      return;
    }
  if (used < kMax) {
    m[used] = x;
    n[used++] = 1;
  }
}

bool CamVotes::winner(std::array<float, 16>& out, uint32_t minVotes, double minShare) const {
  size_t best = kMax;
  for (size_t i = 0; i < used; ++i)
    if (best == kMax || n[i] > n[best]) best = i;
  if (best == kMax || n[best] < minVotes || double(n[best]) < minShare * total) return false;
  out = m[best];
  return true;
}

Mat4d toD(const std::array<float, 16>& f) {
  Mat4d d{};
  for (int i = 0; i < 16; ++i) d[i] = f[i];
  return d;
}

Mat4d mul(const Mat4d& a, const Mat4d& b) {
  Mat4d r{};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      double s = 0;
      for (int k = 0; k < 4; ++k) s += a[i * 4 + k] * b[k * 4 + j];
      r[i * 4 + j] = s;
    }
  return r;
}

bool invert(const Mat4d& m, Mat4d& out) {
  // Gauss-Jordan with partial pivoting
  double a[4][8];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 8; ++j) a[i][j] = j < 4 ? m[i * 4 + j] : (j - 4 == i ? 1.0 : 0.0);
  for (int c = 0; c < 4; ++c) {
    int p = c;
    for (int r = c + 1; r < 4; ++r)
      if (std::fabs(a[r][c]) > std::fabs(a[p][c])) p = r;
    if (std::fabs(a[p][c]) < 1e-12) return false;
    if (p != c)
      for (int j = 0; j < 8; ++j) std::swap(a[p][j], a[c][j]);
    const double inv = 1.0 / a[c][c];
    for (int j = 0; j < 8; ++j) a[c][j] *= inv;
    for (int r = 0; r < 4; ++r) {
      if (r == c) continue;
      const double f = a[r][c];
      if (f == 0) continue;
      for (int j = 0; j < 8; ++j) a[r][j] -= f * a[c][j];
    }
  }
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) out[i * 4 + j] = a[i][j + 4];
  return true;
}

bool makeReproj(const Mat4d& vpCur, const Mat4d& vpPrev, ReprojPC& pc) {
  Mat4d invCur, invPrev;
  if (!invert(vpCur, invCur) || !invert(vpPrev, invPrev)) return false;
  const Mat4d M = mul(vpPrev, invCur);
  for (int i = 0; i < 16; ++i) pc.M[i] = float(M[i]);
  for (int i = 0; i < 4; ++i) {
    pc.rCur[i] = float(invCur[12 + i]);
    pc.qPrev[i] = float(invPrev[12 + i]);
  }
  return true;
}

bool reprojectPixel(const ReprojPC& pc, double w, double h, double px, double py, double z, double& dx,
                    double& dy, double& prevDepth) {
  const double n[4] = {2.0 * px / w - 1.0, 1.0 - 2.0 * py / h, z, 1.0};
  double c[4];
  for (int i = 0; i < 4; ++i)
    c[i] = pc.M[i * 4] * n[0] + pc.M[i * 4 + 1] * n[1] + pc.M[i * 4 + 2] * n[2] + pc.M[i * 4 + 3] * n[3];
  const double s = pc.rCur[0] * n[0] + pc.rCur[1] * n[1] + pc.rCur[2] * n[2] + pc.rCur[3] * n[3];  // 1 / view depth
  if (std::fabs(s) < 1e-30 || c[3] / s <= 0) return false;
  prevDepth = c[3] / s;
  const double qx = c[0] / c[3], qy = c[1] / c[3];
  dx = (qx + 1.0) * 0.5 * w - px;
  dy = (1.0 - qy) * 0.5 * h - py;
  return true;
}

static double halton(uint32_t i, uint32_t b) {
  double f = 1.0, r = 0.0;
  for (; i; i /= b) {
    f /= b;
    r += f * double(i % b);
  }
  return r;
}

void jitterOffset(uint32_t phase, uint32_t n, float out[2]) {
  const uint32_t k = (n ? phase % n : phase) + 1;  // index 0 would be (0, 0)
  out[0] = float(halton(k, 2) - 0.5);
  out[1] = float(halton(k, 3) - 0.5);
}

void applyJitter(ReprojPC& pc, const float jc[2], const float jp[2], double zw, double zh) {
  // current ndc of a jittered pixel -> unjittered ndc: n' = T n, T = translate(-2 jcx / w, +2 jcy / h)
  const double tx = -2.0 * jc[0] / zw, ty = 2.0 * jc[1] / zh;
  for (int i = 0; i < 4; ++i) {
    float* r = pc.M + 4 * i;
    r[3] = float(double(r[3]) + double(r[0]) * tx + double(r[1]) * ty);
  }
  pc.rCur[3] = float(double(pc.rCur[3]) + double(pc.rCur[0]) * tx + double(pc.rCur[1]) * ty);
  // previous unjittered clip -> previous jittered framebuffer: x += 2 jpx / w * w_clip, y -= 2 jpy / h * w_clip
  const double px = 2.0 * jp[0] / zw, py = -2.0 * jp[1] / zh;
  for (int k = 0; k < 4; ++k) {
    pc.M[k] = float(double(pc.M[k]) + px * double(pc.M[12 + k]));
    pc.M[4 + k] = float(double(pc.M[4 + k]) + py * double(pc.M[12 + k]));
  }
  // previous depth samples sit at jittered pixels: unjitter their ndc before the view-depth row
  const double qx = -2.0 * jp[0] / zw, qy = 2.0 * jp[1] / zh;
  pc.qPrev[3] = float(double(pc.qPrev[3]) + double(pc.qPrev[0]) * qx + double(pc.qPrev[1]) * qy);
}

bool isSourceEngineProcess(const char* p) {
  if (!p) return false;
  static const char* const kNames[] = {"gmod.exe", "gmod", "hl2.exe", "hl2_linux", "hl2_linux64", "tf_linux64",
                                       "tf.exe", "tf_win64.exe", "cstrike_linux64", "cstrike.exe", "synergy.exe",
                                       "bms.exe", "hl2_win64.exe"};
  for (const char* n : kNames)
    if (strcasecmp(p, n) == 0) return true;
  return false;
}

bool isSourceAutoCameraProcess(const char* p) {
  if (!isSourceEngineProcess(p)) return false;
  const size_t n = std::strlen(p);
  return n > 4 && strcasecmp(p + n - 4, ".exe") == 0 ? true : strcasecmp(p, "gmod") == 0;
}

}  // namespace refrakt::layer::inj
