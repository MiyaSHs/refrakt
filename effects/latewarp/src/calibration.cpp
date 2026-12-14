// SPDX-License-Identifier: MIT-0
#include "calibration.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace refrakt::latewarp {

namespace {

constexpr double kPi = 3.14159265358979323846;
double rad(double d) { return d * kPi / 180.0; }

struct Img {
    int w = 0, h = 0;
    std::vector<float> p;
    float at(int x, int y) const { return p[size_t(y) * w + x]; }
};

Img makeImg(const float* src, int w, int h)
{
    Img im{w, h, std::vector<float>(src, src + size_t(w) * h)};
    double m = 0;
    for (float v : im.p) m += v;
    m /= double(im.p.size());
    for (float& v : im.p) v -= float(m);  // zero mean: robust to exposure changes
    return im;
}

Img half(const Img& a)
{
    Img r{a.w / 2, a.h / 2, {}};
    r.p.resize(size_t(r.w) * r.h);
    for (int y = 0; y < r.h; ++y)
        for (int x = 0; x < r.w; ++x)
            r.p[size_t(y) * r.w + x] =
                0.25f * (a.at(2 * x, 2 * y) + a.at(2 * x + 1, 2 * y) + a.at(2 * x, 2 * y + 1) + a.at(2 * x + 1, 2 * y + 1));
    return r;
}

// Mean squared difference of cur(x, y) vs prev(x - dx, y - dy) over the region
// [m, w-m) x [m, h-m), every `step`-th pixel.
double cost(const Img& prev, const Img& cur, int dx, int dy, int mx, int my)
{
    double s = 0;
    int n = 0;
    for (int y = my; y < cur.h - my; ++y) {
        const float* c = cur.p.data() + ptrdiff_t(y) * cur.w;
        const float* p = prev.p.data() + ptrdiff_t(y - dy) * prev.w - dx;
        for (int x = mx; x < cur.w - mx; ++x) {
            const float d = c[x] - p[x];
            s += d * d;
        }
        n += cur.w - 2 * mx;
    }
    return n ? s / n : 1e30;
}

double parabola(double cm, double c0, double cp)
{
    const double den = cm - 2 * c0 + cp;
    if (den <= 1e-12) return 0;
    return std::clamp(0.5 * (cm - cp) / den, -0.5, 0.5);
}

}  // namespace

Shift estimateShift(const float* prevRaw, const float* curRaw, int w, int h, int maxShift)
{
    Shift r;
    if (w < 32 || h < 16) return r;
    Img p0 = makeImg(prevRaw, w, h), c0 = makeImg(curRaw, w, h);
    double var = 0;
    for (float v : c0.p) var += double(v) * v;
    var /= double(c0.p.size());
    {
        double d = 0;
        for (size_t i = 0; i < c0.p.size(); ++i) d = std::max(d, double(std::fabs(c0.p[i] - p0.p[i])));
        if (d < 1e-5) {
            r.identical = true;
            return r;
        }
    }
    if (var < 1e-6) return r;  // flat image: nothing to match

    // Pyramid: levels 0..2.
    Img P[3] = {p0, half(p0), {}}, C[3] = {c0, half(c0), {}};
    P[2] = half(P[1]);
    C[2] = half(C[1]);
    const int L = 2;
    const int R = std::max(1, (maxShift + 3) >> L);
    const int mx = std::min(R, P[L].w / 3), my = std::min(R, P[L].h / 3);
    const int rx = mx, ry = my;
    // Coarse: exhaustive. Keep the best few local minima: repetitive textures
    // (bricks, stripes) alias at the coarse level, the finest level decides.
    std::vector<double> grid(size_t(2 * rx + 1) * (2 * ry + 1));
    auto g = [&](int dx, int dy) -> double& { return grid[size_t(dy + ry) * (2 * rx + 1) + (dx + rx)]; };
    for (int dy = -ry; dy <= ry; ++dy)
        for (int dx = -rx; dx <= rx; ++dx) g(dx, dy) = cost(P[L], C[L], dx, dy, mx, my);
    std::vector<double> all = grid;
    std::nth_element(all.begin(), all.begin() + all.size() / 2, all.end());
    const double med = all[all.size() / 2];
    struct Cand {
        double c;
        int x, y;
    };
    std::vector<Cand> mins;
    for (int dy = -ry; dy <= ry; ++dy)
        for (int dx = -rx; dx <= rx; ++dx) {
            const double c = g(dx, dy);
            bool isMin = true;
            for (int j = -1; j <= 1 && isMin; ++j)
                for (int i = -1; i <= 1; ++i) {
                    if ((!i && !j) || std::abs(dx + i) > rx || std::abs(dy + j) > ry) continue;
                    if (g(dx + i, dy + j) < c) {
                        isMin = false;
                        break;
                    }
                }
            if (isMin) mins.push_back({c, dx, dy});
        }
    std::sort(mins.begin(), mins.end(), [](const Cand& a, const Cand& b) { return a.c < b.c; });
    if (mins.size() > 4) mins.resize(4);
    if (mins.empty()) return r;
    r.conf = med > 0 ? std::clamp(1.0 - mins[0].c / med, 0.0, 1.0) : 0.0;

    // Refine each candidate: +-2 around the doubled estimate per finer level.
    struct Fine {
        int x, y;
        bool edge;
    };
    std::vector<Fine> fines;
    for (const Cand& m : mins) {
        int bx = m.x, by = m.y;
        bool okc = true;
        for (int l = L - 1; l >= 0 && okc; --l) {
            bx *= 2;
            by *= 2;
            const int ml = std::abs(bx) + 3, mly = std::abs(by) + 3;
            if (ml > C[l].w / 3 || mly > C[l].h / 3) {
                okc = false;  // out of range
                break;
            }
            double b = 1e30;
            int nbx = bx, nby = by;
            for (int dy = by - 2; dy <= by + 2; ++dy)
                for (int dx = bx - 2; dx <= bx + 2; ++dx) {
                    const double c = cost(P[l], C[l], dx, dy, ml, mly);
                    if (c < b) b = c, nbx = dx, nby = dy;
                }
            bx = nbx;
            by = nby;
        }
        if (okc) fines.push_back({bx, by, std::abs(m.x) == rx || std::abs(m.y) == ry});
    }
    if (fines.empty()) return r;
    // Compare at level 0 over a common region.
    int mX = 0, mY = 0;
    for (const Fine& f : fines) mX = std::max(mX, std::abs(f.x) + 2), mY = std::max(mY, std::abs(f.y) + 2);
    mX = std::min(mX, C[0].w / 3);
    mY = std::min(mY, C[0].h / 3);
    double best = 1e30;
    const Fine* bf = nullptr;
    for (const Fine& f : fines) {
        if (std::abs(f.x) + 1 > mX || std::abs(f.y) + 1 > mY) continue;
        // Near-ties (< 2 %) go to the smaller shift.
        const double c = cost(P[0], C[0], f.x, f.y, mX, mY) * (1.0 + 0.02 * std::hypot(f.x, f.y) / w);
        if (c < best) best = c, bf = &f;
    }
    if (!bf) return r;
    const int bx = bf->x, by = bf->y;
    double cx[3], cy[3];
    for (int k = -1; k <= 1; ++k) {
        cx[k + 1] = cost(P[0], C[0], bx + k, by, mX, mY);
        cy[k + 1] = cost(P[0], C[0], bx, by + k, mX, mY);
    }
    r.dx = bx + parabola(cx[0], cx[1], cx[2]);
    r.dy = by + parabola(cy[0], cy[1], cy[2]);
    // A good match leaves little residual relative to the image's own variance.
    const double resid = cx[1] / (2 * var);
    r.ok = !bf->edge && r.conf > 0.35 && resid < 0.5;
    return r;
}

// ---- AutoCalib --------------------------------------------------------------

void AutoCalib::reset()
{
    head_ = n_ = 0;
    calibrated_ = false;
    gx_ = gy_ = r2_ = 0;
    bestL_ = 0;
}

void AutoCalib::add(const Sample& s)
{
    // Only frames where the image moved carry information (a still image with a
    // moving mouse is a free cursor, or a menu: that is the gate's business).
    if (std::hypot(s.sx, s.sy) < kShiftNoise) return;
    ring_[head_] = s;
    head_ = (head_ + 1) % kMaxSamples;
    n_ = std::min<size_t>(n_ + 1, kMaxSamples);
    fit();
}

void AutoCalib::fit()
{
    // Recency-weighted least squares per candidate latency.
    double bestE = 1e30;
    int bL = 0;
    double bgx = 0, bgy = 0;
    for (int l = 0; l < kL; ++l) {
        double sxx = 0, sxs = 0, syy = 0, sys = 0, ss = 0;
        double w = 1;
        for (size_t k = 0; k < n_; ++k, w *= 0.995) {
            const Sample& s = ring_[(head_ + kMaxSamples - 1 - k) % kMaxSamples];
            sxx += w * s.cx[l] * s.cx[l];
            sxs += w * s.cx[l] * s.sx;
            syy += w * s.cy[l] * s.cy[l];
            sys += w * s.cy[l] * s.sy;
            ss += w * (s.sx * s.sx + s.sy * s.sy);
        }
        if (sxx <= 0) continue;
        const double gx = sxs / sxx;
        // Pitch barely exercised: assume the same scale as yaw.
        const double gy = syy > 0.05 * sxx ? sys / syy : gx;
        const double e = ss - 2 * gx * sxs + gx * gx * sxx - 2 * gy * sys + gy * gy * syy;
        if (e < bestE) bestE = e, bL = l, bgx = gx, bgy = gy;
    }
    // Quality over frames where the mouse moved enough to matter.
    double res = 0, tot = 0;
    int nm = 0;
    for (size_t k = 0; k < n_; ++k) {
        const Sample& s = ring_[(head_ + kMaxSamples - 1 - k) % kMaxSamples];
        const double px = bgx * s.cx[bL], py = bgy * s.cy[bL];
        if (std::hypot(px, py) < kShiftNoise) continue;
        ++nm;
        res += (s.sx - px) * (s.sx - px) + (s.sy - py) * (s.sy - py);
        tot += s.sx * s.sx + s.sy * s.sy;
    }
    bestL_ = bL;
    gx_ = bgx;
    gy_ = bgy;
    r2_ = tot > 0 ? 1.0 - res / tot : 0;
    calibrated_ = nm >= kMinSamples && r2_ >= kMinR2 && gx_ != 0;
}

// ---- controller -------------------------------------------------------------

void LateWarpController::resetAll()
{
    calib_.reset();
    prevLuma_.clear();
    prevIdx_ = ~uint64_t(0);
    for (auto& r : recs_) r.idx = ~uint64_t(0);
    unlock();
}

void LateWarpController::unlock()
{
    if (locked_) ++unlocks;
    locked_ = false;
    confirms_ = 0;
}

void LateWarpController::beginFrame(uint64_t idx, int64_t tNs, uint32_t buttons, int64_t wheel)
{
    // Right / middle button or wheel: the game may have changed between free
    // cursor and camera control (or zoom): re-confirm from the image.
    if (haveInput_ && p_.gate != 2 && (((buttons ^ lastButtons_) & 0x6u) || wheel != lastWheel_)) unlock();
    lastButtons_ = buttons;
    lastWheel_ = wheel;
    haveInput_ = true;

    FrameRec& r = recs_[idx % kRecs];
    r.idx = idx;
    r.t = tNs;
    int64_t ts[AutoCalib::kL];
    for (int l = 0; l < AutoCalib::kL; ++l) ts[l] = tNs - int64_t(AutoCalib::latencyOf(l) * 1e6);
    MotionHistory::Sample s[AutoCalib::kL];
    hist_->atMany(ts, s, AutoCalib::kL);
    for (int l = 0; l < AutoCalib::kL; ++l) {
        r.cx[l] = s[l].x;
        r.cy[l] = s[l].y;
    }
}

bool LateWarpController::gains(double width, double height, double* gx, double* gy) const
{
    if (p_.calib == 0) {
        if (!calib_.calibrated()) return false;
        *gx = calib_.gainX();
        *gy = calib_.gainY();
        return true;
    }
    if (width <= 0) return false;
    // Manual: content moves by -f*tan(angle); linear in counts for small angles.
    const double half = std::tan(rad(std::clamp(p_.fovDeg, 1.0, 179.0)) * 0.5);
    const double fOverW = p_.fovVertical ? 0.5 * (height / width) / half : 0.5 / half;
    *gx = -fOverW * rad(p_.sens * p_.yawDegPerCount);
    *gy = -fOverW * rad(p_.sens * p_.pitchDegPerCount) * (p_.invertY ? -1.0 : 1.0);
    return true;
}

double LateWarpController::windowMs(double presentIntervalS) const
{
    if (p_.calib != 0 && p_.latencyMs >= 0) return p_.latencyMs;
    if (calib_.calibrated()) return calib_.latencyMs();
    return p_.calib != 0 ? 0.5 * presentIntervalS * 1000.0 : 0.0;
}

void LateWarpController::addLuma(uint64_t idx, const float* luma, int w, int h)
{
    const FrameRec& cur = recs_[idx % kRecs];
    if (cur.idx != idx) return;
    if (w != prevW_ || h != prevH_) {
        calib_.reset();
        prevLuma_.clear();
        unlock();
    }
    const bool havePrev = !prevLuma_.empty() && prevIdx_ < idx && idx - prevIdx_ < kRecs &&
                          recs_[prevIdx_ % kRecs].idx == prevIdx_;
    if (havePrev) {
        const Shift sh = estimateShift(prevLuma_.data(), luma, w, h, w / 5);
        if (sh.identical) {
            ++identical;  // repeated game frame: compare the next one against the last distinct one
            return;
        }
        const FrameRec& prev = recs_[prevIdx_ % kRecs];
        if (sh.ok) {
            ++measured;
            AutoCalib::Sample s;
            for (int l = 0; l < AutoCalib::kL; ++l) {
                s.cx[l] = float(cur.cx[l] - prev.cx[l]);
                s.cy[l] = float(cur.cy[l] - prev.cy[l]);
            }
            s.sx = float(sh.dx / w);
            s.sy = float(sh.dy / w);
            calib_.add(s);

            // Gate: does the image follow the mouse?
            double gx, gy;
            if (gains(double(w), double(h), &gx, &gy)) {
                int l = calib_.calibrated() ? calib_.bestL() : -1;
                if (l < 0) {
                    const double ms = p_.latencyMs >= 0 ? p_.latencyMs : 8.0;
                    l = std::clamp(int(std::lround(ms / AutoCalib::kStepMs)), 0, AutoCalib::kL - 1);
                }
                const double px = gx * s.cx[l], py = gy * s.cy[l];
                const double pp = px * px + py * py;
                if (std::sqrt(pp) >= 2.5 * AutoCalib::kShiftNoise) {
                    const double ratio = (s.sx * px + s.sy * py) / pp;
                    if (ratio >= 0.4 && ratio <= 2.5) {
                        if (++confirms_ >= 2) locked_ = true;
                    } else if (ratio < 0.2) {
                        unlock();
                    }
                }
            }
        } else {
            ++rejected;  // scene cut, flat image, too fast: no sample, gate unchanged
        }
    }
    prevLuma_.assign(luma, luma + size_t(w) * h);
    prevW_ = w;
    prevH_ = h;
    prevIdx_ = idx;
}

WarpDecision LateWarpController::decide(int64_t nowNs, double width, double height, double presentIntervalS) const
{
    WarpDecision d;
    double gx, gy;
    if (!hist_ || !gains(width, height, &gx, &gy)) return d;
    const bool rmb = (lastButtons_ & 0x2u) != 0;
    if (p_.gate == 0 && !locked_) return d;
    if (p_.gate == 2 && !rmb) return d;
    d.windowMs = std::clamp(windowMs(presentIntervalS), 0.0, 100.0);
    if (d.windowMs <= 0) return d;
    const auto cur = hist_->latest();
    const auto then = hist_->at(nowNs - int64_t(d.windowMs * 1e6));
    const double cx = double(cur.x - then.x), cy = double(cur.y - then.y);
    if (cx == 0 && cy == 0) return d;
    const double sx = gx * cx * p_.strength, sy = gy * cy * p_.strength;  // width fractions
    const double half = std::tan(rad(std::clamp(p_.fovDeg, 1.0, 179.0)) * 0.5);
    const double fOverW = p_.fovVertical ? 0.5 * (height / width) / half : 0.5 / half;
    const double m = std::max(0.0, p_.maxDeg);
    d.yawDeg = std::clamp(std::atan(-sx / fOverW) * 180.0 / kPi, -m, m);
    d.pitchDownDeg = std::clamp(std::atan(-sy / fOverW) * 180.0 / kPi, -m, m);
    d.warp = d.yawDeg != 0 || d.pitchDownDeg != 0;
    return d;
}

}  // namespace refrakt::latewarp
