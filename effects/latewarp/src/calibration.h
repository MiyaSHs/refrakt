// SPDX-License-Identifier: MIT-0
// late_warp auto calibration and capture gating. Pure, no Vulkan (unit tested
// in tests/test_latewarp.cpp with a synthetic game).
//
// Why: a fixed "counts -> degrees" guess plus "the motion of the last present
// interval" over-shifts badly in post mode (2026-12-10, Roblox/Sober: the game
// runs at 240 fps, so the composited frame already contains most of the last
// 16.7 ms of mouse motion), and warping while the game shows a free cursor is
// plain wrong. Instead the controller watches the frames themselves:
//
//  * estimateShift() measures the global image translation between two
//    consecutive low-res luma frames (the GPU writes a ~192 px wide copy).
//  * AutoCalib fits  shift = gain * (mouse counts in [t_prev - L, t - L])  over
//    the last few seconds, for every candidate latency L (0..100 ms), and keeps
//    the best L and gain. L is the time from the mouse motion to the frame that
//    shows it, measured at the same point where the warp runs, so the warp
//    applies exactly the counts of [now - L, now]: the motion the frame does
//    not show yet.
//  * Gating: the warp only runs while recent frames confirm that the image
//    follows the mouse (cursor captured). A frame where the mouse moved but the
//    image did not (free cursor, menu) turns it off at once; so does a right /
//    middle button or wheel change (Roblox: right-drag turns the camera, the
//    wheel zooms into first person), until frames confirm it again.
#pragma once

#include "motion_history.h"

#include <cstdint>
#include <vector>

namespace refrakt::latewarp {

// ---- image motion -----------------------------------------------------------

struct Shift {
    bool ok = false;         // confident match
    bool identical = false;  // frames are the same (repeated game frame)
    double dx = 0, dy = 0;   // content moved by (dx, dy) pixels from prev to cur
    double conf = 0;         // 0..1
};
// prev/cur: w*h luma (row-major). maxShift: search range in level-0 pixels
// (coarse-to-fine, so large ranges stay cheap).
Shift estimateShift(const float* prev, const float* cur, int w, int h, int maxShift);

// ---- calibration ------------------------------------------------------------

class AutoCalib {
public:
    static constexpr int kL = 51;            // latency candidates
    static constexpr double kStepMs = 2.0;   // 0, 2, ..., 100 ms
    static constexpr int kMaxSamples = 360;  // ~6 s of moving frames at 60 Hz
    static double latencyOf(int i) { return i * kStepMs; }

    struct Sample {
        float cx[kL], cy[kL];  // mouse counts between the two frames, per L
        float sx, sy;          // measured shift, fraction of the frame width
    };
    void add(const Sample& s);
    void reset();

    bool calibrated() const { return calibrated_; }
    double gainX() const { return gx_; }  // width fraction per count (normally < 0)
    double gainY() const { return gy_; }
    double latencyMs() const { return latencyOf(bestL_); }
    int bestL() const { return bestL_; }
    double r2() const { return r2_; }
    int samples() const { return int(n_); }

    // Thresholds (width fractions / counts).
    static constexpr double kShiftNoise = 0.0012;  // ~4.6 px at 4K
    static constexpr int kMinSamples = 12;
    static constexpr double kMinR2 = 0.6;

private:
    void fit();
    std::vector<Sample> ring_ = std::vector<Sample>(kMaxSamples);
    size_t head_ = 0, n_ = 0;
    bool calibrated_ = false;
    double gx_ = 0, gy_ = 0, r2_ = 0;
    int bestL_ = 0;
};

// ---- controller -------------------------------------------------------------

struct ControllerParams {
    // 0 = auto (gain + latency measured from the image), 1 = manual
    // (fov/sens/yaw/pitch; latency measured when possible, else latencyMs or
    // half a present interval).
    int calib = 0;
    // 0 = auto (warp only while frames confirm that the image follows the
    // mouse), 1 = always, 2 = only while the right button is held (and
    // confirmed).
    int gate = 0;
    double strength = 1.0;
    double fovDeg = 90;
    bool fovVertical = false;
    double sens = 1, yawDegPerCount = 0.022, pitchDegPerCount = 0.022;
    bool invertY = false;
    double latencyMs = -1;  // manual window; -1 = measured / fallback
    double maxDeg = 2.5;    // clamp
};

struct WarpDecision {
    bool warp = false;
    double yawDeg = 0, pitchDownDeg = 0;
    double windowMs = 0;
};

class LateWarpController {
public:
    explicit LateWarpController(const MotionHistory* hist) : hist_(hist) {}

    // Every composited/presented frame, at record time. buttons: ReShade mouse
    // button bits (1 = right, 2 = middle); wheel: cumulative steps.
    void beginFrame(uint64_t idx, int64_t tNs, uint32_t buttons, int64_t wheel);
    // Low-res luma of frame idx (any time later, in frame order).
    void addLuma(uint64_t idx, const float* luma, int w, int h);
    // What to warp the frame being recorded (call after beginFrame).
    WarpDecision decide(int64_t nowNs, double width, double height, double presentIntervalS) const;

    void setParams(const ControllerParams& p) { p_ = p; }
    const ControllerParams& params() const { return p_; }
    const AutoCalib& calib() const { return calib_; }
    bool locked() const { return locked_; }
    void resetAll();  // new resolution / swapchain

    // Debug counters.
    uint64_t measured = 0, identical = 0, rejected = 0, unlocks = 0;

private:
    struct FrameRec {
        uint64_t idx = ~uint64_t(0);
        int64_t t = 0;
        int64_t cx[AutoCalib::kL], cy[AutoCalib::kL];
    };
    // Predicted shift (width fractions) for counts (cx, cy) with the current
    // gain (auto or manual); false if no gain is known.
    bool gains(double width, double height, double* gx, double* gy) const;
    double windowMs(double presentIntervalS) const;
    void unlock();

    const MotionHistory* hist_;
    ControllerParams p_;
    AutoCalib calib_;
    static constexpr int kRecs = 32;
    FrameRec recs_[kRecs];
    // Last distinct frame (repeats are skipped).
    std::vector<float> prevLuma_;
    int prevW_ = 0, prevH_ = 0;
    uint64_t prevIdx_ = ~uint64_t(0);
    double lastW_ = 0, lastH_ = 0;  // full-res size seen by decide()
    bool locked_ = false;
    int confirms_ = 0;
    uint32_t lastButtons_ = 0;
    int64_t lastWheel_ = 0;
    bool haveInput_ = false;
};

}  // namespace refrakt::latewarp
