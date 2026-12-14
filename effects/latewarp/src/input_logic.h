// SPDX-License-Identifier: MIT-0
// Pure logic for the shared evdev input reader (no I/O): mouse device filter,
// "most active mouse" picker, Linux key/button codes -> ReShade (Windows VK)
// codes. Unit tested in tests/test_latewarp.cpp.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace refrakt::input {

// [input] mouse = auto | all | <name substring>[, <substring> ...]
//   auto: every mouse is opened, but only the most active one feeds motion
//   all:  every mouse feeds motion (summed; the old behaviour)
//   names: only mice whose evdev name contains one of the substrings
//          (case-insensitive) are opened; their motion is summed.
struct MouseFilter {
    enum Mode { Auto, All, Names } mode = Auto;
    std::vector<std::string> names;  // lower-case
    static MouseFilter parse(const std::string& spec);
    bool admits(const std::string& deviceName) const;  // open this device at all?
    bool operator==(const MouseFilter&) const = default;
};

// Auto mode: picks the device that moves the most. Each motion report adds 1
// to the device's score, scores decay with a 1 s time constant. The selected
// device keeps the lead unless it has been idle for > 250 ms and another device
// is moving, or another device's score is 4x higher (and > 20).
class ActivityPicker {
public:
    // Returns true if the report from `dev` should be used.
    bool report(int dev, int64_t tNs);
    int selected() const { return sel_; }
    void forget(int dev);

private:
    struct Entry {
        int dev;
        double score;
        int64_t t;
    };
    Entry& entry(int dev, int64_t tNs);
    std::vector<Entry> e_;
    int sel_ = -1;
    int64_t selLast_ = 0;
};

// Linux KEY_* code -> Windows virtual-key code (what .fx `source = "key"` uses),
// 0 if unmapped.
int linuxKeyToVk(int code);
// Linux BTN_LEFT.. -> ReShade mouse button index 0..4, -1 if not a mouse button.
int linuxButtonToFx(int code);

// Clamped absolute cursor estimate from relative counts (post mode has no real
// cursor position). Starts in the image centre.
struct CursorEstimate {
    float x = -1, y = -1;
    int64_t lastX = 0, lastY = 0;
    bool init = false;
    void update(int64_t cumX, int64_t cumY, uint32_t width, uint32_t height);
};

}  // namespace refrakt::input
