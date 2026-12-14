// SPDX-License-Identifier: MIT-0
#include "input_feed.h"

#include <refrakt/log.h>

#if defined(REFRAKT_HAVE_INPUT)
#include "input_evdev.h"
#endif
#if defined(REFRAKT_HAVE_INPUT) && defined(REFRAKT_HAVE_FX)
#include <refrakt_fx/compiler.h>
#endif

#include <atomic>
#include <mutex>
#include <string>

namespace refrakt::layer {

namespace {

[[maybe_unused]] std::string sectionValue(const refrakt::Config& c, const char* key, const char* def)
{
    auto s = c.sections.find("input");
    if (s == c.sections.end()) return def;
    auto it = s->second.find(key);
    return it == s->second.end() ? std::string(def) : it->second;
}

[[maybe_unused]] bool isOff(const std::string& v)
{
    return v == "off" || v == "false" || v == "0" || v == "no";
}

#if defined(REFRAKT_HAVE_INPUT) && defined(REFRAKT_HAVE_FX)
std::mutex g_mtx;
bool g_held = false, g_heldKeys = false;
std::atomic<bool> g_want{false};
bool g_wantKeys = false;
input::CursorEstimate g_cursor;
int64_t g_lastWheel = 0;
bool g_haveWheel = false;
#endif

}  // namespace

void applyInputConfig([[maybe_unused]] const refrakt::Config& c)
{
#if defined(REFRAKT_HAVE_INPUT)
    input::Config ic;
    ic.mouse = input::MouseFilter::parse(sectionValue(c, "mouse", "auto"));
    input::configure(ic);
#endif
#if defined(REFRAKT_HAVE_INPUT) && defined(REFRAKT_HAVE_FX)
    bool haveFx = false;
    for (auto& e : c.chain) haveFx |= e.rfind("fx:", 0) == 0;
    const bool want = c.enabled && haveFx && !isOff(sectionValue(c, "fx", "on"));
    const bool wantKeys = want && !isOff(sectionValue(c, "keyboard", "on"));
    std::lock_guard lk(g_mtx);
    g_wantKeys = wantKeys;
    g_want = want;
    // Acquire happens lazily in feedFxInput (only processes that really record
    // frames read input); release right away.
    if (g_held && (!want || wantKeys != g_heldKeys)) {
        input::release(g_heldKeys);
        g_held = false;
        refrakt::fx::setInputState({});
    }
#endif
}

void feedFxInput([[maybe_unused]] uint64_t frameIndex, [[maybe_unused]] VkExtent2D ext)
{
#if defined(REFRAKT_HAVE_INPUT) && defined(REFRAKT_HAVE_FX)
    if (!g_want.load(std::memory_order_relaxed)) return;
    input::Snapshot s;
    refrakt::fx::InputState st;
    {
        std::lock_guard lk(g_mtx);
        if (!g_want) return;
        if (!g_held) {
            input::acquire(g_wantKeys);
            g_held = true;
            g_heldKeys = g_wantKeys;
            g_haveWheel = false;
            log(Level::Info, "input: feeding .fx mouse%s uniforms from evdev", g_heldKeys ? "/key" : "");
        }
        input::snapshot(s);
        g_cursor.update(s.relX, s.relY, ext.width, ext.height);
        st.mouseX = g_cursor.x;
        st.mouseY = g_cursor.y;
        // fx accumulates wheelDelta until a frame consumes it: hand over only the new steps.
        st.wheelDelta = g_haveWheel ? float(s.wheel - g_lastWheel) : 0.f;
        g_lastWheel = s.wheel;
        g_haveWheel = true;
    }
    for (int b = 0; b < 5; ++b) st.mouse[b] = (s.buttons >> b) & 1u;
    for (int k = 0; k < 256; ++k) st.keys[k] = (s.keys[k >> 6] >> (k & 63)) & 1u;
    refrakt::fx::setInputState(st);
#endif
}

}  // namespace refrakt::layer
