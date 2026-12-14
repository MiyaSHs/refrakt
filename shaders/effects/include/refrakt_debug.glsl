// SPDX-License-Identifier: MIT-0
// Shared placement logic for the debug_* views: fullscreen or picture-in-picture.
// Convention: p0 layout (0 fullscreen, 1 picture-in-picture), p1 PiP size
// (fraction of the frame width/height), p2 PiP corner (0 top-right,
// 1 top-left, 2 bottom-right, 3 bottom-left).
#ifndef REFRAKT_DEBUG_GLSL
#define REFRAKT_DEBUG_GLSL

// True if this pixel shows the debug view; suv = uv of the whole frame to show.
// border = true on the 2 px frame around a PiP.
bool rfx_debug_place(ivec2 px, vec2 uv, out vec2 suv, out bool border)
{
    border = false;
    suv = uv;
    if (pc.p[0] < 0.5) return true;
    vec2 sz = pc.size;
    vec2 box = sz * clamp(pc.p[1], 0.1, 0.9);
    float m = floor(sz.y * 0.02);
    int corner = int(pc.p[2] + 0.5);
    vec2 o;
    o.x = (corner == 1 || corner == 3) ? m : sz.x - m - box.x;
    o.y = (corner >= 2) ? sz.y - m - box.y : m;
    vec2 p = vec2(px) + 0.5 - o;
    if (any(lessThan(p, vec2(-2.0))) || any(greaterThan(p, box + 2.0))) return false;
    if (any(lessThan(p, vec2(0.0))) || any(greaterThan(p, box))) { border = true; return true; }
    suv = p / box;
    return true;
}

// Simple rainbow-ish ramp: dark blue -> cyan -> green -> yellow -> red.
vec3 rfx_ramp(float t)
{
    t = clamp(t, 0.0, 1.0) * 4.0;
    const vec3 k[5] = vec3[5](vec3(0.05, 0.05, 0.35), vec3(0.0, 0.7, 0.9), vec3(0.2, 0.85, 0.2),
                              vec3(0.95, 0.9, 0.1), vec3(0.85, 0.1, 0.05));
    int i = min(int(t), 3);
    return mix(k[i], k[i + 1], smoothstep(0.0, 1.0, t - float(i)));
}

vec3 rfx_hsv2rgb(vec3 c)
{
    vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
}

#endif
