// SPDX-License-Identifier: MIT-0
// Swapchain <-> working-space transfer for HDR swapchains (layer copy shaders).
// kTransfer (spec constant 1): 0 none, 1 PQ/BT.2020 <-> linear scRGB, 2 scRGB (identity).
// Keep in sync with layer/src/hdr.{h,cpp}.
layout(constant_id = 1) const int kTransfer = 0;

const float PQ_M1 = 2610.0 / 16384.0;
const float PQ_M2 = 2523.0 / 4096.0 * 128.0;
const float PQ_C1 = 3424.0 / 4096.0;
const float PQ_C2 = 2413.0 / 4096.0 * 32.0;
const float PQ_C3 = 2392.0 / 4096.0 * 32.0;
const float SCRGB_PER_PQ = 10000.0 / 80.0;  // PQ 1.0 = 10000 nits, scRGB 1.0 = 80 nits

vec3 pq_decode(vec3 e)
{
    vec3 ep = pow(max(e, vec3(0.0)), vec3(1.0 / PQ_M2));
    return pow(max(ep - PQ_C1, vec3(0.0)) / (PQ_C2 - PQ_C3 * ep), vec3(1.0 / PQ_M1));
}

vec3 pq_encode(vec3 y)
{
    vec3 ym = pow(max(y, vec3(0.0)), vec3(PQ_M1));
    return pow((PQ_C1 + PQ_C2 * ym) / (1.0 + PQ_C3 * ym), vec3(PQ_M2));
}

vec3 bt2020_to_bt709(vec3 c)
{
    return vec3(dot(c, vec3(1.6605, -0.5876, -0.0728)),
                dot(c, vec3(-0.1246, 1.1329, -0.0083)),
                dot(c, vec3(-0.0182, -0.1006, 1.1187)));
}

vec3 bt709_to_bt2020(vec3 c)
{
    return vec3(dot(c, vec3(0.6274, 0.3293, 0.0433)),
                dot(c, vec3(0.0691, 0.9195, 0.0114)),
                dot(c, vec3(0.0164, 0.0880, 0.8956)));
}

vec4 swap_to_working(vec4 c)
{
    if (kTransfer == 1) c.rgb = bt2020_to_bt709(pq_decode(c.rgb)) * SCRGB_PER_PQ;
    return c;
}

vec4 working_to_swap(vec4 c)
{
    if (kTransfer == 1) c.rgb = pq_encode(max(bt709_to_bt2020(c.rgb), vec3(0.0)) / SCRGB_PER_PQ);
    return c;
}
