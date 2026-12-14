// SPDX-License-Identifier: MIT-0
// Working space <-> display-referred helpers for the dlss5 shaders
// (same conventions as shaders/effects/include/refrakt_common.glsl).
layout(constant_id = 100) const int RFX_WORKING_SPACE = 0;
const float PAPER_WHITE = 2.5375;  // 203 nits in scRGB units

vec3 srgb_to_linear(vec3 c)
{
    c = max(c, vec3(0.0));
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}
vec3 linear_to_srgb(vec3 c)
{
    c = max(c, vec3(0.0));
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}
vec3 to_display(vec3 c) { return RFX_WORKING_SPACE == 1 ? linear_to_srgb(c / PAPER_WHITE) : c; }
vec3 from_display(vec3 c) { return RFX_WORKING_SPACE == 1 ? srgb_to_linear(c) * PAPER_WHITE : c; }
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
