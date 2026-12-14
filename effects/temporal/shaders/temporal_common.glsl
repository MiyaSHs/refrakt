// SPDX-License-Identifier: MIT-0
// Shared bindings and helpers of the temporal effects (taa, stabilize).
// Must match src/temporal_logic.h (TemporalPush, PushFlags).

#define FLAG_RESET      1u
#define FLAG_HAS_MOTION 2u
#define FLAG_HAS_CONF   4u
#define FLAG_HAS_HUD    8u
#define FLAG_HUD_BYPASS 16u
#define FLAG_SHARPEN    32u
#define FLAG_DEPTH_DILATE 64u   // uDepth bound and depth dilation of the motion on
#define FLAG_REFINE     128u    // taa: +-1 px history-alignment search

layout(local_size_x = 8, local_size_y = 8) in;

layout(set = 0, binding = 0, rgba16f) uniform readonly image2D uColor;     // current frame
layout(set = 0, binding = 1) uniform sampler2D uHistory;                    // last result
layout(set = 0, binding = 2, rgba16f) uniform writeonly image2D uHistoryOut;// this result
layout(set = 0, binding = 3) uniform sampler2D uMotion;      // RG px offset to previous frame
layout(set = 0, binding = 4) uniform sampler2D uConfidence;  // R 0..1
layout(set = 0, binding = 5) uniform sampler2D uHudMask;     // R 1 = static overlay
layout(set = 0, binding = 6) uniform sampler2D uDepth;       // R inverse depth (1 = near), optional

layout(push_constant) uniform PC {
  vec2 size; vec2 invSize; uint frame; uint flags; float p[8];
} pc;

uint debugView() { return (pc.flags >> 8u) & 15u; }
bool hasFlag(uint f) { return (pc.flags & f) != 0u; }

vec3 rgbToYCoCg(vec3 c) {
  return vec3(dot(c, vec3(0.25, 0.5, 0.25)), dot(c, vec3(0.5, 0.0, -0.5)),
              dot(c, vec3(-0.25, 0.5, -0.25)));
}
vec3 yCoCgToRgb(vec3 c) {
  float t = c.x - c.z;
  return vec3(t + c.y, c.x + c.z, t - c.y);
}

// 10x10 tile of the current frame in YCoCg (8x8 group + 1 px border).
shared vec3 sTile[10][10];

void loadTile() {
  ivec2 base = ivec2(gl_WorkGroupID.xy) * 8 - 1;
  ivec2 maxc = ivec2(pc.size) - 1;
  for (uint i = gl_LocalInvocationIndex; i < 100u; i += 64u) {
    ivec2 o = ivec2(int(i % 10u), int(i / 10u));
    ivec2 c = clamp(base + o, ivec2(0), maxc);
    sTile[o.y][o.x] = rgbToYCoCg(max(imageLoad(uColor, c).rgb, vec3(0.0)));
  }
  barrier();
}

// Depth-aware motion dilation (FSR2 style): use the motion vector of the nearest
// pixel (largest inverse depth) of the 3x3 neighbourhood, steps = max(1 output px,
// 1 depth texel). Keeps the centre unless a neighbour is clearly nearer (no jitter
// on flat depth). Silhouettes then carry the foreground motion, so history behind
// a moving edge is fetched from where the edge was. Mirrors dilatePick() in
// src/temporal_logic.h.
#define DILATE_EPS 0.01
vec2 dilatedMotionUv(vec2 uv) {
  if (!hasFlag(FLAG_DEPTH_DILATE)) return uv;
  vec2 st = max(pc.invSize, 1.0 / vec2(textureSize(uDepth, 0)));
  float c = textureLod(uDepth, uv, 0.0).r;
  float best = c + DILATE_EPS;
  vec2 bestUv = uv;
  for (int y = -1; y <= 1; ++y)
    for (int x = -1; x <= 1; ++x) {
      if (x == 0 && y == 0) continue;
      vec2 q = uv + vec2(x, y) * st;
      float d = textureLod(uDepth, q, 0.0).r;
      if (d > best) { best = d; bestUv = q; }
    }
  return bestUv;
}

// Reprojected previous position (uv) for pixel p; motion is in full-res pixels.
vec2 reprojectUv(ivec2 p, float motionScale, out vec2 mvPx) {
  vec2 uv = (vec2(p) + 0.5) * pc.invSize;
  mvPx = hasFlag(FLAG_HAS_MOTION) ? textureLod(uMotion, dilatedMotionUv(uv), 0.0).rg * motionScale
                                  : vec2(0.0);
  return uv + mvPx * pc.invSize;
}

float hudAt(vec2 uv) {
  return hasFlag(FLAG_HAS_HUD) ? clamp(textureLod(uHudMask, uv, 0.0).r, 0.0, 1.0) : 0.0;
}

// Bicubic Catmull-Rom history fetch using 5 bilinear taps (corner taps dropped).
vec3 sampleHistoryCatmullRom(vec2 uv) {
  vec2 sp = uv * pc.size;
  vec2 tc = floor(sp - 0.5) + 0.5;
  vec2 f = sp - tc;
  vec2 f2 = f * f, f3 = f2 * f;
  vec2 w0 = -0.5 * f3 + f2 - 0.5 * f;
  vec2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
  vec2 w2 = -1.5 * f3 + 2.0 * f2 + 0.5 * f;
  vec2 w3 = 0.5 * f3 - 0.5 * f2;
  vec2 w12 = w1 + w2;
  vec2 t0 = (tc - 1.0) * pc.invSize;
  vec2 t3 = (tc + 2.0) * pc.invSize;
  vec2 t12 = (tc + w2 / w12) * pc.invSize;
  float a = w12.x * w0.y, b = w0.x * w12.y, c = w12.x * w12.y, d = w3.x * w12.y, e = w12.x * w3.y;
  vec3 s = textureLod(uHistory, vec2(t12.x, t0.y), 0.0).rgb * a
         + textureLod(uHistory, vec2(t0.x, t12.y), 0.0).rgb * b
         + textureLod(uHistory, t12, 0.0).rgb * c
         + textureLod(uHistory, vec2(t3.x, t12.y), 0.0).rgb * d
         + textureLod(uHistory, vec2(t12.x, t3.y), 0.0).rgb * e;
  return max(s / (a + b + c + d + e), vec3(0.0));
}

bool offscreen(vec2 uv) { return any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))); }
