// SPDX-License-Identifier: MIT-0
// Shared by depth_tstats.comp / depth_tsolve.comp / depth_tblend.comp: the
// depth provider's temporal filter at model resolution (`[depth] temporal`).
// NumPy reference: tools/depth-flicker/temporal_ref.py (keep in sync).
#ifndef DEPTH_TCOMMON_GLSL
#define DEPTH_TCOMMON_GLSL

layout(push_constant) uniform PC {
  ivec2 lowSize;
  ivec2 fullSize;   // motion provider resolution (= working resolution)
  float strength;   // max history weight
  float colorTol;   // max-channel colour difference where history starts to fade
  float depthTol;   // aligned |cur - hist| where history starts to fade
  float gradTol;    // depth gradient above which a pixel is not used for alignment
  float robust;     // Cauchy scale of alignment residuals
  float damp;       // pull of (a, b) towards (1, 0)
  float minStable;  // stable fraction below which the frame counts as a cut
  float maxCount;
  uint hasMotion;
  uint hasConf;
  uint reset;
  uint groups;      // number of tstats workgroups (partials)
} pc;

// params[0] a, [1] b, [2] cut (this result), [3] stable fraction (debug);
// partials from kPartialBase, 8 floats per tstats workgroup.
const uint kPartialBase = 8u;

layout(set = 0, binding = 0) uniform sampler2D uCur;     // R16F normalised inverse depth (new result)
layout(set = 0, binding = 1) uniform sampler2D uGuide;   // RGBA8 colour the new result was computed from
layout(set = 0, binding = 2) uniform sampler2D uHist;    // RG16F previous output: r depth, g sample count
layout(set = 0, binding = 3) uniform sampler2D uHGuide;  // RGBA8 colour of the previous result
layout(set = 0, binding = 4) uniform sampler2D uMotion;  // RG px offset to the previous frame (working res)
layout(set = 0, binding = 5) uniform sampler2D uConf;    // R motion confidence
layout(std430, set = 0, binding = 6) buffer Params { float v[]; } uParams;
layout(set = 0, binding = 7, rg16f) uniform writeonly image2D uOut;

struct Reproj {
  float hist;    // reprojected history depth
  float count;   // reprojected sample count (0 = no history)
  float agreeC;  // colour agreement x inside x motion confidence, 0..1
};

Reproj reproject(ivec2 p) {
  vec2 inv = 1.0 / vec2(pc.lowSize);
  vec2 mv = vec2(0.0);
  float conf = 1.0;
  if (pc.hasMotion != 0u) {
    ivec2 f = clamp(ivec2((vec2(p) + 0.5) * vec2(pc.fullSize) * inv), ivec2(0), pc.fullSize - 1);
    mv = texelFetch(uMotion, f, 0).rg * vec2(pc.lowSize) / vec2(pc.fullSize);
    if (pc.hasConf != 0u) conf = clamp(texelFetch(uConf, f, 0).r, 0.0, 1.0);
  }
  vec2 q = vec2(p) + mv;  // previous-frame pixel (index space)
  bool inside = all(greaterThanEqual(q, vec2(-0.5))) && all(lessThanEqual(q, vec2(pc.lowSize) - 0.5));
  vec2 uv = (q + 0.5) * inv;
  vec2 h = textureLod(uHist, uv, 0.0).rg;
  vec3 hg = textureLod(uHGuide, uv, 0.0).rgb;
  vec3 g = texelFetch(uGuide, p, 0).rgb;
  vec3 dc = abs(g - hg);
  float cd = max(dc.r, max(dc.g, dc.b));
  Reproj r;
  r.hist = inside ? h.r : 0.0;
  r.count = inside ? h.g : 0.0;
  r.agreeC = inside ? clamp(2.0 - cd / pc.colorTol, 0.0, 1.0) * conf : 0.0;
  return r;
}

#endif
