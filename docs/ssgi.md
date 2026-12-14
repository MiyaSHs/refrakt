<!-- SPDX-License-Identifier: MIT-0 -->
# refrakt_ssgi: combined AO + screen-space GI for AI depth and motion vectors

Status: design, being built (workflow ssgi-ai-depth, 2026-12-10). Deviations
from this design made while building are listed in "Implementation notes" at
the end; measured results are added there too.

`refrakt_ssgi` replaces `refrakt_gtao` as the AO source in presets.
`refrakt_gtao` stays registered as a fallback and as the comparison baseline.

Checks made against the tree that shaped the design:
- **No preset turns motion on.** No shipped preset has `taa` or `accumulate` in
  its chain. GTAO uses motion only if another effect already started the motion
  provider, so GTAO's temporal path is effectively off in every preset today: it
  runs 2-3 slices per frame with fixed noise and a spatial denoise only.
- **The new effect cannot copy that.** One slice per pixel per frame plus
  temporal accumulation needs motion. How it gets motion: section 5.
- **Pass limits.** PassKit allows 4 storage outputs and 8 sampled inputs per
  pass, a 128-byte push block with `p[22]`, and a maximum pass count set by
  `kit_.init(..., N)`.

---

## 1. Goals and hard limits

| Item | Target |
|---|---|
| AO-only at 4K (RTX 5060 Ti, idle GPU) | <= 1.5 ms, and no slower than `refrakt_gtao` with the same preset settings measured back-to-back |
| AO + GI at 4K | <= 3.0 ms for the effect. The motion provider's cost is reported on its own line |
| AO-only quality | At least as good as GTAO: less too-dark error against real depth, and no new flicker |
| Queue | Compute only (post mode runs on gamescope's compute-only queue: no render passes, draws or blits) |
| Licence | MIT-0 plus an SPDX header on every new file. Code may be reused only from MIT sources (already-vendored XeGTAO, FidelityFX if needed, with notices kept). Everything else is ideas only |

A 4K frame at 240 Hz is 4.2 ms. Natural costs 1.9 ms at 4K today, and GTAO is
the biggest single cost (1.8 ms measured, 3.4-3.7 ms on a shared GPU). The new
effect must undercut GTAO, not add to it.

## 2. Core algorithm: visibility-bitmask horizon search (SSILVB idea on XeGTAO structure)

One march per slice yields both AO and GI.

For each pixel P (view-space position, normal n) and each slice direction:
1. **Slice setup like XeGTAO.** Project n onto the slice plane, giving angle
   `nAng` and length `projLen`. The slice weight is `projLen`, as in GTAO.
2. **March both sides** with `steps` samples each, spaced exponentially
   (distribution power 2, as XeGTAO). Jitter the start per pixel per frame and
   rotate the slice per frame. Sample depth from the existing mip atlas
   (`gtao_prefilter.comp` layout, XeGTAO mip offset), so far steps read coarse mips.
3. **Angles per sample S.** With D = S - P: the front angle comes from D; the
   back angle from D moved away from the camera along the view ray by
   `thickness_vs` (section 6). Both map to [0,1] relative to `nAng` with a
   parameterisation **uniform in projected solid angle**: sector coordinate =
   0.5 + 0.5 sin(angle - nAng), clamped to the hemisphere. A sector's bit count
   is then already cosine-weighted, so AO = unoccluded share and GI needs no
   extra receiver cosine. Re-derived from the paper, not copied from the CDRIN code.
4. **Mask**: 32 sectors in one `uint`: `bits = rangeMask(floor(a0*32), ceil(a1*32))`,
   `newBits = bits & ~mask`, `mask |= bits`.
5. **GI (GI variant only)**: add `L(S) * w_s * bitCount(newBits)/32` where `L`
   is the source colour (section 9) at the mip matching the step distance,
   `w_s = 1 - u_s` the sample's depth reliability (section 7); at quality High
   and above an emitter term `saturate(dot(n_s, -D^))` from the packed normals
   stops back-faces from bouncing light.
6. **AO per slice** = `1 - bitCount(mask)/32`, weighted by `projLen`; GI
   normalised the same way; average over slices.

Why: one march gives AO and GI; a finite thickness lets light pass behind thin
objects (GTAO's infinitely thick horizon over-darkens them); on AI depth 28-36%
of thin structures lose their depth step, so finite thickness plus per-sample
reliability is the right model; at thickness -> infinity the result equals the
GTAO horizon result (built-in correctness test, section 18).

32 sectors are enough with jitter plus temporal accumulation. Bent normals are
left out of v1 (follow-up for specular occlusion).

### AO-only variant
One source compiled twice: `ssgi_main_gi.comp` (`#define SSGI_GI 1`) and
`ssgi_main_ao.comp` (`#define SSGI_GI 0`), both including `ssgi_main.glsl`. With
GI off: no colour, no sample normals, no radiance; prep skips the colour
downsample. This is how AO-only stays at GTAO cost or below.

## 3. Resolution and upsample

- `resolution`: 0 full, 1 half, 2 auto = half when output height > 1080 (AI
  depth carries no detail finer than one model texel, ~7 px at 4K).
- Governor: `setScaleFactor` < 0.99 forces half.
- AO and GI share one resolution (one march). Quarter-res GI: later option.
- Upsample (in the apply pass, full res): 4 half-res taps (2x2), weight =
  bilinear x `exp(-k |dz|/z)` x colour term `exp(-kc |dY|)` (GI mode only). The
  full-res guide depth is the depth provider's output, already snapped to
  colour edges by the refine stage. If every weight < 1e-3, take the nearest-z tap.

## 4. Pass layout (PassKit, compute only)

Owner `"refrakt_ssgi@<this>"`, `kit_.init(ctx, owner, 8)`; worst case 7 passes.

| # | Pass | Res | Outputs |
|---|---|---|---|
| 1 | `gtao_prefilter.comp` (reused) | full -> atlas | `zatlas` R32F (5 levels) |
| 2 | `ssgi_prep.comp` | internal | `ngu` RGBA8 (oct normal, u, edge); `catlas` RGBA16F (colour levels 0-2, GI only); `state` 1x1 ping-pong |
| 3 | `ssgi_main_{ao,gi}.comp` | internal | `raw` RGBA16F (gi.rgb, ao) |
| 4 | `ssgi_temporal.comp` | internal | `hist[cur]` RGBA16F, `meta[cur]` RG16F (view z, history length) |
| 5-6 | `ssgi_denoise.comp` x0..2 | internal | ping/pong RGBA16F |
| 7 | `ssgi_apply.comp` | full | ctx.color (in place) |

Without motion pass 4 still runs, with zero motion and strict rejection.

## 5. Motion vectors (policy)

- AO-only (Natural, Performance): motion used opportunistically (as GTAO); AO
  never forces the motion provider into the AO-only presets' budget.
- No motion: "stable mode": fixed noise, slices from the no-motion column in
  section 11 (GTAO's current behaviour).
- GI on: motion is required. `gi = 1` puts `motion` into the effect's needs so
  the provider is started (see Implementation notes: the existing
  `optionalNeeds` mechanism does this). Without motion GI runs in stable mode
  and stats get "refrakt_ssgi: GI without motion, reduced quality".
- Motion at internal res is dilated: motion of the nearest-depth pixel in the
  full-res 2x2 (half res) or 3x3 (full res) footprint (own helper in
  `ss_common.glsl`). Convention current -> previous in pixels: `puv = uv + mv / fullSize`.

## 6. Radius, thickness, scene scale

- Radius `radius x near` in pseudo view space (near = 1), default 0.35 as GTAO,
  clamped to [`min_radius_px`, `max_radius_px`] screen pixels.
- GI radius `gi_radius x radius` (default 1.5, max 2): GI stays short-range.
- Falloff relative to the radius (XeGTAO falloff range), never absolute distance.
- Thickness `thickness_vs = thickness x radius x (1 - 0.5 u_s)`; default 0.5,
  range 0..4 (4 = GTAO-like, parity test); engine depth 0.35.
- Depth ratio: `depth_ratio = 0` = auto: `clamp(0.5 / depth.2 G, 8, 60)`
  (halves the estimate like fog_depth); G = 0 -> 40; user value > 0 overrides.
- Smoothing of the ratio: a `state` texel smoothed on the GPU (no readback),
  reset on scene cuts.
- Sky: inverse depth < `sky_cutoff` (0.02) neither occludes, emits nor receives.

## 7. Normals, uncertainty and edges (prep pass)

- Normals: inverse depth pre-smoothed with a colour-guided bilateral blur
  (`normal_smooth`, auto 1.5 AI / 0.5 engine), then central differences with a
  one-sided fallback where the sides differ by > 3x. Oct-encoded in `ngu.xy`.
- Uncertainty `u`: depth.2 R at internal res -> `ngu.z` (missing = 0 = engine depth).
- Edge `e`: relative z jump > 5% to any 4-neighbour, dilated by one px -> `ngu.w`.
  AI depth: `u_eff = max(u, 0.5 e)`.
- Engine-depth detection: `depth_kind` param (0 auto = missing depth.2 means
  engine, 1 AI, 2 engine).
- Receiver normal softening: `n = normalize(mix(n, -V, 0.5 u_eff))`.
- Receiver fade `1 - confidence x smoothstep(0.1, 0.5, u_eff)` on AO and GI.
- Occluders: `u_s > 0.6` skipped completely; others thinner and their GI
  radiance x `(1 - u_s)`; `occluder_confidence` scales both.

## 8. Temporal accumulation

`HistoryTracker` (reset on cut, gap, extent, fresh images, toggle) plus a
separate GI history length. Reprojection `puv = uv + mv_dilated / fullSize`,
bilinear 2x2 history fetch with a per-tap depth test (taps that fail are
dropped, the rest renormalised). Depth tolerance
`0.05 + 0.10 u_eff + |ratio_cur/ratio_prev - 1|`; `motion.2` scales the history
weight; off-screen rejects. `n = min(n_prev w + 1, cap)`, `alpha = max(1/n, 1/cap)`,
caps `history_ao` 8, `history_gi` 24. GI history is clipped to the current 3x3
neighbourhood (variance clip, gamma 1.5) where motion > 0.5 px or the history
was partly rejected. Without motion: mv = 0, tolerance halved, caps AO 4 / GI 6.
The history stores the raw accumulated signal, not the filtered one.

## 9. GI colour source

This frame's input colour (`ctx.color`, linearised), downsampled in prep into
`catlas` levels 0-2. refrakt runs after the game lit the frame, so current
colour is already lit, with zero reprojection error. Firefly guard: source
radiance clamped to 4x paper white. `gi_bounce` (default 0) adds history GI x
albedo into the source. GI and sources fade within `edge_fade` of the border.

## 10. Composite

```
vis   = pow(saturate(ao), power)
mb    = multibounce ? Jimenez(vis, albedo) : vis
aoT   = mix(1, mb, intensity * fade)
giAdd = gi_strength * fade * albedo * GI
giAdd = giAdd * min(1, gi_max * (lum(lin) + 0.05) / max(lum(giAdd), 1e-4))
out   = lin * aoT + giAdd
```

Albedo: retinex-style `clamp(lin / max(lum(local mean), 1e-3) x 0.5, 0.02, 0.9)`,
`albedo = mix(0.5, a, gi_albedo)` (default 0.7). Defaults: `intensity` 0.5,
`gi_strength` 0.6 Realism / 1.0 Cinematic, `gi_max` 0.5. Fades: `max_depth`,
`sky_cutoff`, HUD mask, receiver uncertainty, GI edge fade. Frames that are not
R16G16B16A16_SFLOAT are skipped; HDR flag for scRGB.

## 11. Quality levels (slices x steps per side, per pixel per frame)

| quality | with motion (temporal) | without motion (stable) | GI sample-normal check |
|---|---|---|---|
| 0 Low | 1 x 4 | 2 x 3 | no |
| 1 Medium | 1 x 6 | 2 x 4 | no |
| 2 High | 2 x 6 | 3 x 4 | yes |
| 3 Ultra | 3 x 8 | 4 x 6 | yes |
| 4 Auto | High at <= 1440p, Medium above | same rule | |

## 12. Spatial denoise

Iteration 1: 3x3 edge-aware filter on AO and GI (depth tolerance 0.1 + 0.2 u,
normal `pow(max(dot,0), 8)`, colour luma in GI mode). GI gets a-trous 5-tap
cross steps 1 and 2, doubled where the history length n < 4.

## 13. Debug views (`debug`)

0 off, 1 final AO, 2 GI added light, 3 raw AO, 4 raw GI, 5 normals, 6 receiver
fade x edge, 7 history length / rejections, 8 albedo, 9 upsampled AO without
fades, 10 upsampled GI without fades.

## 14. Parameters `[effect.refrakt_ssgi]`

Mirrored exactly in `shaders/effects/effects.json` (see there for ranges):
intensity, radius, min_radius_px, max_radius_px, quality, resolution, gi,
gi_strength, gi_radius, gi_albedo, gi_max, gi_bounce, thickness, falloff, power,
multibounce, temporal, history_ao, history_gi, denoise, normal_smooth,
depth_smooth (edge-preserving depth smoothing before the atlas, as refrakt_gtao;
docs/screenspace.md "AO quality"),
confidence, occluder_confidence, depth_ratio, depth_kind, fov, max_depth,
sky_cutoff, edge_fade, respect_hud, edge_guard, depth_noise, debug.

EffectInfo: stage Scene, `needs = {depth, hud_mask, scene_cut}` plus `motion`
while `gi = 1`, `before = {fog_depth, dof, bloom, bloom_lite}`, `after = {ssao}`,
`minScale` 0.5, `importance` 35.

## 15. Presets

Done 2026-12-14 (presets rework, docs/depth-effects.md "Presets"):

| Preset | AO / GI |
|---|---|
| Natural, Bodycam | `refrakt_gtao` (contact shadows only, cheaper) |
| Performance | `refrakt_gtao` quality 1, resolution 1, denoise 1 |
| Cinematic | `refrakt_ssgi` gi 1, gi_strength 1.0, quality 4, as the optional part "Bounced light (SSGI)", on by default; `refrakt_gtao` when it is off |

Realism, Realism-DLSS5 and Cinematic-GI were merged into Natural / Cinematic.

## 16. Sources and licences

| Source | Take | Licence / use |
|---|---|---|
| GTAO paper (Jimenez 2016) | slice/horizon framework, multi-bounce fit | paper, ideas only |
| XeGTAO (Intel) | vendored helpers (view-space position, mip atlas, prefilter, noise) | MIT, notice in third_party/xegtao/ |
| SSILVB (Therrien et al. 2023) | visibility bitmask, constant thickness, AO+GI from one march | paper, ideas only; CDRIN sample code has no licence: not copied |
| UE4 SSGI / Lumen | sparse short-range GI, screen-edge fade | ideas only |
| SVGF (Schied 2017) | history length, a-trous with history-guided radius | paper, ideas only |
| FidelityFX Denoiser / CACAO (AMD) | per-tap depth-tested reprojection | MIT; re-implemented |
| Godot 4 SSIL | reuse lit colour for indirect light | MIT, ideas |
| Glamarye Fast Effects | blurred-colour albedo heuristic | MIT, ideas |
| kajiya ssgi | temporal filtering of GTAO-style GI | Apache-2.0, ideas only |
| NRD, NiceGuy, CRCGI | none / opt-in comparison only | ideas only |
| Skyrim Community Shaders SSGI, Marty RTGI/iMMERSE, qUINT MXAO, Zenteon, LumeniteFX | not opened | GPL / proprietary |

Only XeGTAO code (vendored, MIT) is in the tree; everything else is our own
MIT-0 code written from papers and ideas.

## 17. Test plan (summary)

Unit tests (quality table, resolution, ratio clamp, history caps, bitmask
reference incl. thickness >= 4 = horizon result within one sector), shader
compile, parity vs GTAO on a static frame, timings at 4K / 1080p per quality
for AO-only and AO+GI vs GTAO (interleaved, medians), before/after sheets in
`$REFRAKT_QA_DIR/ssgi/`, objective AO error vs real depth
(`tools/visual-qa/ssgi_compare.py`), temporal flicker/ghosting, post-mode
sanity, injector mode. All hidden and muted, one GPU test at a time.

## Implementation notes

Deviations from the design above, as built:

- **No new core hook.** `optionalNeeds {"motion": "gi"}` (core/chain.cpp,
  already used by other effects) starts the motion provider only while `gi = 1`
  and rebuilds the chain when that gate changes.
- **Own prefilter** (`ssgi_prefilter.comp`); `gtao_prefilter.comp` is unchanged.
  u_eff (depth.2 R; AI depth: max(u, 0.5 * edge)) is packed into the 4 low
  mantissa bits of the R32F z atlas for MIPs 0-3, so the march reads depth and
  confidence in one fetch (a separate per-sample fetch cost 0.37 ms at 4K).
  One depth.2 tap per texel. Main clamps sample MIPs to 3.
- **Normals are built in main**, not in a prep pass: 3x3 depth gradient with a
  Gaussian cross weight exp(-0.5 d^2 / sigma^2) (`normal_smooth`), one-sided
  fallback where one side differs more than 3x; no edge dilation.
  `ssgi_prep.comp` only exists for GI (colour atlas, levels 0-2, 4x paper-white
  clamp, a = luma). AO-only runs prefilter, main, denoise, apply.
- **Sectors** use a trig-free form of the cumulative cos(t-n)|sin t| (c, s of
  the slice) and rounded sector ends (not floor/ceil), which made infinite
  thickness match the GTAO horizon within 1/32 (unit test, 2000 random cases).
- **Gap filling:** consecutive samples on one side whose depth differs less than
  max(thickness, 10 % of z) also cover the angles between them, so a sparse
  march does not leave light leaking through a continuous surface.
- **GI sample normal** comes from the z gradient at the sample's MIP; samples
  with u > 0.6 neither occlude nor emit.
- **Ratio state** (auto scene scale) lives in a 1x1 RGBA16F ping-pong written by
  apply (pixel 0,0), exponential smoothing alpha 0.1 per frame.
- **Stable (no motion) sample counts** are GTAO's: 1x2, 2x2, 3x3, 4x4 slices x
  steps; temporal: 1x4, 1x6, 2x6, 3x8. No temporal pass in stable mode; the
  denoiser does more iterations instead (GI >= 3).
- **Motion dilation** uses the nearest-z texel of the 3x3 at internal res
  (`ss_dilated_motion` in ss_common.glsl).
- **gi_bounce** reads last frame's history without reprojection (small, slow
  term; reprojection was not worth a pass).
- **Engine depth** (`depth_kind = 2` / real depth): depth.2 is ignored and
  thickness defaults to 0.35 unless set.
- `REFRAKT_SS_PROFILE=1` logs per-pass GPU ms (median / p10 over 240 frames)
  for all PassKit effects.

## Results (2026-12-10, RTX 5060 Ti shared with depth training: noisy)

GPU ms, cp2077 frame, AI depth, interleaved runs, sum of per-pass p10
(REFRAKT_SS_PROFILE). Quality 4 = auto (high up to 1440p, medium above).

| quality | 1080p GTAO | 1080p ssgi AO | 1080p ssgi AO+GI | 4K GTAO | 4K ssgi AO | 4K ssgi AO+GI |
|---|---|---|---|---|---|---|
| 0 low    | 0.28 | 0.54 | 1.41 | 0.58 | 0.88 | 2.21 |
| 1 medium | 0.36 | 0.69 | 1.88 | 0.65 | 1.03 | 2.38 |
| 2 high   | 0.52 | 1.04 | 2.76 | 0.82 | 1.40 | 3.79 |
| 3 ultra  | 1.17 | n/a  | 4.40 | 1.47 | 1.85 | 4.98 |
| 4 auto   | 0.52 | 1.04 | 3.52 | 0.65 | 1.03 | 2.47 |

Motion vectors (only with gi = 1): 0.34 ms at 1080p, 1.3 ms at 4K (median, noisy).
Gates: AO-only at 4K is under 1.5 ms (passes) but about 1.6x GTAO (fails
"not slower than GTAO"). AO+GI at 4K auto is 2.5 ms (passes the 3 ms gate).
At 1080p ssgi runs at full res, so AO+GI costs more at 1080p than at 4K.

AI depth vs real engine depth, 5 frames (TF2 x2, GMod, Cyberpunk, Palworld),
1080p, same effect on both depths (tools/visual-qa/ssgi_compare.py), AO in
points (0-100):

| | mean error | >15 too dark | >15 too light | near edges | flat |
|---|---|---|---|---|---|
| GTAO (power 2.2) | 9.1 | 9.6 % | 9.0 % | 23.2 | 7.7 |
| ssgi AO (power 1, default) | 5.7 | 4.4 % | 6.4 % | 15.5 | 4.7 |
| ssgi AO (power 2.2, as dark as GTAO) | 10.1 | 8.8 % | 10.2 % | 24.1 | 8.5 |
| ssgi AO, confidence 1 | 5.6 | 3.7 % | 6.8 % | 15.9 | 4.5 |

At equal darkness ssgi AO is as close to the real-depth result as GTAO (10.1
vs 9.1 points); the default is lighter, which halves the error. Confidence 1
cuts too-dark errors by a sixth. With thickness 4 (near GTAO's infinite
thickness) ssgi AO is within 2-4 points of GTAO on every frame (parity check).
GI on AI depth differs from GI on real depth by 1-6x its own (very small)
mean brightness: the added light is mostly self-lighting of textured flat
surfaces from AI-depth bumps (TF2 map board), not real bounce. GI is weak
on these frames either way.

Sheets: $REFRAKT_QA_DIR/ssgi/ (sheet_1920x1080.jpg, sheet_3840x2160.jpg,
per-frame centre crops).

## AO halos (2026-12-13)

The march has the far-side silhouette guard (`edge_guard`, flag 2048, on by
default for both depth kinds) and the inverse-depth centre bias
(`depth_noise`, auto 0.005 on AI depth; it takes push slot p6, the MIP
sampling offset is now the shader constant 3.30) described in
docs/screenspace.md "AO halos". With GI on, a guarded side also stops
gathering light beyond the silhouette.

## Review fixes (2026-12-11)

Changes after the code and visual reviews:

- **Presets back on `refrakt_gtao`** (revert of 88be634): AO-only is still
  slower than GTAO, and GI is not yet worth its cost on AI depth. `refrakt_ssgi`
  stays an opt-in effect.
- **Ratio state:** the two 1x1 states alternate on the effect's own counter, and
  any skipped frame invalidates them (before, a skipped frame could read the
  never-written image). Shaders only trust ratios in [2, 256].
- **AO+GI at 1080p:** auto resolution goes half from 1080p when GI is on, and
  auto quality drops to medium if GI runs at full res (1080p AO+GI 3.5 -> 0.9 ms).
- **Resolution independence:** min/max screen radius are now px at 1080p,
  scaled with the output height, and the half-res prefilter takes one texel
  instead of the 2x2 mean (the mean smoothed AI-depth relief away). 4K AO-only
  was ~50 % as dark as 1080p; it is now 73-89 % (GTAO: 70-79 %).
- **HUD:** with respect_hud and a mask, HUD texels get u_eff = 1 in the z atlas
  (no occlusion, no light) and are black in the GI colour atlas. Not yet
  verified with a real HUD mask (offline frames have an empty mask).
- **GI:** bilinear colour lookups (no 4x4 MIP blocks), same-surface rejection
  (a sample must rise above the receiver's tangent plane: sin elevation
  0.12-0.30 on AI depth, 0.03-0.10 on engine depth), bounce lookup reprojected
  with motion.
- **Temporal:** AO history is clamped into the current 3x3 AO range (+-0.05);
  the GI clamp runs on every pixel with history (1.5 sigma where moving or
  partly rejected, 2.5 sigma elsewhere). NaN / Inf history or raw resets the
  pixel; NaN / Inf depth becomes sky in the prefilter.
- **AO-only formats:** raw and denoise ping-pong are R16F (AO in .r;
  `ssgi_denoise_ao.comp` variant); history stores (ao, 0, 0, ao). Measured
  saving: none worth noting (the denoise is fetch/ALU bound, not bandwidth).
  Normal weight dot^8 is three squarings.
- **Params:** thickness default -1 = auto (AI 0.5, engine 0.35; the sticky
  "user set thickness" flag is gone). Host clamps power, fov, max_depth,
  sky_cutoff, edge_fade, quality, resolution, debug, history lengths; `gi` is
  on for any non-zero value (same test as the motion gate).
- History is allocated before the quality choice (a failed allocation falls
  back to the stable sample counts); a gi toggle resets the history.
- AO also fades at the screen edges on AI depth (edge_fade).
- `REFRAKT_SS_PROFILE=1` also logs `total` (first to last timestamp per frame,
  its own median / p10) and is off on queues without timestamp bits.

Timings (cp2077, AI depth, auto quality, `total` p10 over 240 frames, best of
two interleaved rounds; the GPU was at 100 % from depth training, so treat as
upper bounds):

| | 1080p | 4K |
|---|---|---|
| GTAO (old) | 0.53 | 0.65 |
| ssgi AO-only | 1.27 (per-pass sum 1.03) | 1.06 |
| ssgi AO+GI | 0.87 (half res now) | 2.51 |
| + motion vectors (gi = 1) | 0.34 | not measurable (1.3 earlier, 5 now: busy GPU) |

AI vs real depth (5 frames, 1080p, shipped defaults, debug 9 / GTAO debug 1):
GTAO 9.1 points, ssgi default 5.8, ssgi power 2.2 10.2. GI on AI depth differs
from real-depth GI by 117-954 % of its own tiny mean: still not reliable.
Real-depth contact AO (palworld grass, tf2 corners) is now as dark or darker
than GTAO with the auto settings (engine normal smoothing 0.5, thickness 0.35;
thickness 1.0 / 1.5 changed the mean by < 4 %).

Open: ghosting test with moving clips, in-game post-mode (HUD mask) and
injector tests, AO-only still ~1.6x GTAO at 4K, GI self-lighting on textured
flat surfaces only cut by 13-35 % (tf2 map board, cp2077 poster).
