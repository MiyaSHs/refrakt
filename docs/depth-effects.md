# Depth effects, debug views, governor, presets

## Depth input (what effects can expect)

`uDepth.r` is **affine relative inverse depth** from the depth provider
(refraktd, Depth Anything V2-style models):

- normalised per frame to 0..1 between the robust 1st/99th percentiles and
  smoothed over time (no pumping): **1 = nearest thing in view, 0 = farthest**;
- sky and anything beyond the 1st percentile land at or very near 0;
- scale and shift are unknown, so absolute distance cannot be recovered.

`shaders/effects/include/refrakt_depth.glsl` turns it into a bounded pseudo
distance by assuming the frame spans a depth ratio `far/near`:
`z = 1 / mix(1/far, 1, invd)` in `[1, far]`, and `rfx_depth01()` = 0 (near) .. 1 (far).

| Effect | Works in | Key params (default) | Sane range |
|---|---|---|---|
| ssao | pseudo view space | `radius` 1.0 (x 10 % of the pixel's distance), `intensity` 0.6, `depth_ratio` 40, `max_depth` 0.6 (fraction of scene depth, AO fades out towards it), `sky_cutoff` 0.02 | radius 0.5–2, depth_ratio 20–100 |
| fog_depth | `rfx_depth01` | `density` 1.2 (opacity at the far end = 1 - e^-density), `start` 0.15 (fraction of scene depth kept clear), `max_opacity` 0.6, `depth_ratio` 20, `sky` 0.35, `sky_cutoff` 0.01 | density 0.5–4, start 0–0.5 |
| dof | inverse depth directly (CoC is linear in disparity) | `range` 0.1 (in-focus band, fraction of the frame's disparity span; max blur at 2 x range), `max_blur` 8 px, `near_scale` 0.6, `far_scale` 1, `autofocus_spread` 0.03, `respect_hud` 1 | range 0.03–0.2 |

dof `respect_hud` (default on) requests the `hud_mask` provider itself
(effects.json `optionalNeeds`), so the HUD stays sharp even when no other
effect needs the mask: HUD pixels get no blur and are not gathered into the
blur around them. The mask only builds up while the scene moves (static
overlays over a changing world), so on a still frame the HUD is not
detected yet. ssao and fog_depth also honour `respect_hud`, but only when the
mask is live for another reason (taa, dof, ...): the model depth already sees
HUD panels as near, which keeps fog and most AO off them, and the mask's
false positives on horizontal edges during pans would show as unfogged lines.

Higher `depth_ratio` pushes everything mid-frame further away (fog concentrates
in the distance, SSAO radius grows with distance). Because the normalisation is
per frame, fog/AO strength changes a little when the nearest/farthest object
changes; the provider's temporal smoothing keeps that slow.

## AI depth / fake motion readiness (audit 2026-12-10, agent post-quality)

Estimated depth comes with `depth.2` (RG16F, working res): R = per-pixel
uncertainty (0 = reliable; high on silhouettes, wires, fences, foliage, where
the model blends two layers), G = 1 / scene far/near estimate (0 = far content
or unknown). With engine depth, or without the depth provider, `depth.2` is
the black dummy: every "AI-ready" path below then falls back to the old
behaviour by construction. Fake motion (NVOF / compute optical flow) comes with
`motion.2` = confidence.

| Effect | Reads | AI-ready | What it does / what was needed |
|---|---|---|---|
| refrakt_gtao | depth, depth.2 R | yes | fades AO where depth is unsure (non-planar gate keeps real creases); used by the presets |
| refrakt_ssgi | depth, depth.2 R+G, motion (gi = 1) | yes | built for it (docs/ssgi.md): unsure samples occlude/emit less or not at all, finite thickness, receiver fade, auto scene scale from G, temporal accumulation with motion |
| refrakt_ssr | depth, depth.2 R, motion (temporal = 1) | yes (2026-12-14) | AMD SSSR + denoiser (docs/ssr.md): `depth_kind` auto picks AI vs engine (thickness 0.4/0.15, normal baseline 3/1 px), reflectivity fades with u, silhouette guard gives hits on unsure / edge depth zero confidence (no reflected halos), misses keep the pixel's colour |
| fog_depth | depth, depth.2 R+G | yes | scene scale from G (rooms do not haze like canyons), interior mode (no sky class, x0.25, nearest-depth pull), far pull through fences outdoors |
| dof | depth, depth.2 R | yes | uncertain pixels take the smallest CoC around them, unsure nearer taps count less (no focus bleed) |
| sharpen | depth (if live), depth.2 R | yes | `silhouette_guard`: no gain on depth steps / unsure depth edges; `start_depth` starts depth for a sharpen-only chain |
| ssao | depth, depth.2 R | yes (2026-12-10) | AO x (1 - 0.85 u): removes the blotchy fake AO through fences and leaves, reliable pixels keep 93-97 % of their AO. No scene scale on purpose (coarse estimate collapses close-ups; keeps the user's look) |
| dlss_dlaa normals guide (dlss_normals) | depth, depth.2 R | yes (2026-12-10) | RR normals lean back to camera-facing where depth is unsure (no bogus side-facing rims: side-facing |n.xy| on unsure pixels 0.73 -> 0.31 badlands, 0.67 -> 0.27 GMod; reliable pixels unchanged); depth ratio stays the configured one because the camera matrices passed to NGX use it |
| dlss_dlaa (NGX inputs) | depth, motion | yes (by design) | gets the temporally filtered AI depth and fake motion; DLSS does its own disocclusion/reactivity, no per-pixel confidence input to feed |
| accumulate (accum_prep) | depth, motion, motion.2 | yes | motion confidence -> reactive mask (`conf_reactive`); depth = temporally filtered AI depth (FSR2 dilates nearest depth itself); flat depth without provider |
| taa / stabilize | motion, motion.2 | owned by the motion agent | not audited here |
| dlss5 | nothing of ours | n/a | the helper estimates its own motion on the proxies; depth is not sent |
| late_warp | mouse input only | n/a | no depth/motion provider use |
| clarity, bloom, bloom_lite | colour only | n/a | |
| scene_cut (luma_down, scene_hist, scene_decide) | luma | n/a | resets the depth temporal filter / scene scale on cuts |
| depth_probe / depth_calib (layer) | engine depth buffers | n/a | engine-depth detection, never AI depth |
| debug_depth | depth | n/a | debug view |

ssao has `resolutionScale` 0.5 in effects.json: it runs at half resolution
and core applies a guided (luma + depth joint-bilateral) upsample. Any
generic effect can be forced lower with `[effect.<name>] resolution_scale = 0.5`.
effects.json `upsample`: `delta` (add the low-res change, default), `ratio`
(multiply by the low-res luminance ratio; AO), `replace`.

## Adaptive-rate AI depth: measurements (2026-12-11, agent post-quality)

`[depth] rate_hz` (contracts.md). Hidden harness: `refrakt-motion-eval --depth --fps 240`
with refraktd TRT fp16 518x294, 120 frames of 1280x720 at 240 fps. Sequences from
`tools/depth-flicker/rate_eval.py make`:
- pan: a crop moving 2 px per frame (badlands) or 0.4 px per frame (downtown);
- strafe: per-pixel parallax of 0.5 + 2 x nearness px per frame, with real disocclusion.

Motion is NVOF unless marked. Values are in % of the depth range:
- wobble: frame-to-frame change on stable pixels, following the ground-truth flow;
- error: mean error after an affine fit to the real depth;
- unc rev: depth.2 uncertainty on pixels revealed less than 8 frames ago.

| sequence | rate | inferences/s | wobble | error | error p90 | unc rev |
|---|---|---|---|---|---|---|
| pan badlands | every frame | 240 | 0.33 | 3.15 | 3.50 | 15 |
| | 30 Hz | 28 | 0.56 | 3.83 | 4.12 | 35 |
| | 60 Hz | 60 | 0.63 | 3.70 | 4.11 | 27 |
| | 120 Hz | 120 | 0.71 | 3.46 | 4.00 | 23 |
| strafe badlands | every frame | 240 | 0.29 | 3.81 | 4.45 | 23 |
| | 30 Hz | 28 | 0.53 | 4.77 | 5.25 | 41 |
| | 60 Hz | 60 | 0.50 | 4.41 | 5.03 | 34 |
| | 120 Hz | 120 | 0.50 | 4.14 | 4.93 | 26 |
| pan downtown | every frame | 240 | 0.13 | 2.31 | 2.50 | 7 |
| | 30 Hz | 28 | 0.05 | 2.28 | 2.43 | 23 |
| | 60 Hz | 60 | 0.07 | 2.25 | 2.43 | 19 |
| | 120 Hz | 120 | 0.09 | 2.28 | 2.44 | 15 |
| strafe downtown | every frame | 240 | 0.08 | 3.49 | 4.31 | 4 |
| | 30 Hz | 28 | 0.06 | 3.56 | 4.61 | 36 |
| | 60 Hz | 60 | 0.07 | 3.46 | 4.39 | 17 |
| | 120 Hz | 120 | 0.07 | 3.46 | 4.32 | 7 |

- **refraktd GPU time** scales with the number of inferences. At 60 Hz on a 240 fps game it runs 25%
  of the requests, which saves about 75% of refraktd time. In these runs that was about 10,100 ->
  1,200-1,600 ms/s of refraktd GPU time on badlands. The ms/s values are noisy because training
  shared the GPU: per-inference time ranged from 2 to 69 ms.
- **Provider cost** per frame (motion + depth record, GPU timestamps, median) went from 0.41 ms
  (every frame) to 0.27 ms at 60 Hz. A warp is cheaper than a temporal-filter pass. The statistics
  are summed in a device-local buffer: global atomics on host-visible memory cost about 0.3 ms per frame.
- **Quality.** On downtown (detailed, mostly static) warping beats re-inference: wobble halves
  and the error stays the same. On badlands (large depth range, rock texture) the wobble roughly
  doubles, to about 0.5-0.7 % of the range, and the error rises by 0.3-0.9 pp at 30-60 Hz.
  The jump at each new result is what dominates. Revealed areas are marked uncertain as intended.
  30 Hz is the visible limit on strafing; 60 Hz is a reasonable default.
- **Motion source.** With exact flow, which stands in for engine-reproject's engine motion
  (`--motion-gt`), at 60 Hz:
  - pan badlands: wobble 0.56, error 3.46;
  - strafe badlands: 0.45, 4.13;
  - strafe downtown: 0.05, 3.43.
  That is 0.05-0.3 pp better than NVOF. With engine motion the warp is close to exact, and the
  remaining loss comes from the model's own per-result change.
- **Triggers.** The hole trigger counts only off-screen pixels and pixels across a depth edge at a
  motion discontinuity. Before that change a pure pan ran 96 instead of 60 inferences/s, because
  texture mismatches counted as holes. The statistics arrive about 16 frames late, so at 120 Hz with
  240 fps they are rarely valid, and the timer decides.

## Visual-odometry depth fusion: deferred (scoping 2026-12-11, agent post-quality)

Question: can a lightweight camera-pose estimate (robust rigid fit, RANSAC/IRLS,
FOV guess) inside the depth temporal filter give better reprojection and a
consistent scale anchor? Answer: not without becoming its own project, so
`[depth] pose_fusion` was not added.

- **Little to gain on reprojection.** The filter and the adaptive-rate warp
  already reproject with dense per-pixel motion (NVOF / compute flow). A camera
  pose only helps where that flow is wrong on static geometry. The upper bound
  was measured with the adaptive-rate harness (`tools/depth-flicker/rate_eval.py`):
  we ran the same 240 fps sequences once with estimated motion and once with exact
  ground-truth flow, which is what any pose model could at best reproduce.
  The difference was within run-to-run noise. Pan at 60 Hz: wobble 0.62 % vs
  0.59 %, error 3.59 % vs 3.48 %. Every frame: 0.33 % vs 0.31 %, 3.15 % vs 3.11 %.
  The error is set by the model and the warp, not by motion quality.
- **Scale anchor already exists.** The AI depth is affine-ambiguous inverse depth.
  The temporal filter fits that scale and shift to its history every result
  (tstats/tsolve), which is the consistency a pose would provide. Turning a pose
  into metric scale needs the focal length (unknown, varies per game and with
  zoom / ADS) and the translation scale (not observable from monocular flow).
- **What it would take.** A real gain needs a persistent fused map (SLAM-style
  keyframes and bundle adjustment), and the rigid fit has to reject dynamic objects
  (characters, NPCs, vehicles, particles, view-model weapons, HUD). In games those
  are often the largest moving regions, so that means dynamic-object segmentation.
  It also needs FOV self-calibration. That is well over a day of work and a new GPU
  and CPU cost on the hot path.
- **Exact pose already exists where it matters.** Source games through engine-reproject
  get the engine's own camera, and with motion source `engine` the adaptive-rate
  warp is close to exact.

Revisit if a game integration exposes its camera matrices, or if a
SLAM component is wanted anyway, for example for the parallax project.

## Debug views (FinalLook, before split_view)

`debug_depth_align` (Sobel edges of `uDepth` as effects sample it, magenta, over the picture with
colour edges in cyan; `mode` 1 exports depth/luma/edges for `tools/depth-align/align.py`, which
measures the depth-vs-colour shift, scale and frame lag; see the 2026-12-13 results in
`$REFRAKT_QA_DIR/depth-align/`), `debug_depth`, `debug_motion` (HSV flow: hue = direction, brightness = speed),
`debug_hud_mask` (red overlay or mask only), `debug_confidence` (motion
`output2`, rebound via effects.json `"bindings": {"uMotion": "motion.2"}`).
Shared params: `layout` (0 fullscreen, 1 picture-in-picture, default 1),
`pip_size` (0.3), `pip_corner` (0 TR, 1 TL, 2 BR, 3 BL). The governor never
switches them off.

## Frame-time governor

Off by default. `[governor] enabled = true` in refrakt.ini; see
`include/refrakt/governor.h` for all keys. Budget = `budget_ms`, or
`budget_fraction` (0.25) x frame time of `target_fps` (defaults to
`fps_limit`, else 60). On each new GPU timing sample (EMA smoothed):

1. over budget for `hold_samples` samples: lower the scale of the most
   expensive scalable effect (effects.json `minScale` < 1, step x0.75 down to
   `resolutionScale * minScale`); if none is left, switch off the effect with
   the lowest `importance` (ties: most expensive). `importance >= 100`,
   `debug_*`, `split_view` and `[governor] protect = ...` are never switched off.
2. below `low_water` x budget for 2 x `hold_samples`: re-enable the last
   disabled effect (if its last cost fits in 85 % of the budget), then raise
   scales back, most important first.

Status is in stats.json under `"governor"` (state, budget, smoothed ms, last
action, per-effect scale/disabled/ms).

### Frame-rate target (`[general] fps_target = N`, opt-in)

The governor budgets refrakt's own GPU time; the frame-rate target holds the
whole frame at N fps (panel: Settings > Latency > "Hold a frame rate"). It
lowers effect quality step by step and raises it again with hysteresis; it
never goes above the user's settings and does not cap the frame rate.
Controller adapted from Photon's DYN dynamic quality (github.com/MiyaSHs/photon,
MIT-0, `dynq.c`; `include/refrakt/fps_target.h`, unit tested in
`core/tests/test_fps_target.cpp`):

- Input: the present interval of every frame (the chain's `deltaSeconds`).
  Hitches (> 250 ms or 6x the recent median) are left out and give 1.5 s to settle.
- Engage when the 99th percentile of the last 1.5 s is over 90 % of the budget
  (1000 / N ms), or rising so fast (last 0.75 s vs the 0.75 s before) that it
  passes the budget within a second ("prevent more than fix").
- Steps (one level at a time per effect): `refrakt_gtao` / `refrakt_ssgi` /
  `refrakt_ssr` sample quality capped at medium, then low (`quality`; auto counts
  as high); the resolution of scalable effects (`minScale` < 1) at 0.75, then
  0.5 (with the governor's factor multiplied in); the AI depth model's inference
  rate capped at 30 Hz, then 20 Hz (only while the model is the depth source;
  `[depth] rate_hz` lower than that keeps the user's rate). The step expected to
  save the most is taken (the effect's measured GPU ms x the scale saved, 30 %
  of it for fewer samples, corrected by what each step's checks measured);
  steps that save less than 3 % of the budget are not taken; the depth rate
  (no estimate) only when nothing measured is worth it.
- Each step is checked for 2 s: no >= 2 % faster median (nor >= 10 % better p99)
  = it did not help (the game itself or the CPU bounds the frame): undone and
  nothing is tried for 10 s (doubling to 160 s while steps keep not helping).
- Release the last engaged step (LIFO) after 4 s with the p99 under 75 % of the
  budget; a release followed within 2 s by a p99 over 90 % is re-engaged and its
  release barred for 30 s (doubling to 240 s). 0.5 s between moves.
- Status in stats.json `"fps_target"` (state, p99/median ms, engaged steps, last
  action, counters); every move is logged (`fps target: engage ...`).

## Presets

`data/presets/*.ini` (installed to `share/refrakt/presets`). Five looks plus a
hidden developer view (user decision 2026-12-14: fewer, distinct looks, every
setting tuned for the look). Each file's header states its purpose and its
measured cost; every `[effect.*]` section carries a comment on why its values
were chosen. Built-in looks use refrakt's own (native compute) effects only, so
they look the same in post mode (gamescope hook, compute-only queue, AI depth)
and injector mode (engine depth); `data/test_presets.cpp` rejects `fx:` entries.

Costs: refrakt's per-effect GPU timers summed over the chain (min of ~10
stats snapshots, `tools/visual-qa/gpu_cost.py`), RTX 5060 Ti shared with a
training run and other agents' jobs, Cyberpunk frame through the muted static-image harness with AI
depth (`REFRAKT_DEPTH_FILE`, shipped guided upsample). Depth / motion providers
come on top (listed apart).

| Preset | What | Depth | 1080p | 1440p | 4K |
|---|---|---|---|---|---|
| None | no effects (the baseplate to build your own look on) | - | 0 | 0 | 0 |
| Natural | default look: GTAO, faint SSR on smooth floors, soft bloom, a touch of contrast / vibrance, guarded sharpen, light vignette; option DLSS 5 (Natural style) | AO / SSR | 1.6 ms | 3.0 ms* | 5.8 ms |
| Bodycam | photoreal body-camera footage: GTAO + SSR, auto_exposure, local_tonemap, neutral roll-off, cool muted grade, crisp sharpen, light barrel + fringe, faint vignette, fine sensor noise; option DLSS 5 | AO / SSR | 1.9 ms | 3.4 ms | 7.0 ms |
| Cinematic | film look: SSGI (optional, GTAO when off), SSR, autofocus DoF, wide bloom, AgX-like roll-off, warm grade, CA, vignette, grain; option DLSS 5 (Cinematic style) | GI / AO / SSR / DoF | 1.9 ms | 3.6 ms | 8.5 ms |
| Performance | half-cost GTAO + grade + clarity + sharpen; no blur, grain, vignette, DoF | AO only | 0.8 ms | 1.9 ms | 3.4 ms |
| Debug (hidden) | picture-in-picture provider views (depth, motion, HUD mask, confidence) | - | - | - | - |

\* Natural's direct 1440p runs were contended (GTAO and SSR each took twice
what the same passes took in the Bodycam run right after); 3.0 ms is the sum
of its passes' Bodycam-run times. Option costs: SSGI 1080p 1.1 / 1440p 2.0 /
4K 4.0 ms (its pass + the motion provider), DLSS 5 1.5 / 2.4 / ~5 ms of
refrakt's own work (pack + compose), plus the helper's model on the same GPU
(25-50 ms per answer, 5-8 answers/s; at 4K answers came ~470 ms late and most
frames passed through). Providers (AI depth upsample, HUD mask, motion) add
~1.3-2.5 ms at 1080p. Only Performance stays under ~3 ms at 4K; SSR (~2.7 ms
at 4K) is the biggest single cost of the other looks.

Optional heavy parts (`[preset] optional`): a preset may list chain entries the
user can leave out (screen-space GI, DLSS 5). The panel asks once per preset
with a small non-blocking popup (cost at the current resolution, unavailable
parts greyed with the reason); the CLI takes `--with` / `--without`. A part
that is off is dropped or replaced by its `fallback` (SSGI -> GTAO).

Merged looks (2026-12-14): Photoreal -> Bodycam, Realism -> Natural,
Realism-DLSS5 -> Natural with DLSS 5, Cinematic-GI -> Cinematic (with SSGI),
Film -> Cinematic, Competitive / Sharp -> Performance. An old name in a
config, games.ini entry or on the command line picks the replacement with a
one-line note; `refrakt install` removes the stale shipped files. Why: Realism
and Natural differed only in a faint haze and shoulder; Cinematic-GI's CRCGI
(~19 ms, ReShade, skipped in post mode) is replaced by native SSGI inside
Cinematic; Film's look came from a ReShade LUT that does not run in post mode
and Cinematic already covers a graded film look; Competitive and Sharp were
two halves of the same light, readable preset; Photoreal and Bodycam were one
look with different lens strength.

Sharpening: every preset uses the built-in depth-aware `sharpen`
(silhouette_guard 1). In the 2026-12-11 shoot-out against the bundled SweetFX
CAS at equal interior detail gain (x1.20), it left 82 % less over/undershoot
within 2 px of ground-truth depth silhouettes (67 % with model-quality depth;
TF2 / GMod / Cyberpunk frames, tools/visual-qa/sharpen_metrics.py), with less
noise amplification in flat areas; CAS stays available as an fx: effect.

Without depth, depth effects are skipped with a log line
(`chain: X skipped: no depth available`) and the rest of the preset runs.
`clarity` is a built-in local-contrast effect (large-radius unsharp mask on
luma, soft-limited) used by Performance.

### Dynamic-range effects (native, 2026-12-14)

Own MIT-0 compute effects that replaced the curated ReShade LocalContrastCS /
EyeAdaption in Bodycam (those could not run on a compute-only queue):

- `auto_exposure` (C++, `shaders/effects/cpp/tonal_effects.cpp`): one 16x16
  workgroup meters a 64x64 grid of centre-weighted log2 luminance into a
  persistent 1x1 state; the state follows the scene with separate time
  constants (`speed_bright`, `speed_dark`) and snaps on the first frame, a
  scene cut (when the analysis provider is live) or a >2 s gap. The apply pass
  scales by `strength` x (log2(`key`) - adapted), clamped to
  [`min_ev`, `max_ev`] + `compensation`; when brightening, a soft shoulder from
  80 % of white keeps every value that was below white below white (no new
  clipping), hue kept.
- `local_tonemap` (C++): an edge-aware base layer of log2 luminance on a small
  pyramid (coarsest texel ~ `radius` x frame height), upsampled level by level
  with a joint-bilateral 2x2 filter guided by each level's own mean (range
  sigma `edge` EV), so bright windows and skylines get no halos. The base is
  compressed towards mid grey (`shadows` below, `highlights` above), the detail
  (pixel - base) is kept and scaled by 1 + `detail` (soft-limited to 1.5 EV,
  faded out in near-black), and the result is applied as a luma ratio (hue
  kept) with the same no-new-clipping shoulder.
- `tonemap` mode 2 "Neutral roll-off": identity below a knee (2 - `white`),
  then a C1 quadratic ease to white at `white`, applied to the largest channel
  and scaled back (hue and saturation kept): hot highlights keep detail
  instead of clipping flat.

None of the three needs depth or HUD data (the HUD is processed like the rest
of the frame; the exposure range is clamped to +-1 EV by default).

## Default parameters (2026-12 polish)

Defaults aim at "better out of the box, never obviously wrong" and follow
the established ReShade shaders where an equivalent exists:

| Effect | Changed defaults (old -> new) | Reference |
|---|---|---|
| sharpen | strength 0.5 -> 0.45, halo 0.1 -> 0.05, luma_only 0 -> 1 | SweetFX LumaSharpen (0.65, luma only, tight clamp) |
| vignette | strength 0.35 -> 0.25, radius 0.55 -> 0.6, softness 0.6 -> 0.8 | SweetFX Vignette darkens corners ~25 % in gamma; ours ~12 % |
| color_grade | vibrance 0 -> 0.15 | SweetFX Vibrance 0.15 |
| tonemap | SDR toe fix (shadows kept below mid grey) | ACES/AgX toes crushed SDR shadows (sRGB 0.1 -> 0.03) |
| film_grain | intensity 0.3 -> 0.2, size 1.5 -> 1.25 | prod80/SweetFX film grain: fine, low amplitude |
| chromatic_aberration | strength 2 -> 1 px | SweetFX CA (2.5 px x 0.5) |
| bloom / bloom_lite | intensity 0.3 -> 0.2 / 0.25 -> 0.15 | prod80 Bloom strength 0.25 (mixed, not added) |
| ssao | intensity 0.8 -> 0.6 | qUINT MXAO-style subtle contact shadows |
| fog_depth | density 1.5 -> 1.2, max_opacity 0.7 -> 0.6, sky 0.5 -> 0.35 | light aerial perspective on far geometry, not a fog bank |
| dof | range 0.08 -> 0.1, max_blur 10 -> 8, near_scale 1 -> 0.6 | as the Cinematic preset |

Unchanged on purpose: taa, accumulate, stabilize (validated in the wave-4
QA), lut (strength 1 = the LUT as authored), late_warp (functional
parameters, not a look). The panel lists them next to the user's own
presets; a user preset with the same name wins.
