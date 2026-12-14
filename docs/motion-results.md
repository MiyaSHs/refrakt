<!-- SPDX-License-Identifier: MIT-0 -->
# Motion vectors: real-GT numbers, fixes, temporal effects, plan (2026-12-10)

Goal: near-perfect motion vectors for POST-mode temporal effects (TAA, `accumulate`, later frame
generation). Rule: evaluation and training supervision come from REAL engine data only (engine velocity
buffers, or camera reprojection of engine depth through the engine camera), never from other models.

## 1. Summary (plain numbers)

EPE = mean end-point error in px at 1920x1080; outliers = Fl (> 3 px and > 5 % of |gt|).

| backend | Palworld (engine MV GT, 262 pairs) | GMod clips (reprojection GT, 150 pairs) | cost / latency |
|---|---|---|---|
| NVOF same-frame, grid 4 medium | **5.38 px**, 7.1 % | **0.39 px**, 0.4 % | OF exec 1.5 ms; same-frame stall p50 1.8 / p95 9.5 ms (contended) |
| NVOF same-frame, grid 4 fast | 5.76 px, 8.0 % | 0.49 px, 0.9 % | OF exec 0.65 ms; stall p50 0.7 / p95 4.0 ms (contended) |
| NVOF one frame late (sf0) | 32.9 px, 47.7 % | 26.5 px, 46.6 % | no stall, 1 frame lag |
| compute (luma 1/4) | 9.75 px, 16.1 % | 0.78 px, 2.6 % | 0.35 ms, no stall |
| compute (luma 1/2) | 11.6 px, 20.0 % | 0.43 px, 1.6 % | 0.79 ms |
| LumeniteFX PocketMV (FX path) | 9.23 px, 17.2 % | 0.83 px, 2.9 % | 0.27 ms |
| zero motion | 15.5 px, 40.6 % | 2.65 px, 31.4 % | - |
| engine MV / engine-reproject | = GT (warp err 0.0089 vs 0.0189 zero) | 0.0016 px (main, section 4) | one pass |

Reading: same-frame NVOF is the best estimated motion on fast real content (Palworld: -45 % EPE vs
compute); one frame late it is worse than no motion at all on fast pans. Compute is the robust,
stall-free fallback. Exact engine motion (Source engine-reproject, UE5 velocity) beats all estimates
by orders of magnitude where available.

Default (shipped 2026-12-10): `[provider.motion] backend = auto` = same-frame NVOF at perf **fast**
while the host can split the frame submit and the measured stall p95 stays <= min(4 ms, 0.25 x frame
interval) (~1 ms at 240 Hz, 4 ms at 60 Hz), else compute. fast vs medium EPE: Palworld +7 % (5.76 vs
5.38 px), GMod +26 % relative but 0.1 px absolute (0.49 vs 0.39, both below compute's 0.78); fast
halves OF exec and the stall (section 5). Medium stays one ini key away (`nvof_perf = medium`). taa: new GT-scored defaults and an automatic profile by motion source (section 6).

## 2. Ground-truth sources (what works)

| source | how | status |
|---|---|---|
| Palworld (UE5) engine velocity | injector `--record-mv` (+ `--record-gbuffer`), scratch Engine.ini `[SystemSettings] r.Velocity.ForceOutput=1` (otherwise static pixels have velocity 0), `mv_ingest.py` | **works**: 262 pairs (`~/.cache/refrakt/datasets/palworld-flow`); velocity = G-buffer pass attachment 4, R16G16B16A16_UNORM, UE gamma encoding: e = (v - 32767/65535) / 0.2495, V = sign(e) e^2 / 2 (NDC), flow = (-Vx W/2, +Vy H/2) at 1440x812 render res, scaled to the 1920x1080 TSR output; convention string `ue_gamma/ndc/yflip/-/lag0`; warp error 0.0308 vs 0.0640 zero on the probe pairs |
| GMod camera reprojection | Lua pose per frame + engine depth + barcode sync (`gmod_flow_gt.py`), clip mode in the GMod capture | **works**: `~/.cache/refrakt/datasets/gmod-clips` (700 pairs and growing), photometric GT error ~5 vs ~23 zero; static pixels exact, moving characters masked |
| GMod engine-reproject (in game) | injector `backend = engine-reproject` (DXVK camera constants) | main: 0.0016 px EPE on static pixels (section 4) |
| Cyberpunk 2077 velocity | same recorder path | not captured (RAM budget / slot); code ready |

TSR's own velocity (compute pass) is invisible to the injector under vkd3d; the base-pass velocity
target with `r.Velocity.ForceOutput=1` is the usable one. Palworld session recipe:
`tools/capture/flow/pal_mv_session.sh up|game|down` (hidden kwin, MemoryMax 10G, muted, scratch prefix
and saves; HUD: "Hide certain UI elements when not in combat" + "Hide certain control guides" on, the
rest is masked) and `clip_pulse.py` for short consecutive bursts. The Engine.ini edit is applied and
restored by hand (backup `~/.cache/refrakt/motion-cap/Engine.ini.orig`).

### G-buffer (data only) and Ray Reconstruction guide buffers

Palworld G-buffer pass (7 targets, 1440x812): att0 SceneColor (fmt 97), att1 GBufferA normals
(fmt 64, N*0.5+0.5, world space; 18.5 deg mean vs depth-derived normals), att2 GBufferB
metallic/specular/roughness (fmt 44), att3 GBufferC base colour (fmt 44), att4 velocity (fmt 91),
att5/6 GBufferD/E. 35 frames in `~/.cache/refrakt/datasets/palworld-gbuffer`; decode sanity sheet
`~/.cache/refrakt/motion-eval/sheets/palworld-gbuffer.png` (normals, albedo, roughness, metallic only on
metal). RR guides available per game: Palworld diffuse albedo (GBufferC), normals (GBufferA),
roughness (GBufferB), specular albedo derivable (metallic/specular + base colour), motion (velocity),
depth; Cyberpunk: to identify with `gbuf_ingest.py` raw mode; GMod (Source/DXVK): depth + engine
camera motion only (forward renderer, no G-buffer).
HDR pre-tonemap buffer (not recorded, would cost capture throughput): Palworld = SceneColor att0
(fmt 97, before TSR); Cyberpunk = the RGBA16F DLSS input.

## 3. Real-GT sweep details

Palworld (fast third-person pans; > 32 px motions dominate the mean):

| pred | EPE | median | Fl % | depth edges | thin | flat | textured | |gt| > 32 px | conf top/bottom 20 % EPE |
|---|---|---|---|---|---|---|---|---|---|
| NVOF g4 medium same-frame | 5.38 | 0.09 | 7.1 | 12.2 | 4.8 | 9.2 | 6.4 | 34.1 | 0.42 / 25.6 |
| NVOF g1 medium | 5.43 | 0.12 | 7.3 | 12.2 | 4.7 | 9.4 | 6.4 | 33.9 | 0.20 / 26.0 |
| NVOF g4 medium, smoothing off | 6.03 | 0.10 | 6.6 | 12.9 | 5.3 | 9.0 | 8.1 | 38.6 | 0.41 / 29.1 |
| NVOF g4 medium, one frame late | 32.89 | 2.52 | 47.7 | 35.0 | 26.9 | 28.9 | 43.5 | 68.5 | 2.70 / 75.3 |
| NVOF g4 fast same-frame | 5.76 | 0.14 | 8.0 | 12.6 | 5.2 | 9.7 | 6.9 | 36.1 | 0.55 / 26.9 |
| compute luma 1/4 | 9.75 | 0.19 | 16.1 | 15.0 | 7.9 | 16.2 | 8.3 | 60.0 | 0.20 / 46.1 |
| compute luma 1/2 | 11.57 | 0.12 | 20.0 | 15.7 | 8.8 | 18.7 | 8.6 | 70.7 | 0.29 / 54.1 |
| LumeniteFX PocketMV | 9.23 | 0.12 | 17.2 | 15.3 | 8.5 | 13.9 | 8.9 | 56.0 | 3.47 / 25.2 |
| zero | 15.50 | 0.28 | 40.6 | 17.6 | 10.9 | 20.8 | 12.6 | 82.5 | - |

GMod clips (150 pairs, slow strafe / orbit / track paths):

| pred | EPE | median | Fl % | depth edges | thin | flat | textured | |gt| 8-32 px | conf top/bottom 20 % EPE |
|---|---|---|---|---|---|---|---|---|---|
| NVOF g4 medium same-frame | 0.39 | 0.30 | 0.4 | 0.54 | 0.55 | 0.52 | 0.38 | 0.40 | 0.30 / 0.58 |
| NVOF g4 fast same-frame | 0.49 | 0.31 | 0.9 | 0.62 | 0.63 | 0.59 | 0.49 | 0.61 | 0.34 / 0.91 |
| NVOF g4 medium, one frame late | 26.46 | 2.89 | 46.6 | 16.75 | 27.42 | 13.11 | 30.29 | 114.4 | 7.01 / 104.0 |
| compute luma 1/4 | 0.78 | 0.45 | 2.6 | 0.65 | 0.68 | 1.10 | 0.75 | 1.06 | 0.35 / 1.79 |
| compute luma 1/2 | 0.43 | 0.22 | 1.6 | 0.60 | 0.61 | 0.88 | 0.39 | 1.00 | 0.18 / 1.08 |
| LumeniteFX PocketMV | 0.83 | 0.36 | 2.9 | 0.55 | 0.82 | 1.30 | 0.75 | 6.02 | 0.38 / 2.24 |
| zero | 2.65 | 1.90 | 31.4 | 1.60 | 3.13 | 1.95 | 2.85 | 12.26 | - |

GMod motion is slow (no |gt| > 32 px pairs), so every same-frame estimate is sub-pixel; the
one-frame-late flow is still worse than zero motion. The harness OF/GPU ms columns were measured on a
contended GPU and are not used for decisions (stall numbers: section 5).

Harness bug fixed on the way (ca13ebe): frames were grouped by clip number only; GMod reuses clip
numbers across sessions, so frames of different maps were paired (hundreds of px EPE for every
backend). Grouping is now session + clip; `@zero` is scored on the frames the predictions cover.
The compute backend ignores `REFRAKT_MOTION_SMOOTH` (smooth on/off rows are identical).

## 4. GMod engine-reproject (in game, from main)

Injector `backend = engine-reproject` (camera matrix from DXVK's vertex constants, `docs/injector.md`),
GMod freddysnoevent, 4 Lua clips, 27 GT pairs, static pixels only, 53.1 M pixels, mean |gt| 1.9 px:
engine-reproject EPE **0.0016 px** (p99 0.004, 0 % outliers) vs compute 0.94 px vs zero 1.85 px.
Numbers from `tools/motion-eval/engine_reproject.py` (numpy copy of `engine_motion.comp` on the
recorded raw depth + the per-frame `viewproj` the layer logged).

## 5. Fixes and their effect

| problem | fix | effect on real GT |
|---|---|---|
| NVOF one frame late | same-frame NVOF (layer splits the frame submit; gamescope hook too since patch 0010) | Palworld EPE 32.9 -> 5.38 px, outliers 47.7 -> 7.1 % |
| noise on flat areas | cell confidence + confidence-weighted smoothing (`REFRAKT_MOTION_SMOOTH`) | Palworld NVOF 6.03 -> 5.38 px (textured 8.1 -> 6.4) |
| NVOF unavailable in the gamescope hook | device patch through `refrakt_gs::CreateDevice` (0010), submit sync, no synchronization2 (VVL InvalidImageLayout root cause) | hook runs same-frame NVOF, 0 Xid, 0 sync hazards |
| depth-edge dilation | taa/stabilize nearest-depth motion in 3x3 when depth is live | not separately measured (the hook has no depth) |
| same-frame stall under load | per-frame stall p50/p95; `backend = auto` drops to compute when p95 > min(4 ms, 0.25 x frame interval) | contended GPU: medium p95 9.5 ms -> auto switched to compute after ~4 s |

### Same-frame stall and frame cost (gamescope hook, taa, 60 Hz, 60 s, CONTENDED GPU 34-59 %)

| config | OF exec | stall p50 | stall p95 | presents / 60 s |
|---|---|---|---|---|
| compute | - | - | - | 2996 |
| NVOF medium same-frame | 1.5 ms | 1.8 ms | 9.5 ms (max 12.8) | 2711 (-9.5 %) |
| NVOF fast same-frame | 0.65 ms | 0.74 ms | 4.0 ms (max 14.1) | 3008 |
| NVOF medium late | 0.9 ms | - | - | 2934 |

The stall is the GPU gap on the frame queue between luma done and OF result copied: exactly the
latency added to the frame. It is bimodal (typical 1-2 ms, ~5 % of frames ~10 ms behind other GPU
work). Re-probing NVOF after an auto fallback (`auto_probe_s`) is implemented but off: re-enabling NVOF
in-process hung composition in the hook (to fix).

## 6. Temporal effects on real GT (gamescope hook, GMod orbit clip)

Method (`tools/motion-eval/temporal_gt_eval.py`): the clip is replayed through gamescope + hook (mpv,
hidden kwin, muted); `REFRAKT_GS_DUMP_COUNT=32` dumps 32 consecutive hook input/output frames; each is
matched to its clip frame; GT motion between any two clip frames is rebuilt from recorded depth + Lua
camera poses (photometric GT error 2 vs 26 zero at ~25 px/frame). Metrics in 8-bit levels:
ghost = |out - in| on disocclusions / depth edges / character edges (no valid history: the right answer
is the current frame); shimmer ratio = |out_t - GTwarp(out_t-1)| / same for the input on high-detail
static pixels (< 1 = stabilises); detail = Laplacian energy out / in (1 = no blur). Fixed crop sheet:
`~/.cache/refrakt/motion-eval/sheets/taa-before-after.png` (same clip frame, same crop: grating +
character edge). `taa_reference.py` is a CPU mirror of `taa.comp` driven by GT motion.

| taa | ghost disocc | ghost char edge | shimmer ratio | detail |
|---|---|---|---|---|
| before (compute motion) | 4.7 | 5.3 | 1.28 | 0.64 |
| before, NVOF same-frame motion | 6.9 | 7.5 | 0.77 | 0.47 |
| before, NVOF late | 7.4 | 8.2 | 1.14 | 0.46 |
| **new default, compute motion** | **1.4** | **1.5** | **0.99** | **0.89** |
| GT motion, old weights (CPU mirror) | 0.0 (GT reject) | 2.6 | 0.43 | 0.64 |
| **GT motion, exact profile: w 0.6 + sharpen 0.5** | 0.8 | 1.7 | **0.79** | **0.90** |

accumulate (FSR2-style), unchanged: compute 4.1 / 0.91 / 0.67, NVOF same-frame 3.9 / 0.89 / 0.79,
NVOF late 3.8 / 0.97 / 0.77 (ghost / shimmer / detail). Same-frame NVOF at 60 fps under load dropped
every second source frame in the hook (the stall); at 30 fps all backends delivered every frame.

taa changes (all params, explicit ini values win):
- `motion_refine` (on): +-1 px history-alignment search around the reprojection (3x3 luma SAD).
- `edge_reject` 2 px: motion discontinuity in the 3x3 motion neighbourhood (silhouette / disocclusion)
  cuts history weight and tightens the clip.
- `velocity_falloff` 48 px: history weight halves at this motion (resampling blur).
- `align_reject` 1: history fades out where even the aligned history mismatches the current 3x3 by
  more than 1x the local contrast (wrong motion), so taa never shimmers more than no taa.
- resolve sharpen 0.35, scaled by the history weight actually used (history alpha), so pixels without
  history stay exactly the input.
- clamp gamma 1.0.
- Motion profile from the provider's `MotionSource` (`Provider::scalar()`, docs/contracts.md): engine
  motion -> exact profile (w 0.6, sharpen 0.5, no velocity falloff, no refine); else the above.

Shimmer <= 0.8 with estimated compute motion is not reachable: block matching locks to the wrong
period of a periodic grating, and only better motion fixes that (NVOF already reaches 0.77).

## 7. Plan: learned fast motion model trained on real GT

1. **Data**: GMod clips (exact static GT, many maps; 700+ pairs now, growing), Palworld engine velocity
   (per-pixel incl. characters), later Cyberpunk. Hold out whole maps. Target 10k+ pairs before
   training, stratified by |flow| with fast pans (> 32 px) over-sampled (they dominate EPE).
2. **Model**: a learned refiner of the hardware flow, not flow from scratch: inputs luma N, N-1, NVOF
   or compute vectors + their confidence (+ depth when live); 1/8-res local cost volume (+-4) at two
   levels, a few 3x3 conv layers at 1/4 res, convex upsampling; a confidence head trained to predict
   EPE (feeds taa's rejection). Budget <= 1 ms at 1080p, native Vulkan compute (no IPC).
3. **Evaluation**: the same harness and `temporal_gt_eval.py` on held-out maps; ship only if it beats
   NVOF same-frame on EPE, depth edges and thin structures at <= compute's latency (no same-frame
   stall), and brings taa shimmer <= 0.8 on the orbit clip with compute-class cost.
4. **GPU**: depth training has priority; motion training starts when the GPU is free. Not trained
   tonight (dataset too small, GPU busy).

## 8. Next steps
1. Live check of `auto` at 240 Hz (expected: compute after ~1 s) and at 60 Hz on an idle GPU.
2. Fix the in-process NVOF re-probe hang; fix gamescope's exit crash (patch 0002's static `s.pOut[]`
   is destroyed after device teardown when same-frame NVOF is active at exit).
3. accumulate / stabilize: profile by motion source once scored on GT.
4. Cyberpunk velocity + G-buffer session (RAM budget permitting).
5. Learned refiner (section 7).

## Engine-reproject results (Source, 2026-12-11)

In game (TAA chain, `REFRAKT_DUMP`), the GPU output warps the previous frame onto the current one at the
level of the GT itself (e.g. warp error 1.94 vs 8.36 for zero motion on a moving frame; confidence 1 on
98.5-99.9 % of pixels, the rest handed to optical flow).

### Real GT: GMod engine-reproject, fast motion + walking characters (2026-12-11)

5 Lua clips on freddysnoevent (strafe/track, orbit, 3 shakes; NPCs walking), 307 consecutive GT pairs
(`gmod_flow_gt.py --stride 1 --char-depth 1.1 --min-valid 0.05`), GT |flow| mean 6.9 px, p95 15.8,
max 29.6; 66 pairs have >= 20 px somewhere. All GT-valid pixels (moving characters, sky masked):

| backend | EPE px | median | Fl % | |gt| 2-8 EPE | |gt| 8-32 EPE | warp | GPU ms 1080p |
|---|---|---|---|---|---|---|---|
| engine-reproject | **0.00** (0.0017 static, p99 0.006) | 0.00 | **0.0** | 0.00 | 0.00 | 0.0054 (= GT) | 0.05-0.065 |
| compute (luma 1/4) | 2.04 | 0.77 | 17.0 | 1.50 | 3.31 | 0.0091 | 0.34 |
| zero motion | 6.95 | 6.16 | 79.1 | 5.02 | 11.99 | 0.0464 | |

Dynamic pixels (`engine_reproject.py --stats`): 0.73 % of all pixels (per pair max 3.6 %) fail the
2 % depth test and go to optical flow; warp error there 13.3 8-bit levels (engine+fallback = optical
flow alone, as expected; zero motion 33.6). Characters are where the remaining TAA error is.

TAA (CPU copy of the TAA blend fed with each backend's motion, `tools/motion-eval/taa_motion_compare.py`,
clip 3, 77 consecutive pairs; lower is better except detail):

| motion | ghost disocc. | ghost edges | ghost characters | shimmer (input 2.84) | detail |
|---|---|---|---|---|---|
| compute | **9.25** | 6.56 | 2.79 | 1.76 (ratio 0.62) | 0.25 |
| engine-reproject | 9.95 | **5.93** | **2.53** | **0.67 (ratio 0.23)** | **0.31** |

Crop (before | compute | engine): the compute output smears posters and doubles chair edges; the
engine output keeps them sharp. The only loss is at disocclusions (+0.7), where the reprojected
vector points at the occluder's previous position until the history is rejected.

### TF2 in game (DXVK-native 2.3 descriptor path, 2026-12-11)

ctf_2fort, offline listen server, scout in noclip on a scripted pan/strafe path (`setpos`/`setang`
via rcon), 1080p. No independent pose GT, so warp error over all pixels (8-bit levels), 133 pairs:
engine+fallback **0.73**, compute optical flow alone 1.92, zero 5.23. Dynamic share 0.87 % (wave
animations, flags); warp on those 5.05 (zero 14.6). The matrix equals `getpos`/`getang`.
Two later runs of the same path (60 pairs each) had the camera one frame off on about a third of
the moving pairs: dynamic share 22 % (those pairs go 100 % to optical flow), warp all pixels 0.94
vs optical flow 1.60 vs zero 4.68; one live frame passed the depth test with wrong motion. Native
Linux Source builds therefore no longer use engine-reproject automatically (docs/injector.md).

## DLAA in Source (GMod, 2026-12-11)

`dlss_dlaa` in injector mode on GMod (Proton, freddysnoevent, 1920x1080, hidden kwin, muted).
NGX on Linux only offers Ray Reconstruction (`dlssd`), run as DLAA. Deterministic Lua clips:
`strafe_track` plus a frozen character, 24 static frames and 92 motion frames per config, all
configs replaying the same clip in one session. Tool: `tools/motion-eval/dlaa_ab.py`.

Fixes needed before it ran at all: build the layer with `-Ddlss=enabled` (a chain of only
unknown effects used to stay silent; it now logs `chain: (empty)`); NGX `Init_Ext2` crashed
the game on Wine's small Unix-side stack, so every NGX call runs on a 64 MiB-stack thread
(`ngxCall`, `REFRAKT_NGX_THREAD=0` = inline).

NGX inputs, checked:

- MV: +1 (refrakt current->previous px == NGX previous - current). `mv_invert = 1` is worse
  everywhere (table).
- Jitter: `Jitter_Offset` in render px, sign +1. -1: static error 1.8 -> 3.7, wobble
  0.002 -> 0.057 (25x), static shimmer 0.33 -> 0.92.
- Depth: refrakt inverse depth (1 = near) with `DepthInverted`. Exposure: pre-exposure 1,
  exposure scale 1, no texture (SDR sRGB colour; RR expects linear HDR, not changed).
  Reset: the `scene_cut` provider (now an optional need).

Lower is better except detail (1.0 = as sharp as the input; static detail is relative to the
reference). err = mean abs error in 8-bit levels vs the mean of the jittered sources (static
supersampled reference); wobble = static-frame drift; instab = mean abs frame-to-frame change
after warping by the exact engine motion (motion frames); ghost = extra error in disocclusion
regions / on the character vs the unjittered input.

| config | static err | static shimmer | wobble | instab (motion) | ghost disocc | ghost char | detail (motion) |
|---|---|---|---|---|---|---|---|
| a no AA | 2.22 | 0.074 | 0.0020 | 2.18 | 0 | 0 | 1.00 |
| c accumulate + jitter | 2.42 | 1.21 | 0.0052 | **1.25** | 7.2 | 2.33 | 0.64 |
| d dlss_dlaa + engine mv | 2.18 | 0.087 | 0.0019 | 1.36 | **4.2** | **1.81** | 0.69 |
| e dlss_dlaa + engine mv + jitter (+1) | **1.79** | 0.33 | 0.0024 | 1.39 | 6.7 | 2.15 | 0.69 |
| e' same, jitter sign -1 | 3.70 | 0.92 | 0.0570 | 1.57 | 8.0 | 3.07 | 0.60 |
| f dlss_dlaa + compute mv | 3.65 | 0.29 | 0.0025 | 2.20 | 6.0 | 2.15 | 0.75 |
| dlss_dlaa, mv inverted | 2.61 | 0.076 | 0.0021 | 2.03 | 5.9 | 2.02 | 0.74 |

`taa` (b) was re-recorded in a second session (the first replay of a session runs while
Source's auto exposure still adapts, so the first session's `taa` frames are invalid). Same
setup but a different clip, so compare only within that session:

| config (session 2) | instab (motion) | ghost char | detail (motion) |
|---|---|---|---|
| a no AA | 2.50 | 0 | 1.00 |
| b taa + engine mv | 2.08 | **0.91** | **0.93** |
| d dlss_dlaa + engine mv | **1.57** | 1.24 | 0.67 |

GPU ms (`stats.json`, median of 8, GPU shared with a training job, so noisy):

| config | 1080p effect | 1080p total | 4K effect | 4K total |
|---|---|---|---|---|
| taa | 0.55 | 1.19 | 2.40 | 4.21 |
| accumulate | 0.56 | 1.27 | 2.22 | 4.05 |
| dlss_dlaa (RR) | 8.0-11.7 (once 14.6) | 8.7-12.7 | 25.5-26.0 | 28.2-28.6 |

`dlss_dlaa` also needs the depth provider (0.28 ms 1080p, 1.0 ms 4K). Engine motion costs
0.45 / 1.53 ms, compute motion 0.34 / 1.28 ms.

Reading:

- With exact engine motion, DLAA (d) is the most stable output without jitter (instab
  1.36-1.57 vs taa 2.08, no AA 2.2-2.5) and ghosts least at disocclusions, but it softens
  (motion detail 0.67-0.69 vs taa 0.93).
- Jitter (e) helps the static image (err 2.18 -> 1.79) but adds static shimmer
  (0.09 -> 0.33) and disocclusion ghosting (4.2 -> 6.7). That is not a clear win over (d).
- Compute motion (f) loses most of DLAA's stability (instab 2.20 = no AA); engine motion
  is what makes it work.
- Cost: RR is 15-20x taa at 1080p and about 10x at 4K, too much for a default AA.

Not recommended as the Source default: keep `taa` (cheap, sharp) or `accumulate` + jitter.
`dlss_dlaa` + engine motion, without jitter, is an opt-in for users with GPU headroom.

Limits: the 4K run meant as a supersampled reference replayed a different clip with a
different exposure, so it could not be used. The static reference is the mean of the jittered
sources, and the motion metrics are reference-free. No HUD mask is fed to NGX. Crop sheets:
`$REFRAKT_QA_DIR/dlaa/dlaa-main-sheet.png` (its `taa` column is the overexposed first
replay) and `dlaa-taa-sheet.png`.
