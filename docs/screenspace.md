<!-- SPDX-License-Identifier: MIT-0 -->
# Screen-space AO and GI

Screen-space reflections (`refrakt_ssr`, AMD FidelityFX SSSR + denoiser) are
documented in docs/ssr.md.

Two pieces: refrakt's own **`refrakt_gtao`** ambient occlusion (a port of Intel
XeGTAO, built in), and **CRCGI v3** global illumination, a ReShade effect by
another author that refrakt runs unmodified through its ReShade FX path. CRCGI
is fetched onto the user's machine, never bundled (licence below).

## refrakt_gtao

Module `effects/screenspace/` (meson option `-Dscreenspace=`), Stage `Scene`,
before `fog_depth`, `dof`, `bloom`, `bloom_lite` (so the Temporal and FinalLook
stages always come after it). Needs `depth`; uses `hud_mask` and `scene_cut`, and
the `motion` provider when another effect (taa, accumulate) has it live or
`use_motion = 1` starts it.

Why XeGTAO: GTAO's horizon search is the best AO quality per sample of the
permissive options (it integrates the cosine-weighted visibility analytically
per slice instead of counting point samples), Intel tuned its heuristics against
ray-traced ground truth, and it is small (4 passes). AMD FidelityFX CACAO (MIT)
is an ASSAO derivative: cheaper at low quality, but blotchier at equal cost and
5+ passes with an adaptive importance map. Both are MIT; XeGTAO wins on quality
per ms.

Passes (`effects/screenspace/shaders`, XeGTAO code in
`effects/screenspace/third_party/xegtao/xegtao.glsl`, MIT, Intel):

0. **depth smoothing** (`gtao_smooth.comp` horizontal + the prefilter's
   vertical half): edge-preserving bilateral on inverse depth (range tolerance
   3 % relative, sigma `depth_smooth` px at 1080p; see "AO quality");
1. **depth atlas**: inverse depth -> pseudo view z (`refrakt_depth.glsl`
   mapping, `depth_ratio`) in 5 MIPs (XeGTAO's weighted MIP filter), packed in
   one R32F image;
2. **main pass**: XeGTAO slices x steps (quality 0..3 = 1x2, 2x2, 3x3, 9x3),
   in-place normals from depth (edge-aware best-of-4 cross products), packed
   edges for the denoiser;
3. **temporal** (when `motion` is live and `temporal = 1`): accumulates the
   RAW main-pass AO before the denoise (the noise pattern cycles over 64
   frames), `history` frames max, reprojected by the nearest-z motion of the
   3x3, bilinear history with a per-tap depth test (disocclusion, 4 %
   relative), weighted by the motion confidence, clamped into the current 3x3
   (mean +- `history_clamp` sigma) against ghosting; reset on `scene_cut` and
   resize;
4. **denoise**: XeGTAO's edge-aware 3x3 filter, `denoise` passes (default 2);
5. **apply** (full resolution): joint-bilateral upsample from half resolution
   (3x3 tent x depth weight with a slope-aware tolerance), AO multiplied in **linear light** with the GTAO multi-bounce fit
   (Jimenez et al. 2016; albedo = the pixel's colour), skipped on HUD pixels and
   sky.

| Param | Default | Notes |
|---|---|---|
| `intensity` | 1.0 | 0..1 blends, > 1 raises visibility to that power |
| `radius` | 0.35 | view-space radius in units of the nearest distance (pseudo view space z = 1..`depth_ratio`) |
| `min_radius_px` | 6 | lower bound in pixels (unknown depth scale: far geometry still gets crease AO) |
| `quality` | 2 (high, 3x3) | 0 low .. 3 ultra |
| `resolution` | 2 (auto) | 0 full, 1 half, 2 half above 1440p; the governor (`minScale` 0.5) forces half |
| `denoise` | 2 | 0..3 XeGTAO denoise passes |
| `temporal` | 1 | only active with a live motion provider |
| `history` | 8 | frames accumulated with motion |
| `history_clamp` | 1.5 | neighbourhood clamp in sigmas; 0 = off (reference renders) |
| `use_motion` | 0 | 1 starts the motion provider for AO (~0.34 ms 1080p, ~1.3 ms 4K) |
| `depth_smooth` | -1 (auto: AI 2.5, engine 1.0) | depth smoothing sigma, px at 1080p; 0 = off |
| `multibounce` | 1 | colour-preserving AO on bright albedo |
| `falloff`, `power`, `thin_occluders` | 0.615, 2.2, 0 | XeGTAO defaults |
| `fov` | 70 | assumed vertical FOV |
| `depth_ratio`, `max_depth`, `sky_cutoff` | 40, 0.8, 0.02 | as `ssao` |
| `respect_hud` | 1 | HUD pixels (hud_mask) are left alone |
| `confidence` | 1 | fade AO where estimated depth is unsure (depth.2) |
| `edge_guard` | -1 (auto = 1) | far-side silhouette guard strength, 0 = upstream XeGTAO (see "AO halos") |
| `depth_noise` | -1 (auto: AI 0.005, engine 0) | centre bias in inverse-depth units (see "AO halos") |
| `depth_kind` | 0 | 0 auto (AI when depth.2 exists), 1 AI, 2 engine |
| `debug` | 0 | 1 = AO buffer as grey (the "AO only" view, after all fades) |

### AO halos (2026-12-13)

User report: in post mode every AO, above all `refrakt_gtao`, drew a dark ring
on the background a few px outside every foreground object instead of
darkening creases. Reproduced on 6 frames (TF2 heavy/soldier, TF2 badlands,
GMod character, Cyberpunk car and dumpster, Palworld character) at 1080p in a
hidden `kwin_wayland --virtual` post-mode session (`tools/visual-qa/static.sh`),
with AI depth (v6 at model res, shipped upsample + refine) and with the frame's
real engine depth at full res (`depth_kind = 2`, `confidence = 0`: what the
injector sees).

Cause (checked one by one):

- **Not** a pixel offset or a bad upsample: the AI depth edge lands on the
  colour edge (refine), prefilter / upsample / denoise taps are centred, and
  the dark band sits 15-30 px *outside* the silhouette, wider than any filter.
- **The depth itself**: next to silhouettes the model bends the background
  away from the camera (a "moat" a few model texels wide: gmod frame,
  inverse depth 0.228 -> 0.165 right before the character at 0.87; real depth
  is flat). z = 1 / disparity turns that 25 % disparity dip into a steep valley,
  and GTAO darkens the valley: the halo. The same magnification makes model
  noise on far flat ground into walls (speckled AO on grass / roads).
- With engine depth the same rings appear more weakly: background samples near
  a silhouette still collect occlusion from the rising foreground edge.

Fixes (XeGTAO main pass and the `refrakt_ssgi` march):

1. **Far-side silhouette guard** (`edge_guard`, auto 1 for both depth kinds):
   a sample nearer than the receiver by more than the radius and 15 % of z,
   seen within ~18 deg of the view ray (a jump towards the camera, not a
   floor rising into a crease), ends that slice side and drops the occlusion
   the side gathered before it (the moat / ramp in front of the silhouette).
2. **Centre bias in inverse depth** (`depth_noise`, auto 0.005 on AI depth, 0
   on engine depth): estimated depth has a roughly constant error in
   inverse-depth units, so the receiver is pushed towards the camera by a
   constant inverse-depth step instead of XeGTAO's 0.08 % of z: near surfaces
   (characters, props) keep their AO, far relief below the model's noise no
   longer occludes.

Kept as they were (checked): the half-res prefilter (farthest depth where a
2x2 block straddles a silhouette), the depth-weighted joint bilateral upsample
and XeGTAO's edge-aware denoise (edges from the same view z, threshold 1.1 %).

Halo metric (`tools/visual-qa/ao_halo.py`): mean darkening (points, 1 - AO of
the AO-only view) in the background band 2-12 px outside silhouettes of the
real depth (log inverse-depth jump > 0.3) vs concave creases away from
silhouettes and flat areas. Before -> after, `refrakt_gtao` defaults
(intensity 1):

| frame | AI halo | AI crease | AI flat | engine halo | engine crease |
|---|---|---|---|---|---|
| cp2077 car | 13.4 -> 6.5 | 10.6 -> 6.3 | 9.2 -> 5.8 | 18.7 -> 14.1 | 15.4 -> 14.9 |
| cp2077 dumpster | 15.2 -> 7.4 | 7.2 -> 4.1 | 7.2 -> 4.2 | 3.6 -> 2.6 | 3.4 -> 3.3 |
| gmod character | 8.5 -> 3.7 | 3.9 -> 2.1 | 3.8 -> 1.6 | 3.9 -> 2.2 | 3.8 -> 3.8 |
| palworld character | 14.7 -> 4.9 | 8.9 -> 5.6 | 8.6 -> 4.2 | 26.7 -> 17.2 | 29.3 -> 26.0 |
| tf2 badlands | 10.4 -> 3.2 | 14.3 -> 7.4 | 7.1 -> 4.2 | 11.8 -> 8.1 | 12.5 -> 12.2 |
| tf2 heavy/soldier | 2.8 -> 1.3 | 7.8 -> 3.6 | 7.5 -> 3.5 | 13.3 -> 9.0 | 10.0 -> 9.6 |

AI depth: the halo excess over flat areas (the visible ring) drops from 4-8
points to 0-3 on the frames with characters; overall AO is lighter because
far-field AO on AI depth was mostly noise (flat areas were as dark as
creases). Engine depth: halo -25 to -45 %, crease AO kept within 0-11 %.
`refrakt_ssgi` (default settings, debug 1): AI halo 5.6 -> 2.8, 5.9 -> 2.5,
1.7 -> 0.9, 6.8 -> 2.1, 4.1 -> 1.0, 0.7 -> 0.3; engine halo -20 to -38 %,
crease within 0-13 %. Guard alone (no bias) on AI depth: halo -25..-35 %,
crease unchanged; the bias does the rest.

Effects apply: every "final" run differs from the unprocessed frame on 8-45 %
of the pixels (> 1/255; A/B column of the tool), and `debug = 1` shows the AO
buffer after all fades ("AO only").

Cost (RTX 5060 Ti shared with depth training, `REFRAKT_SS_PROFILE` p10,
interleaved): `refrakt_gtao` 1080p 0.535 -> 0.565 ms (+5.6 %), 4K 0.81 -> 0.84
ms (+3.7 %); `refrakt_ssgi` AO 1080p 0.95 -> 0.97 ms (+1.8 %), 4K +1.7 %.

Sheets: `$REFRAKT_QA_DIR/ao/` (`<effect>_<frame>_<v6|real>.jpg`: before
and after rows of colour | depth | AO only | final, plus 1:1 crops at the
densest halo band; `metrics.txt`).

### AO quality (2026-12-14)

User report: GTAO blocky / stair-stepped, speckled, flickering. Causes found:
- AI depth arrives as R16F upsampled from the 518x294 model: fp16 terraces on
  floors and model-texel facets made the in-place normals stair-step, so AO
  was blocky and speckled even at full resolution (a full-res, 256-frame
  reference on raw AI depth still had noise 4.2). Fix: edge-preserving
  bilateral depth smoothing before the atlas (pass 0); silhouettes (>3 %
  relative jump) are untouched, so the halo guard keeps working.
- the bilinear 2x2 upsample with a fixed depth tolerance rejected neighbours on
  steep surfaces (blocks at half res): now a 3x3 tent with a slope-aware
  tolerance; the depth.2 uncertainty fade was blocky in model cells: now a
  5-tap blur (mean/max mix, the max keeps the halo metric from regressing).
- temporal: accumulating raw AO before the denoise instead of the denoised AO
  after it (the old order kept blurring the history). Without motion there is
  no accumulation: tested a static history with per-pixel still detection
  (colour + depth): on a 40-frame pan it ghosted (err 1.40 vs 0.94 engine
  depth) and rotating noise without accumulation flickers, so the fixed noise
  pattern + spatial denoise stays. Motion is not live in any preset (cost above
  the budget as a default); `use_motion = 1` turns it on.
- resolution: at 4K full-res low/medium is worse per ms than half-res high
  (4K err 2.76 / 1.38 vs 0.83), so the auto policy stays.

Measured with `tools/motion-eval/ss_eval.cpp` (`refrakt-ss-eval`, headless,
one effect on PNG frames + depth), `tools/visual-qa/ao_quality.py` (noise = HF
energy on flat regions, stair = staircase energy along depth edges, err vs the
reference, halo) and `tools/visual-qa/ao_pan.py` (flicker after GT-flow warp on
a pan). 6 scenes, mean, x100 AO units, v6 AI depth / engine depth:

| | noise | stair | err | halo | ms |
|---|---|---|---|---|---|
| 1080p before (AI / engine) | 1.74 / 2.09 | 1.44 / 3.26 | 1.39 / 2.09 | 4.49 / 8.87 | 0.56 |
| 1080p after | 0.87 / 1.90 | 0.91 / 3.20 | 0.68 / 1.83 | 3.53 / 8.93 | 0.71 |
| 1080p after, motion live | 0.75 / 1.73 | 0.81 / 2.60 | 0.67 / 1.73 | 3.70 / 9.21 | 0.78 |
| 4K before | 1.66 / 2.26 | 0.89 / 1.77 | 1.33 / 2.11 | 3.90 / 7.36 | 2.6 |
| 4K after | 0.90 / 1.99 | 0.49 / 1.47 | 0.83 / 2.10 | 3.06 / 6.62 | 2.4-2.8 |

Pan (downtown, 40 frames; flicker / err): no motion AI 1.34 / 0.96 -> 1.17 /
0.66, engine 0.36 / 0.94 -> 0.35 / 0.94; with motion AI 0.84 / 1.32 -> 0.88 /
1.02, engine 0.085 / 1.23 -> 0.092 / 1.20. ms on a shared GPU (+-0.3 ms at 4K).
`refrakt_ssgi` got the same depth smoothing and upsample: 1080p noise 1.04 ->
0.41, stair 0.58 -> 0.39, err 0.53 -> 0.33, halo 0.80 -> 0.70, +0.12 ms (4K
about +0.6 ms). Sheets: `$REFRAKT_QA_DIR/ao-quality/` (`metrics.txt`).

### Cost

GPU time from refrakt's per-effect timer on an RTX 5060 Ti, static frames in a
hidden `kwin_wayland --virtual` session. The GPU was shared with other jobs, so
these are upper bounds; typical values are given, spikes are left out.

| Effect / setting | 1080p | 4K |
|---|---|---|
| `refrakt_gtao` quality 2, full res | ~0.5 ms | 2.4 ms |
| `refrakt_gtao` quality 2, half res (4K `auto` default) | 0.18 ms | 1.8 ms |
| CRCGI v3 pixel-shader build, upstream defaults | ~4-5 ms (spikes to 15) | ~17.5 ms |

CRCGI settles in about 150 frames on a static frame (the mean difference to
the final frame is below 0.1/255 from frame 300 on) and does not drift
afterwards.

## CRCGI (global illumination)

[CRCGI](https://github.com/FlibbertigibbetLollygagger/CRCGI-Compensated-Radiance-Cascade-SSGI)
(Compensated Radiance Cascade GI) by **FlibbertigibbetLollygagger**: radiance
cascades over a fake G-buffer rebuilt from depth, multibounce, sky light, its own
CTAO contact shadowing, off-screen memory, temporal accumulation driven by its
own image-based motion estimate. refrakt runs the **pixel-shader build**
(`Pixel Shaders/CRCGI_v3_PixelShader.fx`, technique `CRCGI_v3`); the faster
compute build needs a Windows ReShade add-on and cannot run here.

Licence (the repository's `LICENSE`, quoted in full):

> CRCGI licence (author's terms)
>
> Do not rip it off as a seperate global illumination shader.
> You are permitted to use the geometry reconstruction code, ideas, etc.
> The only thing that is not allowed is ripping it off and selling it.
> Use anything you want from this project to further your own projects.
> Provided as is, legal gibberish, blah blah. We do not care about that crap over here.
> Go ham on the project if you want to, terms are clear.
> This is an honor based licence, not exclusivity.
> Be honorable.

refrakt is MIT-0 (anyone may resell it), so CRCGI is **not** vendored or forked:
it is downloaded unmodified from its repository into the user's shader
directory (`~/.local/share/refrakt/shaders/crcgi/CRCGI_v3.fx`, the name the
upstream install instructions use) and credited by name. Effect name:
`fx:crcgi/CRCGI_v3.fx:CRCGI_v3`.

Known-good commit: `b9fb6a9356cf4c8f1a9286c9c9693bfecc2723ac` (2026-12-09).
It compiles with refrakt's ReShade compiler without changes (`refrakt-fx-check
--validate`: valid SPIR-V 1.0, 55 passes); building the pipelines takes ~15-30 s
the first time.

Depth: CRCGI reads `ReShade::GetLinearizedDepth` and rebuilds positions as
`uv * depth`, so it needs depth proportional to view distance. refrakt's default
ReShade depth mapping is `1 - inverse depth`, which puts the nearest surface at
the camera: CRCGI then smears bright bounce light (strong red glow from a
weapon effect onto the whole character in TF2). Set

```ini
[fx]
depth_ratio = 40
```

to give all ReShade effects view-proportional depth `1 / (1 + inv * (R - 1))`
(near = 1/R, far = 1), the same pseudo view space refrakt's own depth effects
use. The `Cinematic-GI` preset sets it.

Tuning: the upstream defaults (`Intensity` 1.7) are tuned for The Witcher 3 and
turn warm scenes orange/red (TF2 rooms, characters glowing). `Cinematic-GI` uses
`intensity = 0.8` and `saturationboost = 0.8` under
`[effect.fx:crcgi/CRCGI_v3.fx:CRCGI_v3]`, which gives a subtle warm bounce
(mean change about 8/255, down from about 21/255).

Engine vs model depth: with engine depth CRCGI is clean. With model depth
(refraktd) bounce is plausible in shaded areas, but bright sky regions get dark
blotches, so injector mode with engine depth is preferred.

### LumeniteFX LSGI (not used)

LumeniteFX by Afzaal "Kaido" (AGNYA License Rev 1.4: all rights reserved,
redistribution only via official links, modifications need permission; BYO only)
has SSGI as `Lumenite_LSGI` (`Shaders/lumenite_LSGI.fx`), fed by `Lumenite_Kernel`
(`Shaders/lumenite_Kernel.fx`). Both compile under refrakt, but LSGI reads normals
and flow from textures that the Kernel effect shares across effects
(`Kernel::tNormals`, `Kernel::tFlow`). refrakt's ReShade runtime does not share
textures between effects yet, so LSGI produces a pixel-identical image. It is not
a working alternative until cross-effect shared textures are supported.

## Presets

`data/presets/Cinematic-GI.ini`: `refrakt_gtao` (intensity 0.5, CRCGI already
shadows contact areas), CRCGI (intensity 0.8, saturationboost 0.8), light bloom, vibrance, sharpen, vignette, auto
order, `[fx] depth_ratio = 40`.

`Realism.ini` / `Realism-DLSS5.ini`: GTAO 0.55 + CRCGI at 0.6 (saturation
boost 0.7, so warm scenes do not glow) + light `fog_depth` haze + filmic
tonemap + light bloom + gentle sharpen (+ dlss5). `Cinematic.ini` and
`Performance.ini` use `refrakt_gtao` too. (The presets stay on `refrakt_gtao`:
`refrakt_ssgi`, docs/ssgi.md, is an opt-in alternative until it is no slower
than GTAO for AO-only and its GI has passed the ghosting test.) Table with costs:
docs/depth-effects.md "Presets".

## Not done

- (Done since: own SSGI `refrakt_ssgi`, visibility-bitmask AO + short-range GI
  built for AI depth and motion vectors, opt-in (presets keep `refrakt_gtao`);
  see docs/ssgi.md. CRCGI stays the opt-in heavy GI.)
- SSR: no roughness/metalness or G-buffer is available; a heuristic (luma or
  normal-up planes) reflects diffuse surfaces and HUD-free sky alike and looked
  wrong in quick tests of the idea, so it is not shipped.
