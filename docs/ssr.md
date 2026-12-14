<!-- SPDX-License-Identifier: MIT-0 -->
# refrakt_ssr (screen-space reflections)

Native effect, Stage Scene, `effects/screenspace/src/ssr_effect.cpp`.

## Origin and licensing

It is built on **AMD FidelityFX SSSR 1.5** (stochastic screen-space reflections:
hierarchical-depth traversal, tile classification, ray lists) and the
**FidelityFX reflections denoiser** (reproject, prefilter, resolve temporal).
Both come from FidelityFX-SDK v1.1.4 under MIT and are vendored unchanged except
for the marked local changes. They live in
`effects/screenspace/third_party/fidelityfx-sssr/`; README.refrakt there lists
the source, the commit and the changes. Licences:

- AMD's licence text and headers are kept; those files are SPDX MIT.
- refrakt's host code and its two passes are MIT-0.
- THIRD_PARTY.md has the notice.

This is the same precedent as XeGTAO for `refrakt_gtao`.

## Pipeline (per frame)

| Pass | Source | Resolution |
|---|---|---|
| `ssr_prep` | refrakt | trace (half by default) |
| depth hierarchy (SPD, 7 mips) | AMD | trace |
| classify tiles → ray list, denoiser tile list | AMD | trace |
| blue noise (Sobol + scrambling tables) | AMD | 128² |
| indirect args | AMD | 1 group |
| intersect (indirect) | AMD | rays |
| reproject → prefilter → resolve temporal (indirect) | AMD | 8x8 tiles |
| `ssr_apply` | refrakt | full |

**`ssr_prep`** turns refrakt's providers into SSSR's inputs:

- inverse depth;
- view-space normals (depth-derived, best-of-two-sides);
- roughness + reflectivity heuristic;
- hit confidence (HUD mask, AI-depth silhouette guard);
- linear colour;
- uv motion.

**`ssr_apply`**:

- depth/normal-aware 3x3 upsample;
- Schlick Fresnel;
- detail restore (`lin - halfColour`, so misses are exactly the source pixel);
- composite `mix(colour, reflection, reflectivity × F)` (`blend 1` = additive);
- HUD skip.

**Camera.** A post effect has no camera. `ssr_logic.h` builds a synthetic
perspective camera (`fov` param, default 70°) whose reversed-Z device depth is
refrakt's inverse depth: z = 1 is the nearest thing in view, z = `depth_ratio`
is the far end (default 40). View = identity. The denoiser's previous-frame
projection uses the motion provider (local change 5).

**Misses.** A miss returns the pixel's own colour (local change 3, instead of
SSSR's environment map). Reflections therefore fade back into the picture at
screen edges, on misses and on rough surfaces: no hard cutoff and no black.

**Hit confidence.** SSSR's own confidence covers screen edges, back faces and
thickness. It is multiplied by the hit texel's confidence (local change 4):

- 0 on the HUD;
- with AI depth (`edge_guard` auto), lowered where depth.2 says the depth is
  unsure or on depth discontinuities. Halos are then not reflected.

## Reflectivity without material data (the heuristic)

`reflectivity = strength × mix(walls × gloss², floor, up) × planar × mix(0.3, 1, gloss)`.
It is then reduced by depth-edge, uncertainty (`confidence`), HUD and max-depth fades.

- **up:** normal facing up (smoothstep 0.55–0.85 of N.y). Down-facing (ceilings) gets 0.
- **planar:** inverse depth is linear across a plane, so a small relative second
  difference means planar. `planar_tolerance` scales it; engine depth is twice as strict.
- **gloss:** low local colour detail (4x4 luma std / mean).
- **roughness:** `mix(roughness_max, roughness_min, gloss × planar) + roughness_bias`, perceptual.
  SSSR traces only below `roughness_threshold` (on alpha = roughness²); rougher pixels keep their colour.

With the injector's G-buffer providers (Unreal, Cyberpunk 2077; docs/contracts.md "G-buffer
providers", docs/engine-profiles.md) and `gbuffer` on (default), `ssr_prep` uses them instead: a
normals texel with A > 0.5 replaces the depth normal (and counts as planar); a material texel with
A > 0.5 gives roughness (R, plus `roughness_bias`), reflectivity (`strength` x G) and a per-pixel F0
(B), which `ssr_apply` uses in the Fresnel term instead of the `f0` parameter. Sheets:
`~/Pictures/refrakt-qa/engine-profiles/*_gbuffer_ssr_sheet.png`.

Debug views (`debug`):

| Value | View |
|---|---|
| 1 | reflection |
| 2 | amount (reflectivity × Fresnel) |
| 3 | reflectivity mask |
| 4 | roughness |
| 5 | normals |
| 6 | hit confidence |
| 7 | raw SSSR without the denoiser |

## Parameters (main ones)

- **Reflectivity:** `strength` 1, `floor` 0.7, `walls` 0.15, `f0` 0.06.
- **Roughness:** `roughness_min` 0.15, `roughness_max` 0.4, `roughness_threshold` 0.2.
- **Composite:** `blend` (0 mix, 1 add).
- **Trace:** `resolution` (0 full / 1 half, default half); the governor's scale < 1 forces half.
  `quality` (32/48/64/128 steps; auto = 64, or 48 above 1440p). `temporal`, `temporal_stability` 0.7.
- **Depth geometry:** `thickness` (auto: AI 0.4, engine 0.15 view units). `normal_px` (auto: AI 3, engine 1).
- **Depth handling:** `depth_kind` (auto: AI when depth.2 is bound). `edge_guard` (auto: on for AI).
  `confidence`, `depth_ratio`, `fov`, `max_depth`, `sky_cutoff`.
- **HUD:** `respect_hud`.
- **Engine materials:** `gbuffer` (default on; no effect without the G-buffer providers).

**Requirements.** Vulkan 1.1 with subgroup basic / arithmetic / ballot / shuffle /
quad in compute (SSSR, SPD). Without them the effect logs a warning and is
skipped.

## QA (2026-12-14)

Hidden `kwin_wayland --virtual`, muted `tools/visual-qa/static.sh`, dataset
frames with AI depth (v6 through the shipped upsample) and engine depth.
Sheets are in `$REFRAKT_QA_DIR/ssr/` (source / amount / AI / engine):

- **GMod (gm_atomic):** the concrete floor reflects the character and the room
  (reflection view). The silhouette guard leaves a dark outline instead of a halo.
- **TF2:**
  - 2fort interior: floor reflections.
  - Earlier defaults reflected the map screen on the ceiling. Fixed: ceilings 0,
    walls need gloss².
  - badlands (outdoor, textured): almost nothing, which is intended.
- **Cyberpunk:** the wet plaza already has the game's SSR. Ours adds faint extra
  reflections under the bench and NPCs. Recommendation: off for Cyberpunk
  (docs/ssr-cubemaps.md).
- **Default look:** conservative. Physically, F0 0.04–0.06 at the usual camera
  angles is a weak reflection; `strength` 2 or `f0` up gives the "wet floor" look.

Known limits:

- The static-image runs cannot exercise the HUD mask (it is temporal) or motion.
  A reflected HUD shows in the cp2077 corridor frame.
- AI-depth planarity shows faint horizontal banding in the amount view.

GPU cost (refrakt per-effect timer, RTX 5060 Ti, the GPU was shared with
training at 70–100 % load):

| Setting | Cost |
|---|---|
| 1080p, half-res trace (default) | **0.57–0.58 ms** (min / p10 of 9 snapshots, two runs) |
| 1080p, full-res trace (the same trace pixel count as 4K default) | 2.34 ms min |
| 4K default | not measurable cleanly: min 4.6–6.9 ms with the motion provider inflated 12–20x by contention (0.32 ms at 1080p → 4–6 ms) |

The 4K estimate from the full-res proxy is about 2.3–2.6 ms, and auto quality
already drops to 48 steps there. Re-measure on a quiet GPU before calling the
4K budget (≤ 2.5 ms) met.
