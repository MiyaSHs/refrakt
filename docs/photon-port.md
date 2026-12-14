<!-- SPDX-License-Identifier: MIT-0 -->
# Photon -> refrakt port survey

Photon (github.com/MiyaSHs/photon, MIT-0, the user's GMod mod; read-only clone at
`~/.cache/refrakt/ref/photon`) adds rendering and CPU features to 64-bit GMod. The user approved reusing its
code in refrakt (2026-12-14). This file inventories every Photon feature, classifies it, and gives the order in
which to bring the portable ones over. Survey date 2026-12-14, Photon `main` as cloned.

Classes:

- **A** generic refrakt effect: a pure image / depth / motion pass, works in any game (post and injector mode);
- **B** Source-wide through the injector (`docs/injector.md`, Source profile in `docs/engine-profiles.md`): needs
  draw-level information (per-draw constants, material or texture identity, draw replay, light data, map file);
- **C** GMod-only (Lua, gameplay, physics, engine.dll internals of one GMod build): stays in Photon.

## How Photon hooks the game (and what refrakt has instead)

| Photon level | What it is | refrakt equivalent |
|---|---|---|
| ShaderApi proxy (`src/proxy_shaderapi`) | Photon's `shaderapidx9.dll` wraps the stock one (C vtables, `wrap.c`); sees every material snapshot, matrix (`MatrixMode`/`LoadMatrix`), texture creation with its name, light (`SetLight`), and the D3D9 device (`d3dconst.c`, `dmirror.c` state mirror) | Vulkan layer in injector mode: sees DXVK's Vulkan commands only. Camera from constant-buffer scans (`cam_logic`), depth copy, pre-UI split. No material names, no light descs, no matrix calls |
| Shader DLL (`src/shaderdll`) | replacement SM3 builds of VertexLitGeneric / bump / skin with Photon light blocks | none (would mean patching DXVK's generated SPIR-V) |
| Vulkan bridge (`vkbridge.c`) | Photon's own Vulkan passes inside DXVK's D3D9 frame (FSR2, path tracer, Hi-Z, props) | refrakt's chain already is Vulkan |
| Engine detours (`p6.c`, `lights.c`, `l4work.c`, `cvar.c`, ...) | reads/patches engine.dll internals by validated byte patterns and offsets of one GMod build | none; Source-wide code cannot rely on one build's offsets |
| CPU module (`modules/cpu`, `photon_cpu.dll`, replacement `lua_shared`) | physics, ticks, file system, Lua, bones | out of scope (not rendering) |
| Lua (`src/lua`, `modules/cpu/lua`, shader packs) | menus, pack API, corpse rules | refrakt panel / presets / ReShade .fx |

Licence note: everything in Photon is MIT-0 **except** `src/shaderdll/hlsl/*.fxc` (derived from the Source SDK 2013
shaders, Valve copyright) and the vendored FSR2 (MIT) / DXVK (zlib). Do not copy the `.fxc` files into refrakt;
the per-pixel light maths in `photon_*_ps.h` is Photon's own (MIT-0) but only makes sense inside those shaders.

## Inventory and classification

Effort: S < 1 day, M 1-3 days, L about a week, XL several weeks (agent time). Value: for refrakt users, 1 (low) .. 3 (high).

### Rendering (ShaderApi proxy, shader DLL, Vulkan bridge)

| Feature | What it does | How / key files | Class | Effort | Value | Overlap with refrakt | Notes |
|---|---|---|---|---|---|---|---|
| Toon outlines (TOON) | dark lines on depth silhouettes and creases | fullscreen pass over the main view's depth; `shaders/outline_ps.hlsl`, `shadows.c` `toon_outline_pass` | **A** | S | 2 | none | **Ported: `outline`** (this branch). Photon itself removed toon on 2026-11-11 ("make it from scratch later"); refrakt's is opt-in, in no preset |
| Cartoon texture filter (pack example) | smooth, brightness bands with hue kept, saturation, Sobel ink | texture stage (`texfilter.c`) running pack HLSL once per base texture; `tests/packs/photon_pack_toontex.lua` | **A** (screen-space variant) / B (texture stage) | S | 2 | none | **Ported as `toon`** on the finished frame (cel-shades the lighting too); bands on sqrt(brightness) so dark scenes keep shapes |
| Texture stage for shader packs | runs a filter shader once per base texture into a half-size copy and binds it | `texfilter.c` (texture creation + SetTexture hooks) | B | L | 1 | none | Vulkan route: intercept `vkCmdCopyBufferToImage` of sampled BCn/RGBA images, filter into a copy, redirect the image view (alias). Works in any game, but niche (stylised looks only) |
| Screen passes for shader packs | Lua-registered HLSL ps_3_0 passes with frame, depth, inverse view-projection, eye, previous frame, model motion, normals | `packs.c`, `src/lua/autorun/client/photon_packs.lua`, `docs/SHADER_PACKS.md` | (A) | M | 1 | ReShade .fx support (`docs/fx.md`) covers the user need | not worth a second shader language; the useful idea is exposing **world position (inverse view-projection + eye)** to effects in injector mode, see "camera uniforms" below |
| Height fog (pack example) | fog thick below a world height, from depth + inverse view-projection | `tests/packs/photon_pack_example.lua` (heightfog) | B-lite | S | 2 | `fog_depth` is distance-only | **Ported: `fog_depth` `height_fog`** (camera uniforms; Photon's density profile, integrated in closed form instead of ray-marched); distance fog when the camera is unknown |
| Volumetric fog with sun shafts | ray-marched height fog + pack volumes, sun visibility from Photon's sun shadow map, HG phase | `fog.c`, `shaders/fog_ps.hlsl`; volumes via `photon_cpu.Push("volumes")` | B | M (after sun shadows) | 2 | `fog_depth` | without the sun map: height fog + god rays from the depth only; full version needs the sun shadow map (below) and the sun direction (BSP `light_environment`) |
| Vignette + animated grain (pack example) | as named | pack example | A | - | - | `vignette`, `film_grain` exist | skip |
| Ghost trails (pack example) | blends the previous final frame | `tests/packs/photon_pack_trails.lua` | A | S | 1 | none (needs output history) | skip unless asked |
| TAA | Halton jitter through `LoadMatrix`, world-space reprojection with last frame's unjittered matrix, **distance-from-eye disocclusion check** (2 % + 4 units + slope), YCoCg 3x3 clamp, **5-tap Catmull-Rom history**, CAS-style sharpen | `taa.c`, `shaders/taa_ps.hlsl`, `taa_dist_ps.hlsl`, `taa_sharpen_ps.hlsl` | (B) | - | - | **owned by the TAA / jitter / MV agent**: refrakt `taa` + `engine_jitter` (viewport shift) + engine-reproject | Photon's resolve is better than refrakt `taa` in two points worth handing to that agent: the eye-distance history test (refrakt only has the 2 % relative depth test in engine-reproject) and the Catmull-Rom history (refrakt taa is bilinear; docs/injector.md shows taa shimmers with jitter). Not touched here |
| Per-object motion vectors | moving models' draws replayed at the view's end with last frame's bones / model matrix and last frame's unjittered view-projection | `dmirror.c` (`photon_dmirror_velocity`), `shaders/velocity_vs.hlsl`, `velocity_ps.hlsl`, `fullmv_ps.hlsl` | B | XL | 3 | **owned by the MV agent** (engine-reproject hands dynamic pixels to optical flow) | Vulkan route = draw replay (below) + previous bone constants (DXVK constant buffer of the previous frame per draw, matched by draw identity). Not touched here |
| Temporal upscale (TAAU) and FSR 2.2 | render scale via the engine's `mat_viewportscale`-style corner, jittered, upscaled with Photon TAAU or FSR2 on the Vulkan bridge | `taa.c`, `shaders/taau_ps.hlsl`, `upscale_ps.hlsl`, `fsr2.c` | B | M | 3 | `accumulate` (FSR2, native res), `dlss_dlaa`, jitter design "next step (lower render res)" | Source-wide route without a resize: `+mat_viewportscale 0.67` is a Source convar; the injector already reads the sub-rect viewport (depth resolve, `docs/injector.md`), so `accumulate`/DLSS could upscale the corner to the full frame. Belongs to the temporal agent; listed so it is not lost |
| Sun shadows | real-time sun shadow map (2 cascades, 1024-4096 px) of props/players/NPCs, applied in screen space on the lit frame | `shadows.c` (map + apply), `dmirror.c` (replay of model draws into the map with the sun's ortho matrix), `shaders/shadow_ps.hlsl`, `shadow_soft_ps.hlsl`, `castalpha*_ps.hlsl`, `worldcast*_vs.hlsl`; sun from the map (`p6sun.c`, `src/ambient/sun_vis.c`) | **B** | XL | 3 | none (refrakt has no shadows) | the headline Photon feature. Needs: (1) **draw replay** of recorded DXVK draws into a refrakt depth target with `cViewProj` (c8-c11) / `cModelViewProj` (c4-c7) replaced in a copied constant buffer; (2) sun direction from the map's `light_environment` (BSP entity lump; needs the map path: `map` command line / log / opened-file tracking); (3) screen-space apply with the engine camera and depth (`shadow_ps` maths). Risky: replaying draws must not disturb DXVK state (own command buffer, own pipeline variants with depth-only fragment) |
| Lamp shadows (L1) and re-baked lamp shadows (L3) | up to 4 map lamps with real-time shadow atlases; lamp visibility re-baked as signed-distance bricks | `shadows.c`, `shaders/lampshadow_ps.hlsl`, `l3work.c`, `src/ambient/l3_bake.c`, `shaders/l3ratio_ps.hlsl` | B | XL (after sun shadows) | 2 | none | same replay infrastructure + BSP worldlights; L3 bake (pure C, BSP only) could run offline per map |
| Per-pixel model lighting (VLG / bump / skin swap, light grid P5) | replaces GMod's SM2 model shaders with SM3 builds lighting per pixel from engine lights + a light grid | `vlg.c`, `src/shaderdll/hlsl/*.fxc`, `photon_light*_ps.h`, `lights.c`, `lgwork.c`, `src/ambient/lg_*.c` | C | - | - | - | shader replacement + engine light reads + Valve-derived HLSL. Through Vulkan it would mean rewriting DXVK's SPIR-V per material: not realistic |
| Ambient volume (P3), cubemap pick + two-cubemap blend (P4), envmap specular occlusion (P1 "glow fix"), P6 light setup skip | per-pixel ambient from a baked volume; nearest-visible cubemap and blend; scaling cubemap reflections by local light | `ambvol.c`, `ambwork.c`, `cubemap.c`, `cubework.c`, `p6.c`, `p6sun.c`, `photon_ambvol_ps.h`, `photon_cubeblend_ps.h`, `photon_envocc_ps.h`, `src/ambient/amb_*.c` | C | - | - | refrakt SSR (cubemap topic dropped by the user 2026-12-14) | all live inside the replaced shaders and engine light setup |
| PBR packs + per-material roughness / metalness | roughness from `$phongexponent` (Blinn-Phong -> GGX), `$envmap` pulls toward glossy, metalness from `$surfaceprop` / path keywords; priors calibrated on ambientCG | `src/lod/mtl_pbr.c` (pure C, 143 lines), `pbrpack.c` (atlases of downloaded maps) | **B** | M (rules) / L (live) | 3 | **Source material-aware SSR** (CHECKLIST, user idea 2026-12-14), `material` provider plan | `mtl_pbr.c` is exactly item (b) of that checklist entry (offline VMT parse); reuse it as-is (MIT-0). Live use needs texture identity in Vulkan: hash the top mip of each texture upload (`vkCmdCopyBufferToImage`) and match it against hashes of the game's VTFs (VPK scan, offline cache), then per draw: bound base texture -> material -> roughness/reflectivity into a material target written by a replayed or extra draw. Cheaper first step: the envmap-sampling draw detection from the checklist (a) |
| Real-time path tracer (PT-RT) | voxelised BSP (8-unit bricks, cascades), one bounce + lamp per pixel at half res, radiance cache, a-trous denoise, contact AO, composite over flat lightmaps | `ptrt.c`, `shaders/vk/ptrt_*.comp`, `ptrt_vox.glsl`, `atrous.comp`, `shaders/ptrt_comp_ps.hlsl`, `src/ambient/vox_*.c`, `l4work.c` mode 3 | B (partly) | XL | 2 | `refrakt_ssgi` (screen-space GI) | the trace only needs the map BSP + engine camera + depth, all available to the injector for Source. But Photon's composite relies on flat lightmaps patched into engine memory (C); in refrakt it could only add bounce light on top of baked lighting (an SSGI with off-screen geometry). Later, if ever |
| Contact AO (PT-RT) | 8 directions x 4 steps horizon AO in world units, "nearer side" depth normals, rejects near-coplanar taps | `shaders/vk/ptrt_ao.comp` | A | S | 1 | `refrakt_gtao`, `refrakt_ssgi`, `ssao` | refrakt's GTAO is better; the tap-rejection rule for grazing floors could be checked against GTAO's stair artefacts |
| A-trous denoiser | 5x5 B3 edge-aware, eye-distance + normal + brightness stops widened for fresh pixels | `shaders/vk/atrous.comp` | A (utility) | S | 1 | ssgi / ssr denoisers | the "widen the brightness stop by 1 + 4/frames" rule is a cheap idea for ssgi's denoiser |
| Path-traced baked lightmaps (L4) | path-traces the map's lightmaps once (cached), writes them into engine memory | `l4work.c`, `src/ambient/l4_bake.c` | C | - | - | - | needs engine memory writes (`R_RedownloadAllLightmaps`) |
| Nanite (Photon draws static props) | draws `sprp` static props on the Vulkan bridge with its own mesh/texture loading | `nanite.c`, `shaders/vk/nanite_props.*`, `src/lod/mdl_mesh.c`, `mtl_tex.c`, `src/ambient/bsp_props.c` | C | - | - | - | performance feature, engine-specific |
| Hi-Z / occlusion culling of model draws | skips hidden `DrawModelExecute` calls | `hiz.c`, `shaders/vk/hiz.comp`, `cull.c` | C | - | - | - | skipping draws from a Vulkan layer is unsafe (state, queries); perf only |
| Water view skip / clip (with CPU module) | occlusion query on water draws; CPU skips reflection/refraction views when no water is visible | `waterq.c`, `modules/cpu/src/water.c`, `waterclip.c` | C | - | - | - | engine view hooks |
| Texture streaming | lower mips until needed | `texstream.c` | C | - | - | - | |
| Auto LOD | generates LODs for single-LOD models (quadric collapse) | `src/lod/lod_*.c`, `lodwork.c` | C | - | - | - | model files, GMod content |
| Dynamic quality (DYN) | holds a target fps by stepping an ordered list of CPU/GPU savings, engaging on the p99 trend | `dynq.c`, `modules/cpu/src/dyn.c` | A (idea) | M | 2 | refrakt's governor fields (`importance`, `minScale`) | **Ported: `[general] fps_target`** (core `fps_target.h`, docs/depth-effects.md "Frame-rate target"): Photon's rules (p99 1.5 s vs 90 %, trend, learned savings, did-not-help hold, LIFO release with probation) over refrakt steps (AO/SSR/GI samples and resolution, AI depth rate). No CPU/GPU side split: refrakt has only GPU steps, a step that does not help holds the controller instead |
| Per-pass GPU timing, diagnostics, frame CSV | D3D9 timestamp queries per Photon pass; call counts | `passtime.c`, `frames.c`, `diag.c` | - | - | - | refrakt has GPU timers + stats.json | nothing to port |

### CPU module and Lua (all class C)

`modules/cpu`: corpse / dropped-loot rules and cleanup (`photon_cpu_corpses.lua`), physics governor
(`physgov.c`, slows physics instead of the frame), tick cap (`tickcap.c`), O(1) `IsPhysicsObjectValid`
(`physvalid.c`), bone setup dedup (`probe_bones.c`), failed-lookup file-system cache (`fs_cache.c`),
`ents.FindByClass` cache and Entity `__index` (Lua), CPU side of DYN (`dyn.c`), replacement `lua_shared`
with LuaJIT patches (`lua_shared/`, `luajit/`), profilers and the multiplayer log. Lua menus
(`photon_menu.lua`, `photon_cpu_menu.lua`) and the pack API (`photon_packs.lua`). All are GMod
gameplay / engine internals: they stay in Photon. Only DYN's controller idea is listed above.

## Infrastructure refrakt would need for the B features

1. **Camera uniforms for effects** (S-M): injector mode already finds the Source view-projection per frame
   (`frames.jsonl "viewproj"`); expose it (and its inverse, the eye, last frame's) to effects as an optional
   uniform block (`optionalNeeds: camera`). Unlocks height fog, world-space fog volumes, Photon-style
   world-space TAA tests, the sun-shadow apply. Contract change in docs/contracts.md first.
2. **Draw replay from recorded Vulkan commands** (XL, the big one): record per draw on the main depth
   (pipeline, vertex/index buffers, descriptor / push-data addresses incl. DXVK's constant buffer), then
   re-issue chosen draws in refrakt's own command buffer into refrakt's own targets with a patched copy of
   the constant buffer (`cViewProj` rows found by `cam_logic`). Feeds sun/lamp shadows and per-object
   velocity. Photon's equivalent is `dmirror.c` (D3D9 state mirror + replay).
3. **Map file access** (S): the current map name (command line `+map`, console log, or the BSP opened by
   the game: `openat` is not visible to a Vulkan layer, so read the log / `-condebug` output) and a BSP
   reader. Photon's readers are pure C and MIT-0: `src/ambient/lg_map.c` (worldlights, PVS),
   `bsp_pak.c`, `bsp_props.c`, `sun_vis.c`, `amb_gma.c` (maps inside GMA addons).
4. **Texture identity** (L): content hash of uploaded textures matched against an offline index of the
   game's VTFs, for per-material data (PBR, material-aware SSR).

## Recommended order

1. `outline` + `toon` (done on this branch; opt-in, no preset).
2. Camera uniforms for effects (infra 1) + height fog option in `fog_depth` (Source injector only). **Done**
   (docs/contracts.md "Camera uniforms").
3. Hand the TAA findings to the TAA/jitter/MV agent: eye-distance disocclusion test, Catmull-Rom history,
   `mat_viewportscale` corner upscale (no code from this survey).
4. `mtl_pbr.c` rules into the Source material-aware SSR work (with its envmap-draw detection first).
5. DYN controller logic for refrakt's effect governor. **Done** (`[general] fps_target`).
6. Draw replay (infra 2) -> sun shadows -> volumetric fog with shafts -> lamp shadows.
7. Later / maybe: texture stage, PT-RT bounce light over baked lighting.

## Ported effects (quick wins, 2026-12-14)

Both are shader-only (`shaders/effects/outline.comp`, `toon.comp`, effects.json), MIT-0 with the
"adapted from Photon" header. GPU time from `refrakt-ss-eval` (offline, headless; it now also runs
effects.json effects via `REFRAKT_EFFECTS_DIR`), RTX 5060 Ti, shared GPU, median of 120 records:

| effect | 1920x1080 | 3840x2160 |
|---|---|---|
| outline | 0.053 ms | 0.217 ms |
| toon | 0.097 ms | 0.516 ms |

Sheets (source | engine depth | AI depth v6, and source | toon) for gmod-house, gmod, tf2-2fort, tf2-heavy,
palworld, cp2077-car: `~/Pictures/refrakt-qa/photon-port/`.

Findings:
- `outline` with engine depth draws clean lines (characters, fences, props). With AI depth (v6 through the
  shipped upsample) it also draws stray squiggles on flat walls (tf2-heavy, gmod-house right wall): real steps
  in the AI depth, not crease noise (they stay with `creases` 0 and `threshold` 8 %). Recommend outline for
  injector mode; in post mode it shows the depth model's false discontinuities.
- `toon` differs from Photon's filter in two ways that matter on finished frames: bands are rounded (Photon's
  band centres lifted blacks to 1/8) and laid on sqrt(brightness) (rounding alone crushed dark scenes such as
  2fort to black). High-frequency textures (grass) still speckle between bands; `smoothing` / `softness` tame it.

## Camera uniforms + height fog, frame-rate target (2026-12-14)

- Camera uniforms: `include/refrakt/camera.h` (decomposition of the scanned clip-from-world into view /
  projection / eye / near-far, std140 block), binding 7 of every generic effect
  (`refrakt_camera.glsl`), filled by `inj::frameCamera` in injector mode. Contract in docs/contracts.md.
- `fog_depth` height fog: offline check with a recorded GMod frame (gm_construct, engine depth +
  recorded `viewproj`, `refrakt-ss-eval --camera`): the fog lies on the ground and thins with world
  height (tower base fogged, top clear); with the camera unknown the output is bit-identical to the
  distance fog. GPU 0.058 ms vs 0.051 ms distance fog at 1080p (median of 30, shared RTX 5060 Ti).
  Sheets: `~/Pictures/refrakt-qa/photon-port/heightfog_*.jpg`.
- Frame-rate target: hidden gamescope + vkcube (vsync 60, target 100, `ssao, fog_depth`, file depth):
  engages, measures, finds the step did not help (the display bounds the frame), undoes it and holds;
  0 validation errors.
