<!-- SPDX-License-Identifier: MIT-0 -->
# Engine profiles (injector mode)

Per-engine knowledge that makes the injector's pre-UI grab (docs/injector.md "Pre-UI colour grab")
lock confidently: effects run on the rendered 3D scene and the HUD stays untouched. Code:
`layer/src/engine_profile.{h,cpp}` (pure, unit tested in `layer/tests/test_engine_profile.cpp`),
`layer/src/engine_rules.cpp` (built-in rules), hooks in `layer/src/injector.cpp`. Offline tool:
`tools/engine-profile/spv_scan.py`. No game shader code is in the repo: rules are module hashes and
structural patterns only; dumps go to scratch directories.

## Framework

- **Engine detection** (`detectEngine`): process name, `VkApplicationInfo::pApplicationName`
  (DXVK and vkd3d-proton pass the Windows exe name), `pEngineName`, the first command line argument.
  Source: `hl2*`, `gmod.exe`, `tf*.exe`/`tf_linux64`, `portal2*`, `left4dead2*`, ...; Unreal:
  `<Project>-Win64-Shipping.exe` (and -WinGDK-/-Linux-, -Test) or an engine name containing
  "unreal"; REDengine: `Cyberpunk2077.exe`, `witcher3.exe`; Unity: `pEngineName` "Unity" or known
  exe names. `REFRAKT_ENGINE=source|unreal|red|unity|none` overrides. When the names say nothing,
  rules marked `fingerprint` vote with the shaders they match (`FingerprintVote`, >= 2 distinct
  modules of one engine and none of another); pipelines created before that keep no role.
- **SPIR-V recognition** (`analyseSpirv`, at `vkCreateShaderModule` and for inline
  `VkShaderModuleCreateInfo` in pipeline stages): FNV-1a 64 hash of the words plus a structural
  summary: stages, entry point names, debug names (`OpName`/`OpMemberName`/`OpString`/`OpSource`),
  the distinct 32-bit float literals, texture reads (`OpImageSample*`/`Fetch`/`Gather`/`Read`),
  writes, 3D sampled / storage image types (colour-grading LUTs), outputs, size. A rule
  (`ShaderRule`) holds any of: engine, stage, exact hashes, float literals that must all be
  present (relative tolerance), name substrings, texture read / size ranges, 3D image minimums.
  Structural rules cover every game of an engine that compiles the same engine shader (one rule for
  all Source games on the same DXVK); hash rules pin one shader. Pipelines (including graphics
  pipeline libraries, DXVK's GPL path) get the OR of their stages' and libraries' roles;
  `vkCmdBindPipeline` hands them to the recording state.
- **Roles**: `post` = a post-processing draw that finishes the scene image (bloom / grade /
  tonemap composite); `tonemap` = the draw that reads pre-tonemap (HDR / linear) colour; `ui` =
  the first UI draw.
- **Boundary with a profile** (`boundaryIndex`): a `post` draw into the UI image re-arms the boundary
  search like a scene draw, so boundary k counts from the end of the post pass (k 0 = right before
  the first UI draw). With a `ui` rule for the engine, draws before the first `ui` draw are not
  boundaries. The snapshot, validation (tone fit, HUD share), tracker and composite are the generic
  ones; a profile moves the boundary to where S and F differ by the UI alone and then sets: the
  frame end at the present blit (`blitEnd`), a hard UI mask in the composite (`PreUiFrame::hard`),
  the share limit (Source 25 %, UE 90 %; generic 8 %) and the allowed k range (UE exactly 1).
- **User rules** (no rebuild): `~/.config/refrakt/engine_rules.txt` or `REFRAKT_ENGINE_RULES=file`,
  one per line: `<engine|any> <post|tonemap|ui> <vs|fs|cs|any> [hash=<hex>,..] [consts=<f>,..]
  [names=<s>,..] [reads=<lo>-<hi>] [words=<lo>-<hi>] [img3d=<n>] [storage3d=<n>] [tol=<f>]
  [fingerprint]`.
- **Shader replacement** (RenoDX-style, `REFRAKT_SHADER_REPLACE=dir`): `dir/<hash>.spv` replaces the
  module (or inline stage) with that hash if it is valid SPIR-V with the same stages and entry point
  names; if the driver refuses it, the game's own shader is created instead (fail-open). Only our
  own replacement code may be shipped; nothing is replaced by default.
- **Diagnosis**: `REFRAKT_SHADER_DUMP=dir` writes every module once (`<hash>.spv`, `modules.tsv`);
  `REFRAKT_ENGINE_TRACE=file` logs every pass begin (`B`), draw (`D`: colour target and size /
  format, `(ui)` image, depth, depth test, scene / candidate class, boundary index, vs/fs hashes,
  roles), submit (`S`) and present for `REFRAKT_ENGINE_TRACE_FRAMES` presents starting at
  `REFRAKT_ENGINE_TRACE_AT`, repeated every `REFRAKT_ENGINE_TRACE_EVERY`. `REFRAKT_INJ_DEBUG=1` adds
  the engine, the number of role shaders and post / UI draws to the `pre-UI:` log line.
  `tools/engine-profile/spv_scan.py DIR [--trace trace.txt]` summarises dumps and joins them with a
  trace (draw counts per fragment shader and target).

## Source (GMod via DXVK/Proton, TF2 native `-vulkan`)

Frame as recorded through DXVK (GMod gm_construct, DXVK 3; TF2 ctf_2fort, DXVK-native), from
`REFRAKT_ENGINE_TRACE` (`tools/engine-profile/tseq.py trace.txt` prints this per pass):

1. scene into the backbuffer (B8G8R8A8, swapchain size; main depth, depth test on), 3D skybox and
   viewmodel included;
2. two depth-off fullscreen draws (DXVK copy, luminance) into other targets;
3. bloom: downsample + blur into 1/4-size targets (480x270 at 1080p), often in a new command buffer;
4. **post composite**: the first draw back into the backbuffer after (3) (bloom add, tonemap/colour
   correction);
5. VGUI / HUD into the backbuffer (a depth clear, then draws with compare ALWAYS or LEQUAL: some HUD
   elements are depth-tested against the cleared depth, so "depth test on" is not a scene signal here);
6. DXVK's present blit into the swapchain image.

Rules that make the boundary exact (code: `postAfterSmall` in `boundaryIndex` / `noteTarget`, injector
`preDraw`):

- **Structural post rule**, not shader hashes: the first UI-image draw after a draw into a target at
  most half the UI image size in both axes is the post composite. Hashes of DXVK-generated shaders
  change with the DXVK version and the game's shader combo; the bloom structure does not. No role
  shader is needed (`0 role shaders` in the log is expected for Source).
- Boundary k counts only after the post composite (draws between the scene and the bloom are never
  boundaries); k 0 = right before the first VGUI draw.
- After the post composite, scene-like draws (depth test on, main depth) are UI, and depth compare
  ALWAYS counts as no depth test (D3D9 `ZFUNC ALWAYS`).
- One snapshot per frame (`BoundaryState::snapped`).
- The boundary state is carried across the command buffers of a frame and **ends at the present blit**
  (a pass into a swapchain image that is not the UI image): DXVK-native records the next frame before
  the layer sees `vkQueuePresentKHR`, so a present-counted frame would start "after the post" (TF2).
- HUD-share limit 25 % instead of 8 % (`PreUiTracker::kGoodMaxProfile`, `REFRAKT_PREUI_GOOD_MAX`): the
  boundary is known, so validation only has to reject menus / loading screens (~97 %); the TF2 HUD
  with its soft panel shadows measures 14-15 % (alpha > 0.03) while the visible HUD is ~7 %.
- Composite with a **hard UI mask** (`PreUiFrame::hard`): with this boundary S is the finished scene,
  so every pixel the UI touched (alpha lower bound > 0.03) keeps the game's pixel; translucent panels
  (health box) show the unaffected scene behind them instead of a gained-alpha mix, which removed the
  last HUD change (92 -> 0 levels at panel edges).

Results (chain `fog_depth`, hidden kwin, muted):

| game | lock | frames good / bad | HUD pixels changed (max, 0-255) | halo (ring / far effect) | sheet |
|---|---|---|---|---|---|
| GMod gm_construct (DXVK 3 / Proton), net_graph + showpos + health + hints | k 0 | 4856 / 0 | 0 | 0.83-0.92 | `~/Pictures/refrakt-qa/engine-profiles/gmod_source_preui_sheet.png` |
| TF2 ctf_2fort (native `-vulkan`, DXVK-native), red soldier on a local `-insecure` listen server | k 0 | 4027 / 0 | 0 | 0.35-0.40 (fog is depth based: the HUD sits over near ground) | `~/Pictures/refrakt-qa/engine-profiles/tf2_source_preui_sheet.png` |

TF2 needs a client-side join: `tf/cfg/refrakt_join.cfg` (`hidepanel all; jointeam red; joinclass
soldier; mp_waitingforplayers_cancel 1` in a `wait` loop, `+exec`'d; removed afterwards, `config.cfg`
and the cloud copy restored and verified by sha256 after every run). The start MOTD / class menus are
correctly refused (share ~97 %).

Pre-tonemap marker for Source: the scene colour before step 4 (the backbuffer at the first bloom
draw); in SDR Source games it is already 8-bit, so it is identical in content to "end of 3D scene"
minus bloom / colour correction. Not exposed separately yet.

## Unreal 4/5 (Palworld, UE5 via vkd3d-proton)

Verified live on Palworld (scratch copy of its Proton prefix; game folder Mods/ and Paks backed up,
restored and verified identical after every run: the mod manager deletes workshop mods when the game
starts outside Steam). Gameplay frame from `REFRAKT_ENGINE_TRACE` (`tools/engine-profile/tseq.py`):

1. scene at render resolution (1440x812 at 75 % screen percentage) into RGBA16F (fmt 97) on the main
   depth (D32S8): base pass with 7 colour attachments (G-buffer, below), translucency, etc.;
2. lighting / post mostly in compute; bloom chain in B10G11R11 (fmt 122) down to 15x17 and back up;
3. **CombineLUTs**: one draw into a 32x32 target (layered 32^3 LUT; ~170 float literals, no texture
   reads);
4. **tonemap** (PostProcessTonemap PS): the first 1920x1080 draw, into an A2B10G10R10 (fmt 64)
   intermediate, reading the HDR scene, bloom and the 3D LUT;
5. **Slate / UMG**: widget render targets (e.g. 332x72, 800x122 RGBA8), then the backbuffer
   (1920x1080 fmt 64): the **first Slate draw into it is the game viewport composite** (a 2-texture
   Slate shader that copies the tonemapped image in), then the HUD widgets;
6. vkd3d-proton's present blit into the 8-bit swapchain (fmt 44).

Rules (structural, `engine_rules.cpp`; derived with `spv_scan.py` over the 1262 modules of a
gameplay session, joined with the trace):

| rule | role | pattern | matches |
|---|---|---|---|
| `ue-tonemap-post`, `ue-tonemap` | post, tonemap | fragment, >= 1 sampled 3D image, 2-8 texture reads, literals 0.96875 (31/32) and 0.015625 (0.5/32): the LUT scale / offset | 2 modules (one shader, two permutations), only the tonemap draw |
| `ue-slate` | ui | fragment, 1-2 texture reads, <= 2500 words, sRGB literals 12.92, 1.055, -0.055, 1/2.4 | 28 modules; every draw with them goes into the backbuffer or widget targets, none into scene targets |

CombineLUTs could be matched too (no reads, > 150 literals) but is not needed. The tonemap rule is a
`fingerprint` rule (detects UE when names say nothing).

What the profile changes for UE (all verified in Palworld):

- **UI start**: draws before the first `ue-slate` draw are no boundaries. Boundary k 0 is before the
  viewport composite (S holds no scene for this frame), k 1 right after it: the tracker is fixed to
  k 1 (`setMinK(1)` / `setMaxK(1)`; `REFRAKT_PREUI_MIN_K` / `_MAX_K`).
- **10-bit backbuffer**: the UI image is A2B10G10R10 while the swapchain is 8-bit; the snapshot uses a
  converting `vkCmdBlitImage` (nearest, same size) instead of a copy (`preUiNeedsBlit`).
- **Share limit 90 %**: large translucent UMG overlays are UI (Palworld's frost vignette covers 77 %
  of the pixels) and stay the game's own pixels under the hard mask; with the generic search they
  pushed the boundary to k 4, putting the overlay into S. Full-screen menus (97-99 %) still unlock.
- Frame end at the present blit (`blitEnd`) and the hard UI mask, as for Source.

Result: locked at k 1, 1958 good / 0 bad frames in gameplay, HUD pixels changed by 0 levels in every
dump (loading screens and menus included), no halo (ring/far 0.89-0.99); sheet
`~/Pictures/refrakt-qa/engine-profiles/palworld_ue5_preui_sheet.png`. Not verified: other UE games
(the rules are engine-generic patterns, but UE4 DX11 titles go through DXVK, other projects may use
the compute tonemapper, a custom Slate shader set or TSR at 100 %), UE titles with HDR output.

Pre-tonemap HDR colour in UE: the scene colour (RGBA16F at render resolution) is the tonemap draw's
input; with the role known, the remaining work is the input-image lookup (see "Markers").

## REDengine 4 (Cyberpunk 2077 2.x, vkd3d-proton): captured; pre-UI grab not locked

Captured live (2026-12-14, four sessions on the user's newest save via LOAD GAME, saves / settings
backed up and restored + verified identical after each, hidden kwin, muted). Engine detection
(`Cyberpunk2077.exe`) works; **no shader rules yet and the pre-UI grab does not lock** (reason below).

Two loader / translation-layer findings that block any profile work under Proton:

- **vkd3d-proton hides the SPIR-V.** With `VK_EXT_shader_module_identifier` (NVIDIA has it) vkd3d
  creates pipelines from its cached module identifiers: no module, no inline SPIR-V, so the
  injector saw shader hash 0 for every draw and dispatch and `REFRAKT_SHADER_DUMP` caught only new
  shaders. `VKD3D_DISABLE_EXTENSIONS=VK_EXT_shader_module_identifier` fixes it (all draws hashed in the
  next session); `refrakt inject` / `run` in injector mode now set it (`inject_env`, merged with the
  user's value). The same applies to the Unreal rules in Palworld once vkd3d's cache is warm.
- **GE-Proton + `DXVK_NVAPI_VKREFLEX=1` hides user-local layers.** GE-Proton then appends its reflex
  layer dir to `VK_IMPLICIT_LAYER_PATH`; with that variable set the loader searches only those dirs
  (not `~/.local/share/vulkan/implicit_layer.d`, not `VK_ADD_IMPLICIT_LAYER_PATH`). Checked with
  `vulkaninfo` + `VK_LOADER_DEBUG=layer`: the installed `refrakt.json` is not found. refrakt's forced
  game env (`GAME_ENV`, since the low-latency change) sets that variable, so injector mode may not load
  in GE-Proton games on NVIDIA; `tools/capture/cp2077/session.sh` works around it for the dev layer
  (`VK_IMPLICIT_LAYER_PATH=$LAYER_PATH`, Proton appends its own). The CLI is not changed here.

Frame (gameplay, 1920x1080, DLSS off in this save's settings; `REFRAKT_ENGINE_TRACE`, trace order is
recording order over ~10 worker command buffers):

1. shadow / atlas passes (2048^2, 1024^2), then the **G-buffer** on the main depth (D32S8, reversed
   Z): 3 or 4 colour attachments, below;
2. lighting, volumetrics, SSR / RT and most post in **compute** (hundreds of dispatches; compute
   pipelines are now hooked and traced as `C` lines);
3. HDR scene in RGBA16F (fmt 97), bloom chain in B10G11R11 (fmt 122);
4. **Ink UI into its own layer**: a 1920x1080 `R8G8B8A8_SRGB` (fmt 43) image, ~40 depth-less draws per
   frame (HUD, minimap, prompts);
5. **one full-screen draw** into the backbuffer (1920x1080 `R8G8B8A8_UNORM`, fmt 37): the final
   composite of the graded scene and the UI layer; then vkd3d's present blit to the swapchain (fmt 44).

Why the pre-UI grab cannot lock with the draw-based boundary search: the backbuffer receives exactly
one draw per frame, the composite, and it already contains the UI. There is no point in the
backbuffer's command stream where the scene is there and the UI is not. What would work (design, not
implemented): a **UI-layer mode** -- recognise the Ink layer (the SRGB swapchain-sized target with only
depth-less draws, or the Ink shaders by rule now that hashes are visible), copy it at the end of its
pass like the G-buffer copies, and at present use its alpha as the exact HUD mask: run the chain on
the final image F and write `out = F` wherever the layer's alpha > 0 (zero HUD pixels changed by
construction), `fx(F)` elsewhere; the same alpha feeds `hud_mask`. The chain then sees HUD pixels in
its input (blur / bloom could pick them up near the HUD), which the split grab avoids elsewhere.
Not verified either: Ink's blend mode (premultiplied or not) and whether the final draw also tonemaps.

**REDengine G-buffer** (from recorder raws, `REFRAKT_RECORD_GBUFFER`, verified on 30 frames + live):

| att | format | content |
|---|---|---|
| 0 | A2B10G10R10 | base colour rgb (a: 0/1 flag) |
| 1 | A2B10G10R10 | **world-space normal** `n*0.5+0.5` (Z up, right-handed) |
| 2 | RGBA8 | r metalness (0/1-ish), g **roughness** (shiny wet pavement 0.3, asphalt 0.8), b material class (1/3 default, 0.75 foliage), a emissive mask |
| 3 | RGBA16F | small signed values: velocity (only in some frames' pass: 3 or 4 attachments) |

Check: the rotation fit (planar pixels, engine vs depth normals) converges to a mirror (det -1): the
world frame is right-handed while refrakt's view frame (x right, y up, z forward) is left-handed;
residual 1.4 deg mean over ~5500 inliers live (the solve now accepts improper rotations).

## Markers exposed to the pre-UI grab and effects

| marker | how it is found | used by |
|---|---|---|
| end of 3D scene | last scene draw (main depth, depth test on) before the post / structural post | boundary search re-arm |
| post composite | role `post` rule, or Source structure (first UI-image draw after downscaled draws) | `BoundaryState::post()` |
| UI start | boundary k 0 after the post (Source); role `ui` rule (draws before it are not boundaries) | snapshot S |
| pre-tonemap HDR colour | role `tonemap` rule: the draw that reads the HDR scene (and a 3D LUT on UE) | **not wired yet** |

Pre-tonemap grab, status (2026-12-14, still design): the role exists in the rule format and the
matcher, pipelines carry it to the recording state (`pipeRole`, now compute pipelines too), but the
injector does not yet copy the tonemap draw's input image. Findings since: in Cyberpunk the tonemap is
not a separate draw at all as far as the trace shows (the backbuffer gets one full-screen draw that
composites scene and UI layer; grading may live in the compute chain before it), so UE is the only
target with a known tonemap draw. Plan for UE without descriptor tracking: remember the last
render-resolution RGBA16F image written before the `ue-tonemap` draw (attachment or, with descriptor
shadowing, storage image of the last post dispatch), copy it at the tonemap draw through the same
split as the pre-UI snapshot into a 2-slot RGBA16F ring, and expose it as `FrameContext::hdrInput`
(scene-linear, render resolution, valid flag); effects that want linear light use it and fall back to
`ctx.color` (display-referred) when the flag is off. Unverified: whether UE's post compute (DoF,
motion blur) writes a new image after the last graphics write, which would make that image the wrong
one; descriptor shadowing for vkd3d heaps is the robust route. What is missing is (a) finding the input image (descriptor tracking: the injector does not
shadow descriptor sets / vkd3d heaps today) and (b) a second snapshot ring in an HDR format plus a
`FrameContext` input for effects (SSGI, bloom) that want linear colour. Source has no HDR scene in
its SDR path (the backbuffer is 8-bit before the post composite), so it gains nothing; UE and RED
are the targets.

## G-buffer material capture for SSR / AO / GI (`normals` / `material` providers)

Goal (user, 2026-12-14): feed `refrakt_ssr` (and AO / GI) the game's own normals and material instead
of depth-derived normals and the roughness / reflectivity heuristic. Contract: docs/contracts.md
"G-buffer providers".

| engine | normals | roughness | F0 / reflectivity | base colour | status |
|---|---|---|---|---|---|
| Source (GMod, TF2) | none: forward renderer | none | none | none | no providers (depth-derived only) |
| UE4/5 (Palworld) | GBufferA (A2B10G10R10, world space) | GBufferB.b | F0 = lerp(0.08 specular, base, metallic) | GBufferC.rgb | provider **verified live** (rotation fit 5.6-6.4 deg mean over 750-1900 inliers; grass and sky leave fewer planar samples) |
| REDengine 4 (Cyberpunk) | att 1 (A2B10G10R10, world space) | att 2.g | F0 = lerp(0.04, base, metalness att 2.r) | att 0.rgb | provider **verified live** (sheet below) |

How it works (`injector.cpp` "G-buffer providers", shaders `layer/shaders/gbuf_*.comp`):

1. The recorder's colour-target path finds the G-buffer pass (the pass on the main depth with the
   most attachments and draws) and copies its attachments at the end of the pass into `ColTarget`
   images, every frame while the providers are on (`REFRAKT_GBUFFER`: on by default for Unreal and
   REDengine, `0` off, `1` forces the Unreal layout on another engine).
2. Per chain frame (once per `frameIndex`), when the copies and the engine depth are at most 2
   presents old: `gbuf_fit` samples a jittered 128x72 grid of planar pixels (inverse-depth second
   difference < 0.4 %) and pairs the engine normal with the depth-derived view normal (assumed
   vertical FOV `REFRAKT_GBUFFER_FOV`, 70); `gbuf_solve` (one workgroup) fits the rotation by
   Kabsch / polar decomposition, refitted on inliers at 25 / 15 / 10 deg, needs >= 150 inliers,
   accepts mirrors (handedness), and blends with the last frame (`REFRAKT_GBUFFER_ALPHA`, 0.75);
   `gbuf_decode` writes the provider images (normals only once a rotation was fitted).
3. Consumers: `refrakt_ssr` (`gbuffer` param, default on; normals with A > 0.5, roughness + bias,
   reflectivity, per-pixel F0 into the Fresnel term of `ssr_apply`) and `refrakt_gtao` (`gbuffer`
   param, **default off**: engine normals in the main pass; in Palworld the fitted normals are a few
   degrees off the depth surface and the horizon search then darkens flat ground, see the sheet). SSGI has no normals input (its normals are built in
   place with uncertainty) and is unchanged. Without providers (post mode, other engines) everything
   stays as before.

The log line `G-buffer providers: <layout>, WxH, view rotation fitted (inliers N of M, mean x deg)`
plus `G-buffer fit samples: used / sky / not planar / ...` every 10 s tells whether it works.

Verified live (2026-12-14, before/after sheets from the layer's debug dumps, same frame position):
`~/Pictures/refrakt-qa/engine-profiles/cp2077_red_gbuffer_ssr_sheet.png` and
`palworld_ue5_gbuffer_ssr_sheet.png`. With the G-buffer, roughness follows the materials (Cyberpunk:
wet pavement smooth, asphalt rough; Palworld: stone ruins vs grass) instead of the heuristic's edge
pattern, normals match the depth-derived ones in orientation but carry the normal-map detail, and
the reflection-only view reflects on the materials the engine marks smooth. Both games ran with
`REFRAKT_PREUI=0` (Cyberpunk: no lock, see above) or the UE pre-UI grab.

Limits: the fitted rotation uses the assumed FOV and refrakt's depth scale, so it is the best rigid
match, not the engine camera (mean residual 1.4-2.9 deg in Cyberpunk, 6 deg in Palworld). The
reflectivity weight comes from roughness alone, so rough-ish walls (0.4-0.5) count as reflective;
the per-pixel F0 (0.04 dielectric) keeps their reflection weak. Seen on the Palworld sheet and not
caused by this change: with the scene at render resolution (1440x812 of 1920x1080) `refrakt_ssr`'s
debug views and reflections cover only the top-left 75 % (both with and without the G-buffer): the
depth provider's render-resolution image is indexed like the output (open item).

## Jitter injection: design (not implemented beyond Source)

Goal: sub-pixel jitter on the main 3D pass only, so temporal effects (`accumulate` / FSR2-style,
DLSS DLAA/RR) get real super-sampling, and later a lower render resolution. Source already does this
(`engine_jitter`, docs/injector.md "Camera jitter"); the plan generalises it through the profiles.

1. **Mechanism: viewport shift, not matrix rewrite.** Shifting `VkViewport.x/y` by the jitter (px) is
   the same as a projection jitter for rasterisation, needs no knowledge of the engine's constant
   layout, cannot fault the GPU and is trivially undone (the shadowed app viewport is re-emitted).
   Scissors stay. Only for draws into the main depth with depth test on (existing `jitDraw` rule);
   draws with depth test off (UI, fullscreen post / lighting quads) and every other render target
   (shadow maps, reflections, 3D skybox, cubemaps) keep the app's viewport.
2. **Which passes are "main 3D"** per engine (profile hook `isMainPassDraw`): Source = draws on the
   main depth (done). UE4/5 = depth prepass, base pass, translucency and velocity on the scene depth:
   the same depth image, so the generic rule covers them all, which matters because the velocity
   pass must be jittered exactly like the base pass. RED / Unity: the generic rule, to be checked
   with `REFRAKT_ENGINE_TRACE` (every `D ... (main) dt=1` line would be jittered).
3. **Skip games that jitter themselves.** Never stack a second jitter on an engine TAA/TSR/DLSS:
   (a) `data/game_hints.json` `aa.has = true` with no `off` path (Cyberpunk, most UE4/5, Unity HDRP)
   disables injection; (b) runtime check where the camera is found (cam_logic): if the projection's
   z-row x/y terms (`[2][0]`, `[2][1]`) change frame to frame by < 1 px in a repeating pattern while
   the camera is still, the game jitters already -> off, log it; (c) profile rule: a recognised
   engine TAA shader (UE `TemporalAA`/`TSR` patterns: history + velocity reads, fragment or compute
   writing a full-size target before the tonemap role) -> off. Where the user turned the game's TAA
   off (hint `off` path), injection is allowed.
4. **Removal / consumers**: unchanged contract `FrameContext::jitter` / `jitterPhases`
   (docs/contracts.md); motion from engine-reproject is unjittered (camera known); without an engine
   camera, the optical-flow motion provider must subtract the jitter (to do: pass it into the flow
   provider, it currently sees jitter as motion) or the jitter stays off.
5. **Safety**: single player / offline only (`+connect` check today; generalise with the blocklist and
   an `online` flag in game_hints), default off, `REFRAKT_JITTER_TOGGLE` for A/B.
6. **Next step (lower render res)**: the render-target resize needed for real upscaling is a separate
   job (image/attachment re-creation, viewport/scissor scaling of the main pass, the post pass
   reading a smaller image) and only makes sense once (1)-(4) are validated per engine.
