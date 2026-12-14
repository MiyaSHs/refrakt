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

## REDengine 4 (Cyberpunk 2077, vkd3d-proton): research, not implemented

Status: **no profile rules, nothing verified in a capture by this agent.** Engine detection
(`Cyberpunk2077.exe` -> `red`) is in; the generic pre-UI search runs. What is known from earlier
agents' sessions (docs/injector.md "Cyberpunk 2077", the depth capture turns) and what to check:

- D3D12 through vkd3d-proton: all shaders arrive as SPIR-V translated from DXIL, without debug names;
  recognition has to be structural (float literals, texture / 3D image counts, compute vs graphics)
  or by hash per game version. The game patches often, so hash rules would need a per-version table.
- Expected frame shape (to verify with `REFRAKT_ENGINE_TRACE` + `REFRAKT_SHADER_DUMP` on a loaded
  save, `tools/capture/cp2077/session.sh backup|game|restore`): G-buffer pass on the main depth
  (reversed Z, D32S8), deferred lighting and most post-processing in **compute** (no draws, so the
  draw-based boundary search sees few candidates), upscaler (DLSS / FSR / XeSS or TAA) before the
  tonemap, tonemap / colour grading (3D LUT), then the **Ink** UI (HUD, minimap, subtitles) as many
  small draws into the output image, then vkd3d's present blit.
- What a profile needs: (1) the tonemap / grading pass as the `post` (or `tonemap`) role: probably a
  compute dispatch, so the injector needs a dispatch hook that re-arms the boundary like a post
  draw (not implemented: boundaries are draw-based today); (2) the first Ink draw as `ui`
  (candidate pattern: vertex-coloured textured quads with a 2D-only vertex shader, many per frame,
  no depth attachment); (3) the frame end at vkd3d's present blit (`blitEnd`, as for Source).
- Risks: the HUD in Cyberpunk is partly 3D in the world (holo screens, the Kiroshi scanner overlay,
  vehicle HUD) and drawn before the tonemap; those stay in S by design. The game's own TAA / DLSS
  jitter means no jitter injection (game_hints `aa.has`).
- Why not done here: the capture needs the user's save prefix (a full save / settings / registry
  backup and verified restore, ~10 min per session) and the shared game lock / GPU were queued
  behind other agents for most of this session. Left for a follow-up agent with this section as
  the plan.

## Markers exposed to the pre-UI grab and effects

| marker | how it is found | used by |
|---|---|---|
| end of 3D scene | last scene draw (main depth, depth test on) before the post / structural post | boundary search re-arm |
| post composite | role `post` rule, or Source structure (first UI-image draw after downscaled draws) | `BoundaryState::post()` |
| UI start | boundary k 0 after the post (Source); role `ui` rule (draws before it are not boundaries) | snapshot S |
| pre-tonemap HDR colour | role `tonemap` rule: the draw that reads the HDR scene (and a 3D LUT on UE) | **not wired yet** |

Pre-tonemap grab, status: the role exists in the rule format and the matcher, and pipelines carry it
to the recording state (`pipeRole`), but the injector does not yet copy the tonemap draw's input
image. What is missing is (a) finding the input image (descriptor tracking: the injector does not
shadow descriptor sets / vkd3d heaps today) and (b) a second snapshot ring in an HDR format plus a
`FrameContext` input for effects (SSGI, bloom) that want linear colour. Source has no HDR scene in
its SDR path (the backbuffer is 8-bit before the post composite), so it gains nothing; UE and RED
are the targets.

## G-buffer material capture for SSR / AO / GI (layouts + plan; providers not implemented)

Goal (user, 2026-12-14): feed `refrakt_ssr` (and AO / GI) the game's own normals and material instead
of depth-derived normals and the roughness / reflectivity heuristic, through the planned `normals` /
`material` providers (docs/ssr.md: material R = roughness, G = reflectivity, A > 0.5 = valid).

What exists: the injector already finds the G-buffer pass (the pass on the main depth with the most
colour attachments and draws, `gbufFrame`) and the recorder copies its attachments
(`refrakt inject --record-gbuffer`, raw `f<frame>.gbuf<i>.raw`). What does not exist yet: a per-frame
copy into provider images, decode, `FrameContext` slots and the SSR / AO consumers' switch.

| engine | normals | roughness | reflectivity (specular / metallic) | base colour | status |
|---|---|---|---|---|---|
| Source (GMod, TF2) | none: forward renderer, no G-buffer; depth-derived only | none | none (`$envmap` / `$phongexponent` masks live in material textures, not in any render target) | none | documented; do not force it. Engine depth + engine camera already used |
| UE4/5 (Palworld) | GBufferA (att1, A2B10G10R10, `N*0.5+0.5`, **world space**) | GBufferB.b (att2, RGBA8) | GBufferB metallic + specular (UE: F0 = lerp(0.08 * specular, base colour, metallic)) | GBufferC.rgb (att3, RGBA8) | layout **verified** from recorder data (docs/motion-results.md, 35 frames, decode sheet); live provider not implemented |
| REDengine 4 (Cyberpunk) | unknown | unknown | unknown | unknown | needs the capture (`gbuf_ingest.py` raw mode on a `--record-gbuffer` session) |

UE caveats: GBufferB.a holds the shading model id (skip unlit / hair / eye); the G-buffer is at render
resolution (1440x812 here) and must be upscaled to the output like depth; Palworld writes velocity
into att4, so the attachment order is game / UE-config specific: identify by format and content
(normals decode to unit length, B/C are RGBA8), not by index only.

Plan (follow-up agent):
1. Contract: `FrameContext::normals` (RGBA16F view-space normal + valid alpha) and `material`
   (RGBA8: R roughness, G reflectivity, B metallic, A valid) with an `enum Source {DepthDerived,
   Engine}`; documented in docs/contracts.md before code.
2. Injector: at the end of the G-buffer pass, copy the chosen attachments into per-frame ring
   images (as the depth copy does), only when an effect wants them.
3. Decode compute pass per engine profile: UE: normals = decode(GBufferA) rotated into view space,
   roughness / reflectivity from GBufferB. The view rotation is not known in UE (no engine camera):
   fit it per frame from world normals vs depth-derived view normals on planar pixels (3x3 Kabsch /
   least squares, ~1k samples, smoothed over frames), which also validates the attachment choice
   (residual angle; motion-results measured 18.5 deg mean between the two).
4. Consumers: `ssr_prep` already reads the material when A > 0.5; AO / GI take the normals.
5. Verify on Palworld with the SSR debug views (4 roughness, 5 normals) against the heuristic.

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
