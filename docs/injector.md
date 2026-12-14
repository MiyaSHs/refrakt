<!-- SPDX-License-Identifier: MIT-0 -->
# Injector mode

`refrakt inject [--smooth-motion] [--record DIR] [--record-every S] -- <game>` starts the
game itself with `REFRAKT=1 REFRAKT_MODE=injector` (no gamescope). Before that it runs
`refrakt-blockcheck -- <game>` (exit != 0 refuses, no override); Sober is always refused.

Layer side (`layer/src/injector.cpp`, pure logic in `inj_logic.cpp`):

- **Depth tracking**: 2D depth images (D16, D16S8, X8D24, D24S8, D32, D32S8) get
  `TRANSFER_SRC|SAMPLED`; depth attachments get `STORE_OP_STORE` (render passes and dynamic
  rendering) so the contents survive the pass. Each pass counts its draws against its depth
  attachment; submits fold them into per-frame stats.
- **Main depth**: most draws among images at a plausible size for the swapchain (area 0.2–4x,
  aspect within 0.8–1.25x: square shadow maps fail), candidates under 10 % of the best are
  dropped, 3-present hysteresis.
- **Copy**: in the game's own command buffer, `vkCmdCopyImage` (state-free) at the end of every
  pass on that image with >= 1/2 of last frame's biggest pass, and before a clear when nothing
  was copied since the previous clear.
- **Resolve** (own submission at present, waits on the app's semaphores): MSAA → nearest sample;
  dynamic resolution: the main viewport of the biggest pass (most draws, D3D9 +0.5 px rounded away)
  is stretched to the output, else its render area (Source `mat_viewportscale`, UE TSR draw into a
  sub-rect of a full-size target with a full render area: before 2026-12-13 the depth covered only the
  top-left 75 % of the screen at 75 % scale; `REFRAKT_INJ_AREA=render` restores that for A/B). Outputs raw z
  (R32F) and inverse depth (R16F, 0..1, 1 = near, affine in 1/depth, scaled so p99 ≈ 1).
- **Reversed-Z**: 2 Hz sparse probe; far/sky clear-value vote, else median z (> 0.5 = standard).
- **Provider**: `depth` is re-registered process-wide as engine depth with the model (refraktd)
  provider as fallback.
- **Hybrid**: when both exist, `model = a * engine + b` (least squares over the probe grid) is
  logged once per second (`layer.log`, and `calib.jsonl` when recording). `REFRAKT_HYBRID_LOG=0`
  stops running the model next to engine depth. **Applied**: when engine depth goes missing (no
  resolve for 30 presents: menus, loading, lost target) the model output is mapped into the engine's
  0..1 scale with the last fit (`inv = clamp(scale/a * model - scale*b/a)`, `depth_calib.comp`),
  so depth effects keep the same range. Only fits with r2 >= 0.5 and younger than 120 s are used;
  `REFRAKT_HYBRID_APPLY=0` passes the raw model depth instead.
- **Recorder**: `REFRAKT_RECORD=dir` (`REFRAKT_RECORD_EVERY`, default 2 s; `REFRAKT_RECORD_MAX`)
  writes `dir/<process>-<time>/` with `session.json`, `frames.jsonl`, `fNNNNNN.color.raw`
  (presented image of the same frame as the depth) and `fNNNNNN.depth.raw` (resolved raw z, f32,
  format 126) — the layout `python -m refrakt_ml.ingest` reads.
- `REFRAKT_INJ_DEBUG=1` logs every probe.
- **OpenGL games** run on Mesa Zink (OpenGL on Vulkan) so the layer sees them: `[game.<id>]
  gl_backend = zink` / `--gl-backend zink`; FBO depth (bottom-up) is flipped upright,
  `VK_EXT_multi_draw` draws are counted, `REFRAKT_INJ_FLIP_Y=0|1` forces the flip. docs/zink.md.

## Pre-UI colour grab (effects under the HUD; `REFRAKT_PREUI=0` off)

The injector finds where the game finishes the 3D scene and starts the UI, snapshots the colour
there and runs the effect chain on that clean scene; the HUD goes back on top afterwards.

- **Boundary**: draws are classified while recording. *Scene* = a draw into the main depth with
  depth test on (pipeline static state or dynamic `CmdSetDepthTestEnable`). *Candidate* = a later
  draw into the "UI image": the swapchain-matching image (same size, same format or its UNORM/SRGB
  twin) that received the most draws after the last scene draw in earlier frames (Source: the
  backbuffer; DXVK's present blit is a single draw); until known, the scene's own target. Boundary
  k = the k-th candidate after the last scene draw. The snapshot splits the dynamic rendering pass right before that draw (end rendering,
  `CmdCopyImage` into one of 3 snapshot images, restart with every attachment LOADed; DONT_CARE
  stores patched to STORE; passes with pNext other than maintenance10 attachment flags, suspend/resume,
  secondary command buffers or resolves are never split). Render-pass objects are not split.
- **Validation (GPU, every frame)**: `layer/shaders/hud_split.comp` first fits a global per-channel
  tone LUT S -> F (mean of F per S level on a 1/9 subsample, refit on the inliers) because engines grade
  or tonemap after the last depth draw (Source); S' = LUT(S). Per pixel the smallest UI alpha that explains
  F from S' is `a = max_c |F-S'| / (F > S' ? 1-S' : S')` (exact for opaque white/black text). The share
  of pixels with a > 0.03 is read back after the frame fence. `PreUiTracker` (`inj_logic`) locks after 3
  frames <= 8 % (real HUDs measure 1-6 %), any other share votes bad (3 in a row: next k), gives up for
  600 presents after k 4 (a later boundary means S already holds UI: TF2's MOTD looked clean at k 7) or
  after 60 presents without any snapshot, unlocks after 60 bad frames.
- **Composite** (locked only): the chain runs on S'; afterwards `out = F + (1 - a) * (fx(S') - S')`,
  with a kept as a running max (decay 0.05/frame), reset where F == S', and gained x4 in the composite
  (a is a lower bound: an opaque menu close to the scene colour would otherwise let the effect through).
  HUD pixels stay the game's own; translucent panels show the unprocessed scene behind them; where
  nothing was drawn it is fx(S').
- **Per game (2026-12-14, engine profiles, docs/engine-profiles.md)**: GMod (DXVK via Proton) and TF2
  native gameplay lock at k 0 with the Source profile (structural post rule, frame end at the present
  blit, hard UI mask): 0 bad frames, HUD pixels unchanged. Palworld (UE5, vkd3d) locks at k 1 with the
  Unreal rules (tonemap + Slate) and a converting blit from its 10-bit backbuffer. Without a profile
  (generic search) GMod fell back to the hud_mask (bloom after the last depth draw: 11-17 % share).
  Cyberpunk: not run (REDengine research only). Start MOTDs / menus are correctly refused.
- `REFRAKT_PREUI_K=n` forces boundary n (no composite; the mask provider keeps seeing F): diagnosis and
  GT for the post-mode HUD mask. `REFRAKT_DUMP` then also writes `preui_pre.png` (S), `preui_final.png`
  (F) and `preui_alpha.npy`; `tools/visual-qa/hud_gt_injector.py DUMPS` turns them into GT alpha and
  scores `hud_mask.npy`.
- **Recorder**: when the grab is locked the record also holds `fNNNNNN.preui.raw` (swapchain format,
  `"preui"` in frames.jsonl with the boundary): HUD-free colour for training. It is the scene before any
  grading that runs after the boundary (see the tone LUT above), so ingest should prefer it only when
  the boundary is the last post pass (Source: compare against color.raw first).

## Engine camera and engine-reproject motion (Source engine)

`REFRAKT_CAMERA=1` (automatic for Source processes under Proton, `gmod.exe`, `hl2*.exe`, `tf.exe`,
... unless `[provider.motion] backend` names another backend; always with
`backend = engine-reproject`) turns on a CPU read of the game's vertex shader constants:

- **Where the matrix is**: SDK 2013 `common_vs_fxc.h`: `cModelViewProj` c4-c7, `cViewProj` c8-c11,
  `cModelViewProjZ` c12, `cViewProjZ` c13. HLSL `mul(v, M)` puts clip component i in register i,
  so the 4 registers are the ROWS of clip-from-world. World brushes (LightmappedGeneric) use
  `cModelViewProj` (= `cViewProj`, identity model), models (VertexLitGeneric) use `cViewProj`.
- **Where DXVK keeps them**: DXVK 3.x (GE-Proton11) passes each draw's constant buffer as a device
  address in push data (`vkCmdPushDataEXT`, descriptor heap; push constants on the BDA path); on a
  discrete GPU it is filled by `vkCmdCopyBuffer2` from a host-visible staging buffer
  (`d3d9.deviceLocalConstantBuffers`). DXVK 3 compacts the constants a shader reads, and fxc drops
  c10 / c6 when clip z comes from c13 / c12, so rows come as (r0 r1 r2 r3) or (r0 r1 r3 rZ). DXVK 2.x
  (TF2's DXVK-native 2.3) binds them as uniform buffer descriptors (descriptor update templates), in
  register order, host-mapped.
- **How**: the layer tracks buffers, memory maps, device addresses, staging copies and descriptor
  sets; for the first 64 draws of every pass on the main depth it reads up to 512 bytes of each
  constant buffer bound (push-data addresses and uniform buffer descriptors) and scans it for a
  perspective camera signature (`cam_logic.h`: unit forward w row, z row parallel to it with
  z = 0 at the near plane, orthogonal right/up rows). The most frequent matrix among the passes on the
  main depth since its last clear (>= 3 votes, >= 30 %) is stamped on our depth copy, follows it
  through submit and becomes the frame's camera at present (`frames.jsonl` `"viewproj"` when
  recording). Nothing in the game's command stream changes.
- **Motion**: the `motion` provider is wrapped (`EngineMotionProvider`): with both frames' cameras
  and the previous raw z (kept in `rawPrev`), `engine_motion.comp` reprojects every pixel
  (`prev = p + motion`, px), compares the predicted previous view depth with the previous depth
  buffer (2 % relative, best of the 2x2 neighbours) and hands dynamic pixels to the optical flow
  provider. No camera this frame -> optical flow for the whole frame.
- **Effects**: the same per-present camera (plus the previous one and the decode of the engine depth
  values) reaches every effect as the camera uniform block (docs/contracts.md "Camera uniforms",
  `inj::frameCamera`); `fog_depth`'s height fog uses it.
- Debug: `REFRAKT_CAMERA_DUMP=file` writes the raw push shadows / constant blocks the scan read;
  `REFRAKT_MOTION_ENGINE_DEBUG=1` zeroes motion and confidence on dynamic pixels (to see the mask).
- **Validated (2026-12-10, GMod on GE-Proton11-11 / DXVK v3.1.1-134, freddysnoevent, 4 Lua clips,
  1920x1080)**: camera found in every in-game frame (333/333 recorded frames carry `viewproj`);
  27 GT pairs from `gmod_flow_gt.py` (Lua camera poses, independent of the matrix): engine-reproject
  EPE 0.0016 px (p99 0.004, max 0.006, f16 storage), 0 % outliers, vs. compute backend EPE 0.94 px,
  Fl 3.5 % (details in docs/motion-results.md).
- **Fast motion (2026-12-11, GMod freddysnoevent, 5 Lua clips with fast strafes/orbits/shakes and
  walking NPCs, 307 consecutive GT pairs, GT |flow| mean 6.9 px, p95 15.8, max 29.6 px; 66 pairs
  with >= 20 px)**: static pixels EPE 0.0017 px (p99 0.006, 0 % > 0.5 px, 274 M pixels). 0.73 % of
  pixels (per-pair max 3.6 %) are marked dynamic and routed to optical flow; warp error there 13.3
  (8-bit levels; identical to optical flow alone, zero motion 33.6). Details in docs/motion-results.md.
- **TF2 (2026-12-11, DXVK-native 2.3, ctf_2fort offline listen server, scout noclip path)**: the
  descriptor-set path finds the camera (rows match `getpos`/`getang` exactly, e.g. yaw 126, pitch
  -16, r3.w = -dot(forward, eye)), in 92-98 % of frames. **Open problem**: in 2 of 3 runs the
  camera stamped on a frame's depth was one frame off on about a third of the moving frames (the
  depth of frame N reprojects exactly with the camera of N-1 or N+1). The depth test catches most
  of them (whole frame to optical flow), but not all (live dump: |mv| 33 px, warp error 7.8 vs 9.1
  for zero motion). Cause not found (not the constant cache: same with and without it). So native
  Linux Source builds (`tf_linux64`, `hl2_linux`, ...) no longer get engine-reproject
  automatically; set `backend = engine-reproject` to try it. Warp numbers in
  docs/motion-results.md. Side effect of any TF2 run: the game rewrites `tf/cfg/config.cfg` (and
  its Steam Cloud copy) on quit; the test scripts back it up and restore it.
- **Cost** (RTX, 1920x1080 unless noted): the CPU constant scan costs median 0.3-0.55 ms per frame
  (p99 0.6-1.5 ms) in GMod (DXVK 3.1) with an address-only cache, 0.84-1.0 ms (p99 2.1-2.4) with the
  content-hash cache below (measured with the machine under load average 12, so an upper bound;
  ~160 constant blocks read per frame, each must be read to hash it), and 0.4-0.5 ms (address
  cache) / 1.3-1.7 ms (hash cache, same load) in TF2 (DXVK 2.3, which binds ~5 UBOs per draw). It
  runs on DXVK's command-stream thread, not the GPU. Constant blocks already searched in this pass
  (same address and same content hash, 16 entries) are only re-voted, not searched again; the
  content hash keeps it exact when DXVK rewrites an address. `engine_motion.comp`
  GPU time: median 0.05-0.065 ms at 1080p, 0.17 ms (p99 0.27) at 3840x2160 (timestamp queries; the
  compute optical flow it replaces costs 0.34 ms at 1080p). Both are in the `engine camera:` log line.
- Logs: `engine camera: found in N/M frames (...); search CPU/frame median X us p99 Y us;
  engine_motion GPU median ...` every 10 s (2 s and the matrix rows with `REFRAKT_INJ_DEBUG=1`),
  `motion: engine-reproject ...` / `motion: engine camera not available ...`.

### Camera jitter (`engine_jitter`, injector mode, default `auto`)

`[provider.motion] engine_jitter = auto|on|off` (or `REFRAKT_MOTION_ENGINE_JITTER`),
`engine_jitter_phases` (2-64, default from the upscale factor: 8 * (output / render)^2 = 8 for
DLAA): sub-pixel camera jitter for the jitter-aware temporal effects (`accumulate` (FSR2),
`dlss_dlaa`). **This changes the game's rendering**: every 3D draw of the main view is offset by up
to half a pixel per frame. Policy (`layer/src/jitter_logic.h`, unit tested):

- `auto` (default since 2026-12-14): only while `dlss_dlaa` or `accumulate` is in the running chain
  (`taa` is not jitter-aware: it shimmers more with jitter, see below), the engine camera is found,
  the command line does not contain `+connect` / `steam://connect`, and the game does not jitter its
  own projection. `on`: the same without the chain condition. `off`: never.
- **Game / mod jitter detection** (any game with an engine camera): the off-centre term of the
  camera's projection, dot(r0.xyz, r3.xyz) / |r3.xyz|^2 for clip rows r0 (x) and r3 (w, unit view
  forward), is independent of the camera's position and rotation, so it can be watched while the
  camera moves. A sub-pixel term taking >= 4 distinct values in a 32-frame window is a jitter the
  game (or a mod: Photon's TAA applies Halton 2,3 through ShaderApi LoadMatrix) already applies.
  Then refrakt injects nothing, the camera handed to engine-reproject is the unjittered one (the
  off-centre removed), and the game's offset (px) becomes `FrameContext::jitter` with the number of
  distinct positions as the phase count, so DLSS / accumulate run on top of the game's jitter.
  32 constant frames end the detection. Log: `injector: the game jitters its projection itself`;
  `refrakt status`: `jitter  game (...)` / `refrakt (...)` / `none: <reason>` (stats.json
  `jitter_source`). Not covered: a game that jitters through the viewport origin instead of the
  projection, or one whose camera the scan does not find (then nothing is injected either: no
  camera, no refrakt jitter).

- **How**: instead of rewriting the camera constants (risky: shared constant buffers, shadow /
  water / skybox cameras, GPU faults), the layer shifts the viewport. It shadows the app's
  `vkCmdSetViewport*` and depth-test state per command buffer and, before each draw into the main
  depth with depth test on, sets the viewport shifted by the jitter (Halton 2,3, centred on 0, in
  px). A viewport shift is the same as a projection jitter. Draws without depth test (HUD, 2D,
  post-processing) and all other render targets (shadow maps, water reflection/refraction, the
  3D-skybox pass on its own depth) get the app's viewport unchanged. The jitter is fixed per frame
  and follows the depth copy through submit to present like the camera.
- **Convention**: pixel p shows the unjittered image at p - j (+x right, +y down; FSR2's projection
  jitter sign). `FrameContext::jitter` / `jitterPhases` carry it to effects (docs/contracts.md).
  engine-reproject removes it: the motion it writes is the unjittered camera motion.
- **Consumers**: `accumulate` passes it as FSR2 jitter and sequence length; `dlss_dlaa` as NGX
  `Jitter_Offset` (param `jitter_sign`, default +1, env override `REFRAKT_DLSS_JITTER_SIGN`; +1 confirmed in
  GMod 2026-12-11: -1 makes the static image wobble 25x more, see `docs/motion-results.md`
  "DLAA in Source"); `taa` only uses the motion.
- **Validated (2026-12-11, GMod freddysnoevent, static view, 1080p, 8 phases, A/B toggled in the
  same session with `REFRAKT_JITTER_TOGGLE`)**: 93 % of eligible main-view draws jittered (the rest
  had depth test off); HUD crisp and unmoved in all frames; output wobble (phase correlation)
  mean 0.002 px with accumulate. Distance to a supersampled reference (mean of the jittered
  sources): **accumulate 3.23 -> 1.98 (39 % closer)**, output shimmer 0.21 -> 0.55 (source 3.9).
  **taa gains little (4.16 -> 4.00) and shimmers more (0.03 -> 2.5, wobble 0.05 px)**: refrakt's
  taa is an EMA with a variance clip and no jitter-aware reconstruction, so use jitter with
  `accumulate` (or DLAA), not with `taa`.

## Real-game runs: Team Fortress 2 (2026-12-08)

TF2 native Linux, `-vulkan` (DXVK-native D3D9), Steam Linux Runtime sniper, offline
(`-insecure`, `sv_lan 1`, local listen server, bots), 1920x1080 in a hidden `kwin_wayland --virtual`.

- **Injector**: main depth = 1920x1080 D24S8 (fmt 129), 1 sample with `mat_antialias 0`, the only
  candidate; standard-Z (median z ~0.98); colour/depth pairs line up (checked on recorder dumps).
  The recorder's colour is the presented image before the chain. DXVK re-records every frame, so
  the copies start as soon as the depth is picked. Inside pressure-vessel the container has its own
  `$XDG_RUNTIME_DIR`: use `REFRAKT_LOG_FILE`, read stats via `/proc/<pid>/root/run/user/<uid>/refrakt/`.
- **Post** (`refrakt run`, chain taa, sharpen, ssao, depth from refraktd DA2-small TRT): 60 fps
  (gamescope 60 Hz), GPU total min 1.64 / p50 3.29 ms (shared GPU).
- **Dataset**: `tools/capture/` (RCON driver, per-map split) + `python -m refrakt_ml.ingest`;
  per map ~390 captures at 1 s, ~60 % kept. Drops: flat (black void when the free roam leaves the
  map, ~20 %), duplicates (~13 %), sky > 85 % (~7 %), near clip (~1 %).

## Proton runs (2026-12-09, wave4/proton)

**Launching a Steam/Proton game without the Steam client** (what `refrakt run|inject -- …` needs):
run the game's compat tool directly from the game's `bin` dir with
`STEAM_COMPAT_DATA_PATH=<library>/steamapps/compatdata/<appid>`,
`STEAM_COMPAT_CLIENT_INSTALL_PATH=~/.local/share/Steam`, `STEAM_COMPAT_INSTALL_PATH=<game dir>`,
`SteamAppId=SteamGameId=<appid>`, then `<compat tool>/proton waitforexitandrun <exe> …`. Use the
Proton the prefix was made with (`compatdata/<appid>/version`, here GE-Proton11-11) or the prefix
gets upgraded. Cyberpunk 2077 starts this way (SteamAPI init fails, the game runs anyway), but it
rewrites `UserSettings.json` with blank language entries: back it up and restore it. Put a `steam` /
`xdg-open` shim first in `PATH` so nothing can start the real client on the desktop.

**Cyberpunk 2077** (vkd3d-proton, GE-Proton11-11, 1920x1080 hidden kwin, injector mode):
- The layer named the process `er-skip`: Wine rewrites argv, glibc's
  `program_invocation_short_name` points into it. Fixed (name from `/proc/self/cmdline`).
- vkd3d-proton presents through Xwayland (fmt 44, usage 0x12 -> 0x1b), injector hooks load.
- During the intro video the only depth images drawn to are 594x446 D32S8 (fmt 130), a 4096²x4
  D32 shadow array and 1024x768 D32S8: none plausible (aspect), so no main depth (correct: a video).
- The main menu / in-game depth pick, fps and GPU ms were **not measured**: from ~01:37 the GPU
  refused new channels system-wide (`NVRM … KernelChannelGroupApi alloc … NV_ERR_STATE_IN_USE`,
  `vkCreateDevice` -> `VK_ERROR_INITIALIZATION_FAILED` even for vulkaninfo, Xwayland/glamor
  aborting) while several agents shared the GPU; an idle hidden kwin + Xwayland was enough to tip it
  over. Likely leaked GSP channel groups (an Xid 31 in another process preceded it); needs a reboot.
- `REFRAKT_INJ_DEBUG=1` now logs the depth candidates every 2 s.
- `vkGetDeviceImageMemoryRequirements(KHR)` is hooked so vkd3d-proton's placed-resource sizing sees
  the TRANSFER_SRC|SAMPLED usage the injector adds to depth images.

**Proton blocklist** (check-only, nothing launched): installed EAC games Helldivers 2 (553850),
Insurgency: Sandstorm (581320) and Space Marine 2 (2183900) are refused when launched by exe path
(`anti-cheat folder found: …/EasyAntiCheat`, exit 3). `steam -applaunch <id>`,
`steam://rungameid/<id>` and `STEAM_COMPAT_DATA_PATH=…/compatdata/<id>` were **allowed** (AppIDs
were only matched against the list): now resolved via `libraryfolders.vdf` +
`appmanifest_<id>.acf` to the install dir and scanned, and a relative `game.exe` scans the cwd.
Note: the CLI prefers an installed `~/.local/bin/refrakt-blockcheck` over the build tree's, so
the fix reaches `refrakt inject check` only after `refrakt install`.

`tools/capture/check_depth.py SESSION` checks recorder dumps (depth/colour edge alignment at
offset 0, share at the clear value, sample count); intended for the MSAA (TF2
`+mat_antialias 4`) and vkd3d verification that could not run here.
