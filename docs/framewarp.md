<!-- SPDX-License-Identifier: MIT-0 -->
# Reflex 2 Frame Warp via Proton (RED Engine first, then Unreal)

Goal: run NVIDIA Reflex 2 Frame Warp (the runtime `nvngx_latewarp.dll` with
its inpainter) in single-player games on Linux through Proton, starting with
Cyberpunk 2077 and then Unreal Engine. Not every game has to work.

> **Single-player games only.** Frame Warp here works by loading ReShade and an
> add-on that hooks the game's code. Never use it with online games or any
> game that has anti-cheat: it will look like cheating software and can get
> your account banned. `refrakt framewarp install` refuses games on the
> injection blocklist, with no override.

Status (2026-12-14 12:15):
- **Proven: NVIDIA's Frame Warp feature (NGX feature 15, Latewarp) creates
  and warps under Proton.** This is Cyberpunk 2077 2.51 on GE-Proton11-11
  (vkd3d-proton), driver 620.85.02, with ReShade 6.8.0 and the forked add-on.
  In run 7 it created at 1920x1080 and warped 600 frames with no errors.
- The game crashes in the first runs came from an ABI mismatch, not from Frame
  Warp: the prefix's old `msvcp140.dll` vs the add-on's constexpr
  `std::mutex`. The fork builds around it.
- The game is stable with all hooks for 8-minute sessions.
- **Not shown yet: a warped frame in gameplay.** The hidden test harness never
  got past Cyberpunk's main menu (runs 6-13, see below). The 600 warps of run 7
  were on the menu's 3D background.
- The launcher glue is written: `refrakt framewarp install|remove|status|on|off`.
  The warp can be judged in real play with it (steps below).
- Unreal Engine is not started.

Status of the Vulkan route (2026-12-14 15:00, "Vulkan route" below):
- **Native Linux NGX can't run Frame Warp.** The Linux NGX core reports
  `Latewarp.Available=0` (FeatureNotFound), and the driver ships no Linux
  latewarp snippet.
- **Through Wine it works.** A small Windows helper, `refrakt-lw-helper.exe`,
  runs the warp on its own VkDevice. It uses the Wine NGX core's Vulkan API and
  `nvngx_latewarp.dll` 310.7.0. The warp costs 0.087 ms GPU at 720p and
  0.17-0.22 ms at 1080p.
- **Zero-copy sharing with Linux processes works.** The helper exports its
  images, and the Linux side imports them through `pidfd_getfd`.
- The per-frame hop costs 0.74-0.88 ms median on the CPU clock from start to
  output (`refrakt-lw-bench`, 1080p). From the mouse sample to the warped output
  it is 0.55-0.61 ms.
- Real GMod frames warp correctly offline, with the HUD kept in place.
- **Not done:** the layer integration (present-path split), the camera and
  mouse feed, and in-game runs.

## What the pieces are

**The add-on**: [chasmlol/reflex2-framewarp-reshade](https://github.com/chasmlol/reflex2-framewarp-reshade)
v0.6.0, MIT, a ReShade 6.8.0 add-on (DX12 only).
- **Warp**: the add-on calls NGX directly (`NVSDK_NGX_D3D12_Init` with
  NVIDIA's sample app id, feature `NVSDK_NGX_Feature_Reserved15` = 15, from
  `nvngx_latewarp.dll` next to the add-on). Parameters are `Latewarp.*`:
  - inputs: `HudlessColor`, `Depth` (raw device depth, `Latewarp.DepthInverted`),
    optional `Backbuffer` + `UIColorAlpha` (the runtime keeps the HUD in place),
    optional `NoWarpMask`, `Output` (UAV);
  - cameras: `WorldToViewMatrix`/`ViewToClipMatrix` (target) and
    `PrevRendered*` (rendered), row-vector 4x4, or a 128-byte GPU
    `Latewarp.MatrixBuffer` (M = target clip -> rendered clip and its inverse,
    written as late as possible);
  - `MotionVectors` = null; `FrameID` increments.
  The runtime does reprojection plus inpainting of disoccluded and edge pixels.
  Wrapper: `src/latewarp.{h,cpp}`.
- **Game data via Streamline**: the add-on patches the game exe's IAT entries
  for `sl.interposer.dll`. It gets the per-frame camera from `slSetConstants`
  (pos/right/up/fwd, `cameraViewToClip`, `clipToPrevClip`, `depthInverted`),
  depth and the HUD-less colour from `slSetTag` (depth is copied when DLSS or
  DLSS-RR is evaluated), frame pacing from the Reflex/PCL markers and
  `slReflexSleep`, and DLSS-G state and options. It also wraps
  `GetRawInputData`/`RegisterRawInputDevices` (mouse) and XInput.
- **Cyberpunk-only extras**, all optional: three byte-signature hooks
  (camera hand-over to the renderer = "draw ahead", the look code =
  mouse-to-angle scale and controller, the planes' camera maker = gun held
  still), a vtable patch for third-person cameras (2.51 exe timestamp check),
  and two recognised HUD shaders recompiled with an extra coverage output
  (needs `dxcompiler.dll`/`dxil.dll`). Without them the add-on falls back to
  measuring degrees per mouse count from the Streamline cameras.
- **Needs**: DLSS (or DLAA) on, for depth; DLSS Frame Generation on in the
  game, for the HUD-less frame (the add-on keeps FG itself off in Streamline
  unless its own checkbox is ticked).

**The runtime, checked 2026-12-14**: the copy tested is 931,952 bytes,
FileVersion 310.7.0.0, and its SHA-256 matches the add-on's. It exports complete NGX snippet surfaces for
**D3D11, D3D12 and Vulkan** (`NVSDK_NGX_VULKAN_Init`/`Init_Ext`/`Init_Ext2`,
`CreateFeature`/`CreateFeature1`, `EvaluateFeature`,
`GetFeatureInstance/DeviceExtensionRequirements`, …), plus
`GetSnippetVersion`, `GetDriverVersionEx` and `GetGPUArchitecture`. It imports
only VERSION, ADVAPI32, USER32 and KERNEL32. A Vulkan route (NGX core
Vulkan path, or the snippet directly as the DLSS5VKLayer helper does for
dlssnr/dlssg) is therefore possible in principle, for games under vkd3d-proton
and perhaps for refrakt later.

**The runtime**: `nvngx_latewarp.dll` 310.7.0 (SHA-256
`4CD075C1…A893D2`, under 1 MB). Bring your own, from an NVIDIA app or game you
own that ships it: refrakt never downloads, vendors or commits it.

**Linux driver side (620.85.02)**: the Wine NGX core that the Linux driver
ships (`/usr/lib/nvidia/wine/_nvngx.dll`, copied into prefixes by Proton
with `PROTON_ENABLE_NVAPI`) has `latewarp` in its feature-name table next to
`dlssg`/`dlssd`, plus `LatewarpEnabled`, `Latewarp.Available`,
`Latewarp.NeedsUpdatedDriver`, `Latewarp.MinDriverVersion*` and
`Latewarp.FeatureInitResult`. `libnvidia-ngx.so` has the same strings. So the
driver knows the feature on Linux. Whether it accepts and creates it through
vkd3d-proton is the open question, and it needs the DLL to answer. The
DLSS5VKLayer project found that NGX snippet DLLs (dlssnr, dlssg) also export
a Vulkan entry surface usable from a Wine process (with a caller-identity
check). Whether `nvngx_latewarp.dll` does is unknown until the DLL is here
(`winedump -j export`). If it does, a Vulkan path is possible as well.

## Test 2026-12-14 (Cyberpunk 2077 2.51, GE-Proton11-11, hidden)

Setup (`tools/framewarp/cp2077_session.sh`, backups and kwin via
`tools/capture/cp2077/session.sh`):
- hidden `kwin_wayland --virtual` with Xwayland, 1920x1080;
- muted (`PULSE_SERVER=unix:/nonexistent`, `SDL_AUDIODRIVER=dummy`,
  `PIPEWIRE_REMOTE=none`, ALSA null, `-nosound`);
- refrakt layer, DLSS5 (DLSSNR) layer and parallax_cap all disabled by env;
- game started directly with GE-Proton (no Steam client, offline);
- ReShade 6.8.0 add-on build (`ReShade64.dll` as `dxgi.dll`,
  `WINEDLLOVERRIDES=dxgi=n,b`) plus the release `FrameWarp.addon64` v0.6.0
  (digest checked against the GitHub release), no `nvngx_latewarp.dll`;
- session settings: the save's own (DLSS Balanced, DLSS FG + Dynamic MFG
  on, HUD visible), but 1080p, RT off, medium textures.

Saves, settings, configs, r6 cache, Steam userdata and registry were backed up
to `~/.cache/refrakt/save-backups/cp2077-20261214-092601`. Restore was
verified identical, and bin/x64 is byte-identical to before (manifest
`pre-bin.sha`). Our two crash dumps are moved to
`~/.cache/refrakt/framewarp/run/dumps/`.

Results:
1. **ReShade loads under Proton/vkd3d-proton**: it hooks dxgi/d3d12, sees
   D3D12CreateDevice, and loads the add-on ("Registered add-on Frame Warp …
   ReShade API version 20").
2. **The Streamline hooks attach**: "the game's calls now pass through the
   add-on: slSetConstants, slSetTag, slEvaluateFeature, slGetFeatureFunction,
   slIsFeatureSupported, slIsFeatureLoaded, slSetFeatureLoaded,
   GetRawInputData, RegisterRawInputDevices" plus XInput. Nothing was missing.
3. **The game then hung** in both runs, at 0% CPU with every thread waiting
   on a wineserver pipe. The game wrote a REDEngine dump
   (`ReportQueue/…/Cyberpunk2077.dmp`) without an exception record. The main
   thread was in `VCRUNTIME140!memchr`, the add-on's byte-signature scan of the
   66 MB `.text` that runs in `AddonInit` inside the game's
   `D3D12CreateDevice`. The game's watchdog/crash handler fired and then hung
   in its reporter. Run 1 used the stock add-on. Run 2 used a local byte
   patch of the add-on's import table that disables `divert()`'s
   suspend-all-threads step (a known Wine deadlock pattern), and hung the same
   way. So the hang is the scan running on the game's thread under Wine: slow
   paging, because the machine was deep in swap (15-28 GB, after the 09:12
   OOM), plus the watchdog. The thread freeze alone did not cause it.
4. Not reached: the swapchain, NGX init of feature 15, camera/depth tags,
   warp, screenshots, latency. No Xid. Nothing audible (no sink inputs).

Stopped there: the RAM rule (>= 6 GB available, at most one game) leaves no
room for another Cyberpunk run while training uses about 20 GB, and the
runtime DLL is missing anyway.

## Run 3, 2026-12-14 09:57 (fork build + runtime DLL, scoped)

The game ran in its own scope (`run-p874034-…scope`, MemoryMax 7G, choom
900) on hidden display `:5`, with no `WAYLAND_DISPLAY`, muted, and zero
sink-inputs.
- With the hooks off the game thread, the camera hand-over hook and "2.51
  camera tracking ready" now log.
- A REDEngine dump was written at 09:57:31 again. The main thread was in
  `winevulkan` (device creation was proceeding) and the add-on's worker in
  `memchr` (the look-code scan).
- In all three runs a signature scan was running when the dump fired. The
  dumps carry no exception record.

The run was stopped by hand: another agent's GMod had started 18 s earlier
(two games at once, VRAM 15.58 GB peak). Restore was verified identical.

Changes since then:
- the fork's scans read only committed readable pages (VirtualQuery), are
  SEH-guarded, and log under Wine (commit `d33b54b`);
- the next run uses `WINEDEBUG=+seh` so the faulting thread and address are
  logged even though the game's handler swallows the exception.

`tools/framewarp/fw_run.sh` drives a whole run under the machine-wide lock
(`flock -n $XDG_RUNTIME_DIR/refrakt-game.lock`):
- pre-checks: no other game, VRAM >= 3 GB free, RAM;
- fresh backup and verify;
- install;
- hidden kwin;
- `fw_guard.sh` (kills on MemAvailable < 3 GB, VRAM > 15.5 GB, Xid, time
  limit) plus `guard.py`;
- menu, Continue, XTest pans with F10 on and off, screenshots into
  `$REFRAKT_QA_DIR/framewarp/`;
- uninstall, restore and verify, all before the lock is released.

Process checks first used `pgrep -x` on the comm name (later argv[0], see runs 4-6). `pgrep -f "Cyberpunk2077.exe"`
also matches the agent's own shell, whose command text contains the pattern;
that is what the "pid 729215 on the user's display" alarm was.

## Runs 4-6, 2026-12-14 10:00-10:38 (root cause found, game stable)

**Root cause of the earlier hangs and dumps: the prefix's old C++ runtime,
not the signature scans.** Runs 4 and 5 used `WINEDEBUG=+seh,+loaddll,+threadname`,
which logged the fault the game's own handler had been swallowing: an access
violation in `MSVCP140.dll+0x12EB0` (`_Mtx_lock`) on the add-on's thread.
- Proton prefix 1091500 has `system32\msvcp140.dll` 14.28.29334.
- The add-on is built with the STL from MSVC 14.4x, where `std::mutex` is
  constexpr-constructed and its inner pointer stays null until the runtime
  fills it. 14.28 does not, so the first lock dereferences null.
- (Windows with a current VC++ redistributable never sees this.)

Fix (fork commit `549c92e`): build with `/D_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR`
in `build-linux.sh` and `build.bat`. The build now imports
`_Mtx_init_in_situ`. The same commit adds a `framewarp-nogamecode.on` switch
that skips the Cyberpunk byte-signature hooks, for control runs.

**Run 6 (10:30-10:38, fixed build, all hooks, `+seh,+loaddll`): no crash.**
- 481 s in game (menu, Continue, load, F10 pans) at 75-260 fps.
- All four code scans: 1 match each, 0 faults, 13-69 ms.
- Camera hand-over and look hooks ran about 1000 times every 5 s; first-person
  camera, about 1000 usable hand-overs every 5 s.
- `+loaddll` shows the driver's NGX core loading `nvngx_latewarp.dll` from the
  game folder while it lists features, then unloading it; the DLL itself
  loads under Proton.
- **The add-on never called NGX Init or CreateFeature.** It creates the
  feature on the first frame it has to warp, and it warps only when the mouse
  has moved. Every frame was "the mouse still": the XTest mouse moves on the
  hidden kwin never reached the game's raw input ("0 told, 0 read"). The
  pan screenshots are therefore unwarped.
- Restore verified identical, `bin/x64` identical, sink-inputs empty
  throughout, guards quiet.

Run 7 uses the add-on's own `framewarp-selftest.on`: for 600 frames that have
depth, a fixed 0.003 rad turn is forced, so init and create run without any
mouse input.

Incidents and tooling fixes in these runs:
- Process checks match argv[0] (`Cyberpunk2077.exe`), not the comm name.
  Cyberpunk renames its main thread "GameThread", which changes comm, and
  `pgrep -f` also matches the agent's own shells.
- `flock -o` is used so background children don't inherit the game lock. A
  stale `guard.py` had held it once. Guards are killed by their `R=` env tag.
- Run 5: a helper script was edited while the cleanup was running it, so bash
  ran a half-written file and left the files in `bin/x64`. They were removed
  by hand and verified identical. `fw_run.sh` now copies its helper scripts
  into the run dir first.

## Run 7, 2026-12-14 10:54 (selftest): feature created

This was the same build as run 6 with `framewarp-selftest.on` beside the add-on.
For 600 frames that have depth, the add-on forces a fixed 0.003 rad turn,
which needs no mouse input.
- 10:54:22.907 `Frame Warp: NGX initialised for the add-on`
- 10:54:23.060 `Frame Warp: NVIDIA's feature (NGX 15) created for 1920x1080`
- Counters: warped 1 + 532 + 67 = 600 frames, 0.17 degrees each, evaluate
  succeeded every time. There was no `create feature failed`, no give-up, no
  dump and no crash.
- `nvsdk_ngx.log` holds only the usual probes for `_nvngx.dll`/`nvngx.dll` in
  the game folder (error 126) before it uses the driver's copy in system32.
  The app id passes `CreateFeature_Validate`.
- The 600 selftest frames were all used in the main menu, before Continue, so
  the in-game screenshots (`$REFRAKT_QA_DIR/framewarp/1055*`,
  `1056*`) are not warped. The pan phase counted frames as "mouse not trusted
  to turn the camera", so some XTest motion arrived as raw input there.
- 152 s in game. Restore and `bin/x64` verified identical; sink-inputs empty.

**Verdict:** the hard part works. The NGX core, `nvngx_latewarp.dll` 310.7.0
and its inpainting warp all run through vkd3d-proton on this machine, and
nothing NVIDIA-side blocks Frame Warp under Proton. What is left is
integration and measurement:
1. warp shown in game: start the selftest after loading (the add-on's
   `framewarp-dump.on` captures one warped frame), or drive real mouse motion
   that Wine passes as WM_INPUT;
2. latency and artefact numbers from the add-on's counters;
3. UE and the refrakt glue (next steps below).
Install needs a fixed build of the add-on: upstream's release crashes in any
prefix whose `msvcp140.dll` is older than 14.40.

## Runs 8-13, 2026-12-14 10:59-12:12 (in-game warp attempts)

Goal: warp-on/warp-off pairs in gameplay, crops of disocclusion edges, HUD and
gun, and GPU ms plus VRAM per evaluate.

Tooling added for this:
- Fork commit `81a5e9a`: `framewarp-selftest.go`, written while the game
  runs, starts a self-test with text "frames radians". Every evaluate is
  timed with D3D12 timestamps into `framewarp-gpu.csv` (columns: warp, µs,
  GPU ms, self-test flag, VRAM used and budget from DXGI). A summary line is
  logged every 256 warps.
- `fw_run.sh` has a `series` phase. For each turn in `FW_SERIES` it writes
  the self-test, takes a screenshot, and takes `FW_DUMPS` dumps; each dump is
  the add-on's `framewarp-dump.on` capture of one warp (the game's frame,
  HUD-less scene, HUD cover, warped output and depth, all of the same frame).
- `tools/framewarp/fw_sheets.py` turns dumps into contact sheets: off and on
  side by side, a difference map, and 2x crops at the strongest depth edges
  (inpainting), the HUD and the gun.

Findings:
- **Runs 6-8 never left the main menu.** Pressing Return twice on the menu
  does nothing. Everything the earlier runs logged in "gameplay" was the menu.
  The camera never moved: the mean pixel difference across the pans is 0.39.
- The menu's 3D scene evaluates DLSS for about the first 90 s only. After that
  the add-on gets no depth (0 depth copies), so a self-test started later has
  nothing to warp. That is why runs 8-13 show `warped 0` and wrote no dumps.
- Runs 9-13 click CONTINUE (the menu cursor follows XTest relative motion).
  About 3 s later a cinematic plays with "PRESS [SPACE] TO CONTINUE".
  - Tapping space returns to the main menu (runs 9, 11, 12).
  - With no input at all (run 13), it plays about 20 s of different scenes and
    then returns to the main menu by itself.
  - So the click starts a video, not a save load. Either the click lands on
    another menu target, or the load fails and drops to the menu.
- Run 12 was the control with `framewarp-nogamecode.on` (none of the add-on's
  Cyberpunk code hooks). It behaved the same, so the add-on's hooks are not
  the cause.
- Mouse input: XTest relative motion does reach the game's raw input. The menu
  cursor moves and the add-on counts pan frames as "mouse not trusted" (it is
  still learning the mouse scale), not "mouse still". Earlier capture sessions
  in this prefix also drove the camera this way.
- Every run: restore verified identical, `bin/x64` identical, sink-inputs
  empty, peak VRAM about 7.1 GB, peak game RSS about 4 GB.

Not measured, and needs gameplay: warp quality (disocclusion and inpainting),
HUD and gun handling, evaluate GPU ms. The instrumentation for all of these is
in place. For the next hidden attempt, open LOAD GAME and pick the save row
explicitly, with screenshots after every step; or have the user load a save
once, then run the series.

## Try it in a real session (`refrakt framewarp`)

`cli/refrakt_framewarp.py` adds `refrakt framewarp`.

1. Put three files in `~/.local/share/refrakt/framewarp/files/` (or pass
   `--files DIR`). refrakt never downloads or ships them.
   - `ReShade64.dll`: ReShade 6.x **with add-on support**.
   - `FrameWarp.addon64`: a build with the Linux/Proton fixes (see "The add-on
     fork" below).
     `install` warns if it gets the upstream release build, which crashes in
     prefixes with an older `msvcp140.dll`.
    - `nvngx_latewarp.dll`: from an NVIDIA app or game you own that ships it. If it
      is not in this folder, `install` uses the copy that
      `refrakt nvidia-files get latewarp` keeps in refrakt's store
      (docs/nvidia-files.md).
2. Run `refrakt framewarp install steam_1091500` (add `--no-game-code` to skip
   the Cyberpunk camera and look hooks).
   - It refuses games that fail the injection blocklist; there is no override.
   - It refuses if any target file already exists, and overwrites nothing.
   - It writes `dxgi.dll`, the add-on, the NGX DLL and `ReShade.ini` next to
     the exe (`bin/x64`).
   - It records the folder's previous contents and every file it writes with
     its sha256 in `~/.local/share/refrakt/framewarp/installed/<id>.json`.
3. Set the Steam launch options to `WINEDLLOVERRIDES="dxgi=n,b" %command%`,
   or `WINEDLLOVERRIDES="dxgi=n,b" refrakt play -- %command%`.
4. Play. F10 toggles the warp. The add-on's overlay shows "Turn latency" and
   its counters. `refrakt framewarp status` shows the last NGX result from
   `ReShade.log`.
5. Off switch: `refrakt framewarp off <game>` moves `dxgi.dll` aside, and the
   game then starts without ReShade. `on` puts it back.
6. `refrakt framewarp remove <game>` deletes exactly the recorded files and
   what ReShade and the add-on wrote (logs, `framewarp-*`, NGX logs). It then
   checks the folder against the record. Anything it didn't write is reported,
   never deleted.

## The add-on fork (Linux/Proton fixes)

The fixes above are kept in a fork of the upstream add-on (MIT, attribution
note at the top of its README, licence unchanged), which will be published
separately. Until then, build it from upstream source with these changes:
- under Wine (ntdll exports `wine_get_version`) install the game-code hooks on
  a worker thread, not the game's, and have `divert()` write the jump without
  freezing threads (page made writable; tail first, then the 8 bytes holding
  the jump opcode); Windows behaviour is unchanged;
- signature scans read only committed readable pages (VirtualQuery) and are
  SEH-guarded;
- compile with `/D_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR` (old `msvcp140.dll` in
  Proton prefixes).

Linux build: clang-cl + lld-link against an [xwin](https://github.com/Jake-Shadle/xwin)
sysroot (you must accept Microsoft's licence for it yourself; nothing from it
is redistributed). Fetch `deps/` as upstream's `scripts/fetch-deps.bat` does.
The NGX import library is a Git LFS file in NVIDIA's Streamline repository;
check it against the LFS pointer's sha256. The output exports
`AddonInit`/`AddonUninit` and imports the same runtime set as the release
build.

Side note (pid 729215 at about 09:37, flagged by the coordinator as
"Cyberpunk2077.exe on the user's display, unmuted"): no Cyberpunk ran after the
09:35 restore. Nothing changed in the game folder or prefix 1091500, there
were no new crash reports, and Steam has no launch of 1091500 that day. The
process was most likely this agent's static `winedump`/`python3` read of the
exe, whose command line contains `Cyberpunk2077.exe` and which inherits the
terminal's display variables. Keep game exe paths out of the command lines of
such tools (pass them through a variable or symlink), so process detectors
don't mistake them for games.

## Vulkan route: Frame Warp for any Vulkan/DXVK game (2026-12-14)

Goal: Frame Warp from refrakt's own Vulkan layer. That covers GMod and TF2
(DXVK / `-vulkan`), native Vulkan games and vkd3d games, with no ReShade and no
per-game code hooks.

### Native Linux NGX: not possible (driver 620.85.02)

Run `refrakt-ngx-probe --feature lw` (built with `-Ddlss=enabled`):

```
caps: Latewarp.Available=0 init=0xbad00004(FeatureNotFound) needsDriver=0
RESULT create(latewarp=15, 1920x1080) = 0xbad0000b UnableToInitializeFeature
```

`libnvidia-ngx.so` loads only snippets named `libnvidia-ngx-*.so`, signed by
NVIDIA (it loads them through a memfd after a signature check). The driver
ships only `libnvidia-ngx-builtin-dlssd.so`, and no Linux latewarp snippet
exists. A native process can't load `nvngx_latewarp.dll` either: that would
take a PE loader plus Windows-ABI thunks for every Vulkan call, against an
internal core/snippet interface. So in-process Frame Warp in refrakt's layer
waits on NVIDIA.

### Through Wine: works

`effects/framewarp/helper/lw_helper.cpp` builds `refrakt-lw-helper.exe` with
clang-cl and the xwin toolchain (`helper/build.sh`).
- **MSVC ABI is required, so not mingw.** `NVSDK_NGX_Parameter` has
  overloaded virtuals, and MSVC and Itanium order them differently in the
  vtable.
- It runs under Wine with the driver's Wine NGX core
  (`/usr/lib/nvidia/wine/_nvngx.dll`, copied into the prefix's `system32` as
  Proton does).
- It creates its own VkDevice through winevulkan and initialises NGX with the
  core's `NVSDK_NGX_VULKAN_Init_Ext2`. The public `Init` signature answers
  `OutOfDate`, as on Linux.
- The core finds `nvngx_latewarp.dll` in the exe's folder.

What the prefix needs:
- dxvk-nvapi (`nvapi64.dll`). The core asks NvAPI for the GPU architecture;
  without it, init fails with `PlatformError`.
- DXVK's `dxgi.dll`. dxvk-nvapi needs a DXGI factory.
- A display for the Vulkan surface extensions. The tests use a hidden kwin
  from `tools/lib/hidden-display.sh`.

GE-Proton ships both DLLs; copy them from its `files/lib/wine/{nvapi,dxvk}`.
The tests used system Wine 11.23, a scratch prefix, and the overrides
`nvapi64,dxgi,d3d11,d3d10core=n`.

Results (RTX 5060 Ti, driver 620.85.02, `nvngx_latewarp.dll` 310.7.0):
- `--selftest` (synthetic checker floor, near box, wall; 2 degree yaw):
  - init Success, `Latewarp.Available=1`;
  - the core logs `feature latewarp snippet ... version: 310.7.0`;
  - create Success at 1280x720;
  - 8/8 evaluates, 0.087 ms GPU each;
  - visibly warped: parallax between the box and the wall, inpainted left edge.
  - Sheet: `$REFRAKT_QA_DIR/framewarp/vk_helper_selftest_yaw2.png`.
- `--replay` with a real GMod frame from a layer dump with the pre-UI grab
  (`tools/framewarp/lw_replay_prep.py`, gm_construct, 1920x1080):
  - 0.22 ms GPU with the HUD path;
  - the scene turns, and the HUD (health, hints, net graph) stays in place;
  - the left edge is inpainted; at 3 degrees a smear is visible there.
  - The viewmodel (gun) is part of the scene in Source, so it turns with it.
    It should go into `Latewarp.NoWarpMask` (to do).
  - Sheet: `$REFRAKT_QA_DIR/framewarp/vk_helper_gmod_replay_yaw1_3.png`.

### Sharing frames with the Linux side, zero-copy

Linux to Wine does not work in Wine 11:
- winevulkan imports only handles that name a wineserver D3DKMT object;
- a handle made with `wine_server_fd_to_handle` is not one, so winevulkan
  silently allocates new memory (`Unsupported memory fd type`);
- PE code can't receive fds either: no `SCM_RIGHTS`, and Wine's syscall user
  dispatch traps raw syscalls.

Wine to Linux works:
1. The helper allocates exportable images (`OPAQUE_WIN32`, dedicated).
   winevulkan stores the host driver's opaque fd in a D3DKMT object and keeps a
   handle to it in the process handle table. (The NT handle that
   `vkGetMemoryWin32HandleKHR` returns is a "shared" wrapper:
   `wine_server_handle_to_fd` answers `OBJECT_TYPE_MISMATCH`.)
2. The helper lists the handles that resolve to fds before and after
   `vkAllocateMemory`. The single new one is the D3DKMT object, and
   `wine_server_handle_to_fd` gives its fd in the helper process.
3. The Linux side started the helper, so it is the helper's ancestor. It takes
   the fd with `pidfd_getfd` (Yama `ptrace_scope` 1 allows ancestors) and
   imports it as `OPAQUE_FD` with the same image parameters.

`refrakt-lw-share-probe`: 256x256 RGBA8 read back with 0 of 65,536 pixels
wrong.

Timeline semaphores can't be shared this way: Wine's D3DKMT sync objects hand
out no fd. So the per-frame sync runs on the CPU (fence waits plus two FIFOs).

### Protocol and cost per frame

`effects/framewarp/include/lw_protocol.h` defines the shared state and the
messages:
- `LwControl` is a file in `$XDG_RUNTIME_DIR`, mapped by both sides. It holds
  the slot fds, sizes and formats, the cameras, and the status.
- The FIFOs `req` and `done` carry `LwMsg` (kReady, kWarp, kDone, kQuit).

The helper is started with `--serve CTRL REQ DONE W H`. It exports the
HUD-less, depth, output, UI and backbuffer slots, then answers each kWarp:
1. turns the cameras into the 128-byte matrix buffer;
2. runs the NGX evaluate;
3. waits for its fence;
4. sends kDone.

`refrakt-lw-bench` runs the Linux half without a game. It uses a GMod replay
frame at 1080p and 300 frames on a GPU shared with training (about 50 %
busy). Times are milliseconds on the CPU clock:

| HUD | sync | copy-in | hop (helper CPU / NGX GPU) | copy-out | added total | mouse sample -> output ready |
|---|---|---|---|---|---|---|
| off | FIFO | 0.145 | 0.363 (0.335 / 0.171) | 0.157 | **0.74** (p95 3.7) | **0.55** (p95 2.7) |
| on | FIFO | 0.233 | 0.388 (0.359 / 0.193) | 0.169 | **0.88** (p95 3.2) | **0.58** (p95 2.7) |
| on | spin | 0.222 | 0.399 (0.373 / 0.193) | 0.175 | 0.88 (p95 3.6) | 0.61 (p95 2.5) |

How to read it:
- The FIFO hand-over costs about 0.03 ms (hop minus helper CPU). Spinning on
  the control block gains nothing, so FIFO is the default.
- The p95/max tails come from the shared GPU (training), not from the
  hand-over.
- Compared with warp off, every frame reaches present about 0.8 ms later.
- In return, camera rotation shows the input from about 0.6 ms before the
  present instead of input from before the game's simulation (a whole frame
  or more).
- The real mouse-to-scanout number needs the latency bench in a game with
  the layer integration (not done).

### Layer integration (designed, not built)

The hop can't happen inside an effect's `record()`. The chain is one command
buffer, and the hop needs a CPU wait. The design is a present-path split in
`layer/src/swapchain.cpp`, the same shape as the same-frame NVOF split already
there:
1. The main submit runs the chain as now. It then copies the pre-UI frame,
   depth (engine depth -> R32F; any affine inverse depth with
   `DepthInverted`), the HUD colour + alpha and the final frame into the
   shared slots, and signals a fence instead of `done`.
2. The layer samples the mouse. late_warp's evdev reader and calibration give
   degrees per count and the input-to-frame latency. The rotation since the
   frame's input becomes the target camera: rendered camera = identity view,
   target = yaw/pitch, projection from the engine FOV (Source: 75 horizontal
   at 4:3). Pure rotation needs no absolute engine camera.
3. Write kWarp, read kDone (about 0.4 ms).
4. A tail submit copies the warped output into the swapchain image and signals
   `done`. Present follows.

Other parts:
- **Helper lifecycle.** The layer starts the helper itself, so it is the
  helper's ancestor for `pidfd_getfd`. It uses its own prefix under
  `~/.local/share/refrakt/framewarp/prefix` and the Wine set up as above. A
  resize means a new helper. It fails open: any error, and frames pass
  unwarped.
- **Viewmodel.** For the Source viewmodel, mark the draws after the viewmodel
  depth-range change into a no-warp mask. The engine profile already sees
  those draws.
- **Under Proton/pressure-vessel**, the layer runs inside the container. The
  helper's Wine must be reachable from there (Proton's own `files/bin/wine`
  is).

### Rules

Only the helper's source is in the repo (MIT-0). It is built against the
public NGX SDK headers that meson fetches (never committed), with the xwin
sysroot the user accepted. No NVIDIA or Microsoft binary is committed.
`nvngx_latewarp.dll` stays bring-your-own (`refrakt nvidia-files get
latewarp`).

## Next steps

(a) **Launcher glue**: written (above). Still to do:
- unit tests next to `tests/test_refrakt_games.py`;
- a panel button;
- have `refrakt play` set `WINEDLLOVERRIDES=dxgi=n,b` by itself when a
  manifest for that game is on, so Steam launch options need no change;
- optionally re-check the restore record after game updates (`status`
  already reports missing files).

(b) **Mouse input.** xdotool did reach raw input. The pans failed because the
game was still in the main menu.
- In a real session the path is libinput, then the compositor, then
  Xwayland's relative-pointer raw events, then Wine `WM_INPUT`. That is the
  path every Proton game is played with, so the add-on's `GetRawInputData`
  hook sees real mouse counts. `refrakt play` without gamescope changes
  nothing here.
- Under gamescope, gamescope forwards relative motion into its own Xwayland.
  The same XI2 raw path then reaches Wine. Check it once with the add-on's
  counters: "a count turns the camera … degrees" should go from "not known
  yet" to "measured" within seconds of moving the mouse.
- Remaining hidden-test work is only the menu flow: LOAD GAME, then pick the
  save row explicitly.

(c) **Unreal Engine** (design, unchanged):
- Streamline route: UE loads `sl.interposer.dll` with `LoadLibrary` and
  `GetProcAddress`, not through the exe's imports. Hook `GetProcAddress` for
  that module.
- Depth from the DLSS-G tag at its evaluate, or at present, because UE's DLSS
  SR calls NGX directly. Palworld has `sl.dlss_g` but no `sl.dlss`.
- HUD-less frame: from the DLSS-G tag, or a copy taken before the first
  Slate/UMG draw.
- Mouse scale from the add-on's camera-measuring fallback.
- Prototype in Palworld (single-player, blockcheck ALLOWED). Launching it
  outside Steam can make its mod manager disable installed mods.

(d) **DLSS Frame Generation (dlssg) in games without FG, through the same NGX
route.** Run 7 shows a ReShade add-on can init NGX with its own app id and
create a feature on the game's D3D12 device under vkd3d-proton. FG needs
more than Latewarp:
- motion vectors (Latewarp needs none);
- camera matrices and jitter every frame;
- a HUD-less colour;
- extra presents: the generated frame has to be presented between the game's
  frames (swapchain/present pacing);
- Reflex markers for pacing.
For games with Streamline (any DLSS-SR title), the tags are already there.
For others, motion vectors have to be synthesised from depth plus camera,
the way refrakt's own reprojection already does. Next step: an NGX
`dlssg` create test from the fork, the same way as run 7, in a DLSS-SR game
without FG.

## Rules kept

Anti-cheat blocklist authoritative (anti-cheat games are never run). Hidden display, muted, refrakt layer off, only our PIDs killed, saves
backed up and verified restored, nothing vendored in any repo.

## Unified helper (2026-12-14)

`refrakt-ngx-helper.exe` (docs/ngx-helper.md) contains every lw_helper mode
unchanged and also builds as `refrakt-lw-helper.exe`; `lw_protocol.h` v1 stays
the Frame Warp protocol. Convergence plan (switch framewarp to the `ngx-pfx`
prefix, one process for both features, one channel family) is in
docs/ngx-helper.md.
