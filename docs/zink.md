<!-- SPDX-License-Identifier: MIT-0 -->
# OpenGL games in injector mode: Mesa Zink

The refrakt layer is a Vulkan layer, so in injector mode it can't see OpenGL games. Mesa's
**Zink** driver implements OpenGL on top of Vulkan. When a GL game runs on Zink, its frames,
depth buffers and presents are Vulkan calls that pass through the refrakt layer, so engine
depth works in GL games too. Zink is MIT-licensed. refrakt only uses the system's Mesa; it
doesn't ship or vendor Zink.

## Recipe (NVIDIA proprietary driver, tested on 620.85.02 + Mesa 26.3.1)

```sh
__GLX_VENDOR_LIBRARY_NAME=mesa \
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json:/usr/share/glvnd/egl_vendor.d/10_nvidia.json \
MESA_LOADER_DRIVER_OVERRIDE=zink  <game>
```

- **GLX** (X11 and XWayland: SDL2, GLFW/LWJGL, most games): `__GLX_VENDOR_LIBRARY_NAME=mesa`
  plus `MESA_LOADER_DRIVER_OVERRIDE=zink` is enough. The renderer string is
  `zink Vulkan 1.4(NVIDIA GeForce RTX 5060 Ti (NVIDIA_PROPRIETARY))`.
- **EGL**: glvnd tries the EGL vendors in file-name order (`10_nvidia` before `50_mesa`), so
  `__EGL_VENDOR_LIBRARY_FILENAMES` must list Mesa first. NVIDIA must still be listed second.
  With Mesa alone, Zink on native Wayland EGL (no `DISPLAY`) failed with
  `vkCreateInstance failed (VK_ERROR_INCOMPATIBLE_DRIVER)`, and the loader logged
  "Could not get 'vkCreateInstance' via 'vk_icdGetInstanceProcAddr' for ICD libGLX_nvidia.so.0".
  NVIDIA's Vulkan ICD seems to need its EGL library loaded in the process. EGL on X11 and
  surfaceless EGL worked either way.
- `GALLIUM_DRIVER` is not needed. `LIBGL_KOPPER_DRI2` changed nothing.
- **Silent fallback**: when Zink can't start, Mesa falls back to **llvmpipe** (CPU rendering)
  without an error exit. So the launcher checks the renderer string, not the exit status.
- **What the system has**: `/usr/lib/dri/zink_dri.so` (package `mesa`) and
  `/usr/lib32/dri/zink_dri.so` (32-bit, not owned by any pacman package on this machine).
  Nothing had to be installed. `glmark2` isn't installed; `glxgears`, `es2gears_x11`,
  `glxinfo` and `eglinfo` are.

## Launcher (`refrakt inject`, `refrakt run --no-gamescope`, `refrakt play`)

Each game can set `[game.<id>] gl_backend = auto | native | zink` in `games.ini`. Set it with
`refrakt games set <id> --gl-backend zink` (and `--mode inject`), or for one run with
`--gl-backend` on `inject`, `run --no-gamescope` and `play`. `REFRAKT_GL_BACKEND` overrides it
for a session. Order of precedence: option > env > games.ini > `auto`.

- **auto** (default) picks Zink only for games verified on Zink (`ZINK_VERIFIED` in
  `cli/refrakt.py`: `java` / `prismlauncher` (Minecraft), `glxgears`). These are matched
  against the profile id and the program names in the command. For any other game,
  `gl_backend = zink` acts as the per-game allowlist. An OpenGL game that isn't verified runs
  native, with a one-line hint about how to try Zink.
- **Clean fallback** to the native NVIDIA OpenGL driver happens when:
  - Mesa has no `zink_dri.so`;
  - the preflight check fails (an EGL surfaceless context with the Zink environment, run in a
    subprocess, must report a `zink` renderer: llvmpipe or an error counts as failure); or
  - the game binary is **32-bit**: the refrakt layer is 64-bit only, so Zink would not help.

  The check result is cached in `~/.cache/refrakt/zink-check.json`, keyed on the `zink_dri.so`
  file, the Vulkan ICD JSONs and the NVIDIA driver version. The first check takes about 0.8 s.
- **Native when the layer has nothing to do**: under `auto`, a verified game runs on the native
  OpenGL driver when refrakt is disabled (`general.enabled = false`) or the chain is empty (the
  game's `profiles/<id>.ini` chain wins over `refrakt.ini`'s, as in the layer). Zink costs frame
  time and only pays off when the layer has effects to run. Effects switched on later in that
  run won't apply, so the launcher prints a note. `gl_backend = zink` (or `--gl-backend zink`)
  always keeps Zink, and `inject --record` needs the layer, so it keeps Zink too.
- **A newer Mesa for Zink games only**: `refrakt config set zink.mesa_dir <dir>` (or
  `REFRAKT_ZINK_MESA=<dir>`) points the game at the libraries of an extracted Mesa package: it
  gets `LD_LIBRARY_PATH=<dir>` and `LIBGL_DRIVERS_PATH=<dir>/dri`, and the desktop keeps the
  system Mesa. `tools/zink/fetch-mesa-dev.sh [mesa-git]` downloads the package from the
  configured pacman repos (CachyOS has `mesa-git`), checks its signature with `pacman-key`,
  extracts `usr/lib` to `~/.local/share/refrakt/mesa-dev/<version>/` and prints the directory.
  refrakt never downloads Mesa by itself: install.sh / `refrakt setup` ask "Fetch beta Mesa?"
  (default no; `--mesa-beta`, `REFRAKT_MESA_BETA=1`), and a yes runs the script and sets
  `[zink] mesa_dir` (only that key; the rest of refrakt.ini stays as it is). A later no removes
  the key again (the files stay in `mesa-dev/`). This fails open: when the directory lacks
  `libGLX_mesa.so.0`, `libEGL_mesa.so.0` or `dri/zink_dri.so`, or when its Zink doesn't start
  (the same renderer check, cached in `zink-check-custom.json`), the launcher warns and uses the
  system Mesa. Flatpak games never get it, because the path is on the host. See "Performance"
  for why this exists.
- **AMD / Intel: the same Mesa's Vulkan driver** (RADV / ANV). On NVIDIA the private Mesa only
  serves Zink. On AMD / Intel it also carries a newer Vulkan driver, and a yes to the beta Mesa
  question uses it, opt-in, for:
  - games launched through refrakt (`refrakt run`, `play`, `inject`; Overlay mode: the game,
    not gamescope): `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` list the private
    `radeon_icd` / `intel_icd` manifests plus every other system ICD they don't replace (so an
    NVIDIA dGPU next to an Intel iGPU stays visible), and `LD_LIBRARY_PATH` starts with the
    private dir. Flatpak games never get it.
  - refraktd's Vulkan depth backend (newer cooperative-matrix support): a systemd drop-in,
    `~/.config/systemd/user/refraktd.service.d/mesa.conf`, with the same variables.
  `fetch-mesa-dev.sh` writes the manifests, with absolute library paths, into
  `<mesa_dir>/vulkan-icd/`. Before turning it on, `refrakt setup` checks the private driver on
  its own (`vulkaninfo --summary` with only the private ICDs; `refraktd --providers` without
  vulkaninfo; install.sh adds `vulkan-tools`): it must list a real GPU (not llvmpipe). Only
  then it sets `[mesa] vulkan = true` and writes the drop-in. Each launch repeats the check
  (cached per driver file, `~/.cache/refrakt/mesa-vk-check.json`) and falls back to the system
  driver with a warning when it fails. `REFRAKT_MESA_VULKAN=0` turns it off for one launch.
  **Untested on real AMD / Intel hardware** (there is none here): covered by unit tests with a
  mocked GPU (`REFRAKT_GPU_VENDOR=amd`), and on this NVIDIA machine the check correctly rejects
  mesa-git's RADV (`vkEnumeratePhysicalDevices` fails, no AMD GPU).
- `refrakt games list --json`: OpenGL games get `inject_supported: true` only when Zink will
  be used. New fields: `gl_backend` (the setting) and `gl_backend_effective`. `inject_note`
  explains the choice. Overlay (post) mode is unchanged: gamescope sees GL games' frames anyway.
- Wine/Proton games that use OpenGL (a PE importing `opengl32.dll`, or `PROTON_USE_WINED3D=1`)
  go through the host's GLX, so the same environment applies. This is untested (no such game
  here).

## Layer changes for Zink's Vulkan patterns

- **Draw counting**: Zink on NVIDIA records most GL draws as `vkCmdDrawMultiEXT` /
  `vkCmdDrawMultiIndexedEXT` (VK_EXT_multi_draw). Transform-feedback draws use
  `vkCmdDrawIndirectByteCountEXT`. The injector didn't hook these, so every depth image had
  0 draws and none was picked ("no plausible scene depth"). All three are hooked now.
- **Bottom-up FBO depth**: GL keeps row 0 of a framebuffer object at the bottom, and Zink stores
  it as Vulkan row 0. So when a GL game renders its 3D view into an FBO (Minecraft, most modern
  GL engines), the depth is upside down relative to the presented image. The window-system
  framebuffer is drawn with negative viewport heights (Gallium `Y_0_TOP`) and is upright.
  - The injector counts the main pass's draws by viewport-height sign.
  - On Zink (`VkApplicationInfo::pEngineName == "mesa zink"`, logged at instance creation), the
    resolve shader flips the depth when most draws use positive heights (`depthFlipY`,
    `inj_logic.h`).
  - `REFRAKT_INJ_FLIP_Y=0|1` forces it off or on for any game. Log line:
    `injector: main depth is bottom-up, flipped (OpenGL on Zink; main pass draws with viewport
    height +7 / -0)`.
- **Formats**: GL `DEPTH24_STENCIL8` arrives as `X8_D24_UNORM_PACK32` (fmt 125) on NVIDIA.
  The capture already handled it. Zink uses dynamic rendering, which was already tracked.
  GL's default depth range gives standard Z (Minecraft: median z 0.986).
- **Process locale** (affects any app that calls `setlocale`, not only Zink): the JVM sets
  `LC_ALL` from the environment. Under a decimal-comma locale (`pt_BR.UTF-8` here), `strtod`
  stopped at the `.`, so `effects.json` failed to parse ("bad number at offset 218"),
  `[effect.*]` numbers were rejected, and every effect was dropped ("unknown effect
  debug_depth"). All number parsing in core, the layer, motion and fx, and the stats.json number
  output, now use `std::from_chars` / `std::to_chars` (`include/refrakt/cnum.h`). Layer log
  lines formatted with `printf("%f")` still show `0,9858` in such processes; that is only
  cosmetic.

## Results (2026-12-14, RTX 5060 Ti, hidden `kwin_wayland --virtual` + XWayland, muted)

The GPU was shared with a training job at 77-86 % utilisation, so absolute numbers are noisy.

| Test | Native GL | Zink | Zink + layer | Depth |
|---|---|---|---|---|
| glxgears 1280x720 (fps) | 4270-5040 | 728 | 638 (empty chain), 313 (debug_depth) | found, upright (window framebuffer, X8D24) |
| Minecraft 1.21.1 Fabric (Sodium), 1280x720, standing at spawn, mean fps over 55 s (median, min-max) | 587 (560, 423-782) | 196 (183, 147-344) | 212 (202, 145-418), debug_depth | found, flipped upright (FBO, X8D24) |

- glxgears measures fixed per-frame cost, not scaling:
  - native GL: 0.2 ms/frame;
  - Zink: 1.37 ms/frame (Zink's present path through XWayland);
  - layer with an empty chain: +0.2 ms;
  - `debug_depth`: +1.6 ms (copy-in/out, depth resolve and PiP at this tiny frame time).
- Minecraft (fps from an `LD_PRELOAD` counter on `glXSwapBuffers` resolved through `dlsym`, the
  same for all three; MangoHud's GL hook loads into Java but never sees GLFW's swaps):
  - Zink costs about 3.4 ms per frame here: 1.70 ms (native) vs 5.10 ms (Zink). That is
    about a third of native fps in this light, CPU/driver-bound scene. **Superseded** by
    "Performance" below: with a fixed start state and interleaved runs, the cost is about
    0.15 ms. The 3.4 ms came from one run per variant on a busy machine while the world was
    still generating.
  - The refrakt layer adds nothing measurable on top (Zink + layer 4.71 ms, within run-to-run
    noise).
  - GPU time of the depth provider is 0.093 ms and debug_depth 0.012 ms (`stats.json`).
  - An earlier Zink + layer run reported 358 fps (p50 2.71 ms) from `stats.json`, so expect
    ±40 % between runs on this shared GPU.
- Screenshots (debug_depth picture-in-picture), not in git: glxgears
  `0000_f600/processed.png`, Minecraft `0000_world2/processed.png` under the agent's scratch
  `zink/dump/`. Minecraft's hand and clouds aren't in the main depth (the hand is drawn after
  a depth clear, the clouds without depth writes); that is expected.

How Minecraft was tested:
- Prism Launcher requires a Microsoft account to launch, even with `-o`, and input from
  `xdotool` doesn't reach a hidden XWayland. So the test launches the instance's JVM directly
  from Prism's metadata (offline user, `--quickPlaySingleplayer`).
- It runs on a scratch copy of "Fabulously Optimized" with sound at 0. The user's instances and
  `accounts.json` were not touched.
- The world is a new one: the scratch copy got a minimal old-format `level.dat` (seed 12345,
  creative), which Minecraft upgrades and generates on first load.

## Performance (2026-12-14, zink-perf agent)

Goal: Zink should run as fast as the native NVIDIA OpenGL driver. Setup: Minecraft 1.21.1 Fabric
(Sodium) at 1280x720, the scratch instance and world from "Results", hidden `kwin_wayland
--virtual`, muted, under the game lock. Mesa 26.3.1, NVIDIA 620.85.02, RTX 5060 Ti.

How it was measured:
- **Same start state every run.** The world folder is restored from a snapshot before each
  launch, so the time of day, the weather and the player position are the same. The world is
  fully generated. The earlier runs continued the saved world, which changed between runs.
- **Interleaved runs.** Each round runs every variant once and rotates the order per round.
  Each run lasts 100 s, and frames are counted from 40 to 85 s (`glXSwapBuffers` counter).
- **Shared machine.** The game runs at `nice 19` (project rule), while a training job (GPU
  10-60 % SM, about 1.3 cores at nice -4) and other agents' jobs (machine CPU 35-95 %) ran at
  the same time. Raw frame times varied ±40 % for the same variant. So, per run, the other
  processes' GPU SM % (`nvidia-smi pmon`) and the machine CPU % (`/proc/stat`) were logged.
  Frame time was fitted as variant + a·GPU load + b·CPU load (least squares, shared slopes),
  and is reported at the median load. Residual sd 0.08 ms (round 3) and 0.17 ms (round 2, GPU
  load only), so differences under about 0.1 ms are noise.

| Variant (Mesa 26.3.1 unless noted) | Round 2 (3 runs each), ms | Round 3 (3-4 runs each), ms | vs native |
|---|---|---|---|
| Native NVIDIA GL | 0.57 (1768 fps) | 0.61 (1630 fps) | — |
| Zink, launcher default | 0.71 (1408 fps) | 0.77 (1299 fps) | +0.14-0.16 ms (−20 % fps) |
| Zink + `ZINK_DESCRIPTORS=lazy` | 0.65 | | noise |
| Zink + `ZINK_DEBUG=noreorder` | 0.70 | | noise |
| Zink + `mesa_glthread=false` | 0.68 | | noise |
| Zink, implicit Vulkan layers off (`DLSSNR_DISABLE=1 NODEVICE_SELECT=1`) | 0.76 | | noise |
| Zink + refrakt layer (empty chain, depth capture on) | 0.98 | 0.72 | +0-0.25 ms, noisy |
| **Zink on Mesa 27.0.0-devel** (`mesa-git` 7866a3d4e5, CachyOS) | **0.50 (1999 fps)** | **0.53 (1890 fps)** | **−0.07 ms (+13-16 % fps)** |
| Mesa 27-devel + refrakt layer (empty chain) | 0.59 | 0.51 | about native |

Round 1 (before the world snapshot; 3 runs each, raw means): native 1619 fps, Zink 1065,
`mesa_glthread=true` 1334, `ZINK_DESCRIPTORS=db` 1017, `lazy` 1435, Zink + layer 1402,
Mesa 27-devel 1938. That round also tested `ZINK_DESCRIPTORS=db` and `mesa_glthread=true`;
neither stood out of the noise.

What this shows:
- **The gap is about 0.15 ms per frame, not 3.4 ms.** The 3.4 ms figure ("Results") came from
  single runs on a busy GPU while the world was still generating. Zink on Mesa 26.3.1 gives
  about 80 % of native fps in this CPU-bound scene (1300-1400 vs 1630-1770 fps).
- **No environment variable helps on Mesa 26.3.1.** None of the variants moved the frame time
  by more than the noise, so the launcher sets no tuning variables. Notes on each:
  - **glthread is already on.** Zink enables it by default: the profile shows Mesa's `gl0`
    glthread worker without `mesa_glthread` set. So `mesa_glthread=true` changes nothing.
    `mesa_glthread=false` was not slower here either.
  - **Descriptor mode.** `db` (descriptor buffer) and `lazy` were within the noise of `auto`.
  - **`ZINK_DEBUG` flags.** `noreorder` (no command reordering) was within the noise. The
    other flags (`norp`, `nobgc`, `noshobj`, ...) are debug switches without a performance
    rationale on this driver and were not tried.
  - **Implicit Vulkan layers.** Every Vulkan app loads them, and native GL doesn't. Here that is
    `VK_LAYER_NV_dlssnr` (dlss5all, always on, "inert unless armed") and
    `VK_LAYER_MESA_device_select`. Turning both off made no difference: dlssnr showed up in 1
    thread stack across all 40 profile snapshots.
  - **vblank / present mode.** Minecraft has VSync off, so it requests swap interval 0, and Zink
    presents immediately. `vblank_mode=0` is only needed for apps that force VSync. The
    launcher doesn't set it, because it would override the player's VSync choice. Under
    gamescope (overlay mode) Zink is never used: gamescope sees the GL frames directly.
  - **EGL vendor order vs GLX.** Minecraft (GLFW on X11/XWayland) uses GLX. The process doesn't
    load `libEGL` at all (checked in `/proc/<pid>/maps`), so the EGL vendor list costs nothing.
    `libGLX_nvidia` and `libnvidia-glcore` are loaded anyway, by the NVIDIA Vulkan ICD.
- **Mesa 27.0.0-devel (CachyOS `mesa-git`) closes the gap, and is a little faster than
  native** in both rounds: 0.50-0.53 ms vs native 0.57-0.61 ms. The profile shows the same
  thread layout (render thread, `gl0` glthread, `gdrv0` threaded context, `zfq0` flush queue),
  but the render thread's CPU use drops from 78 % (26.3.1) to 50 % of a core. Most of what
  Zink 26.3.1 spends is CPU time on the app side. The package was only extracted into the
  agent's scratch folder and loaded with `LD_LIBRARY_PATH` / `LIBGL_DRIVERS_PATH`, not
  installed. Its renderer string was `Mesa 27.0.0-devel (git-7866a3d4e5)` (Minecraft log).
  A debug_depth run on it looked right: the picture matched native, and the layer found the
  main depth (X8D24, bottom-up FBO), flipped it upright and lined it up with the picture
  (dump `zp/dump27/0000_f40000/processed.png` in the agent's scratch folder, not in git). To
  use it for Zink games only, see "A newer Mesa for Zink games only" under "Launcher".
- **The refrakt layer's own cost is small.** The draw hooks (`vkCmdDrawMultiEXT` and the rest)
  cost two thread-local cached lookups and a few adds per call. Zink records few Vulkan draw
  calls per frame for Minecraft, because Sodium's draws become multi-draws (the layer logged 7
  draws in the main pass). So counting costs far below 0.01 ms. Most of what the layer costs in injector mode is the per-frame depth copy.
  It runs even with an empty chain, and costs about +0.0-0.1 ms on Mesa 27 and up to
  +0.25 ms (noisy) on 26.3.1. The launcher now avoids it: with an empty chain, `auto` runs
  native GL.
- **Profile** (eu-stack, 40 snapshots plus per-thread CPU over 15 s, without symbols for
  `libgallium` / `libnvidia-glcore`):
  - Native: the render thread uses 81 % of a core, about 35 % of its samples in
    `libnvidia-glcore` and 29 % waiting in `glXSwapBuffers` (`drmSyncobjTimelineWait`). The
    whole process uses 113 %.
  - Zink 26.3.1: the render thread uses 78 %, plus `gl0` 22 %, `zfq0` 21 % and `gdrv0` 14 %
    (process 181 %). Over 40 % of the render thread's samples are a futex wait inside
    `glXSwapBuffers`, where the app thread waits for the glthread / threaded-context / flush
    pipeline at the swap.
  - So Zink 26.3.1 spends more total CPU per frame than native, spread over four threads. On a
    machine with free cores that hides well. Here the game ran at nice 19 next to a CPU-heavy
    job, and the extra threads competed for CPU, which also explains why Zink was more
    sensitive to load than native.
- **GPU contention:** sharing the GPU with training costs Zink more than native (fitted GPU
  slope 0.9-1.5 ms per 100 % of other SM load, while the native runs barely moved). Zink submits
  and waits for fences on the Vulkan queue at every swap, so it pays the time-slice wait every
  frame. Always interleave Zink A/B runs when the GPU is shared.

What is left, and what would close it:
- On the system Mesa 26.3.1 the gap is about 0.15 ms/frame (−20 % fps in a 1600 fps scene;
  negligible at 60-240 fps, where a frame takes 4-16 ms). No environment variable closes it.
- The newer Mesa closes it today. Answer yes to the installer's beta Mesa question (or
  `refrakt setup --mesa-beta`; by hand: `tools/zink/fetch-mesa-dev.sh` with `zink.mesa_dir`), or
  wait for the Mesa 27 release to reach the system package. Installing `mesa-git` system-wide
  would also replace the desktop's `libgbm` / EGL. That wasn't done and needs the user's go.
- With effects off, the launcher no longer pays anything: `auto` runs native GL.
- Not done: a symbol-level profile (needs `perf` or debug symbols for this Mesa build), a
  quiet-machine run, and other GL games (only Minecraft and glxgears are verified).

### Not tested / breakages / limits

- **32-bit native GL games don't work in injector mode** (with or without Zink): the layer
  is 64-bit only. That covers `hl2_linux` (Half-Life 2 and episodes), Left 4 Dead 2, Synergy,
  Sven Co-op and POSTAL 2. A 32-bit layer build (i686 manifest) would be needed.
- **Steam native Source games**: TF2 (`tf_linux64`) and Counter-Strike: Source
  (`cstrike_linux64`) are 64-bit and ship both ToGL (OpenGL) and DXVK-native. They render
  through ToGL unless `-vulkan` is passed. `source_engine_api()` reports `vulkan` whenever
  `libdxvk_d3d9.so` exists, which is only true with `-vulkan`. These games were not run here:
  they need the Steam client, which wasn't running, and starting it was out of scope. The
  advice for them stays `-vulkan` (native Vulkan, no Zink needed).
- **Steam Linux Runtime (pressure-vessel) containers**: untested. The GLX vendor name works by
  name. The EGL vendor JSON paths given are host paths, and pressure-vessel may replace
  `__EGL_VENDOR_LIBRARY_FILENAMES` with its own list.
- Prism Launcher's own Qt UI inherits the Zink environment when started through `refrakt
  play`; it worked, since Qt widgets don't use GL there.
- Zink is not the NVIDIA GL driver. Expect lower fps in CPU-bound GL games and occasional
  rendering differences. Sodium applied its usual NVIDIA workarounds under Zink as well.
- `engine_jitter` and the engine camera search are untested on Zink. Under a flipped FBO the
  jitter's y sign would be inverted.
- `glmark2` isn't installed (not installed, as instructed).
