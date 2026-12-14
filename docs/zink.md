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
    about a third of native fps in this light, CPU/driver-bound scene.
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
