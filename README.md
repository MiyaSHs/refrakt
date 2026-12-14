# refrakt

A Linux-first, graphics-API-independent post-processor in the spirit of ReShade.

refrakt is a Vulkan layer with two ways of running. In **Overlay (post) mode**
it runs inside a nested [gamescope](https://github.com/ValveSoftware/gamescope)
and processes gamescope's final composited frame, so the game itself is never
touched: it works the same for native Vulkan, OpenGL, DXVK/VKD3D under Proton
and Flatpak apps. In **Inject mode** it runs inside the game's own Vulkan
process (single-player games that pass the anti-cheat blocklist) and gets the
engine's real depth and more.

> **Status: alpha.** refrakt runs real games in both modes on the reference
> machine (Arch Linux, KDE Plasma Wayland, NVIDIA RTX 50 series), with a
> desktop panel, presets and a self-trained depth model. Other GPUs, drivers
> and compositors are largely untested. Expect rough edges. See
> [docs/roadmap.md](docs/roadmap.md) for what is open.

## Install (Arch)

Arch Linux and derivatives (CachyOS, EndeavourOS, Manjaro):

```sh
curl -fsSL https://raw.githubusercontent.com/MiyaSHs/refrakt/main/install.sh | bash
```

or from a clone: `./install.sh`. It checks the distro, GPU/driver, Vulkan and
kernel, then asks a few questions up front (before the long downloads) and
prints the plan:

| Question | Flag (`--no-…` for no) | Environment | Default |
|---|---|---|---|
| Fetch beta Mesa (faster OpenGL games through Zink; on AMD/Intel also the newer RADV/ANV Vulkan driver for games launched through refrakt and for refraktd; private copy, your desktop's Mesa is untouched) | `--mesa-beta` | `REFRAKT_MESA_BETA` | no |
| AI depth: the TensorRT runtime (~3.5 GB, NVIDIA) or the Vulkan backend (AMD/Intel, experimental), and the `refraktd` daemon | `--ai-depth` | `REFRAKT_AI_DEPTH` | yes |
| NVIDIA only: look for DLSS / DLSS 5 / Frame Warp files in your games and `~/Downloads` and keep a copy (`refrakt nvidia-files`) | `--nvidia-files` | `REFRAKT_NVIDIA_FILES` | yes |
| Third-party ReShade shader packs (CRCGI, curated prod80 / Insane / brussell / FXShaders, fetched from their authors) | `--shader-packs` | `REFRAKT_SHADER_PACKS` | no (yes when installed) |
| Starting look (first install): None, Natural, Bodycam, Cinematic, Performance | `--look NAME` | `REFRAKT_LOOK` | Natural |
| Build the patched gamescope | `--gamescope` | `REFRAKT_BUILD_GAMESCOPE` | yes |
| KDE Plasma: Home opens the panel | `--home-key` | `REFRAKT_HOME_KEY` | yes |

Only what applies is asked. Enter takes the default; it reads from the
terminal, so `curl … | bash` works, and without a terminal (or with `--yes`)
the defaults are used, so `--yes` plus flags or variables is an unattended
install. `--dry-run` prints the plan and changes nothing. Then it installs
the missing build and runtime packages with `sudo pacman` after one prompt
listing them, clones into `~/.local/src/refrakt`, builds, runs
`refrakt install` and carries out your answers. Re-running it updates;
`--uninstall [--purge]` removes it; `--help` for the rest (`--no-trt`,
`--no-model`, `--no-deps`, ...). Your `~/.config/refrakt/refrakt.ini` is only
changed where you said so (beta Mesa, the starting look on a first install).
Then add `refrakt run -- %command%` to a Steam game's launch options and press
Home for the panel. `refrakt setup` asks the same questions again at any time
(same flags and variables).

A `refrakt-git` package (system-wide, `/usr`) is in
[packaging/arch/PKGBUILD](packaging/arch/PKGBUILD); after installing it, run
`refrakt setup` for the same questions. Other distros: see Build
and Install (user-local) below.

## Modes

| Mode | Where the layer runs | Depth | Use it for |
|------|----------------------|-------|------------|
| **Overlay** (post, default) | inside refrakt's patched nested gamescope; the effect chain runs in gamescope's own composite (soft-fork hook) | AI depth from refraktd | any game, including ones refrakt must not inject into |
| **Inject** | inside the game process (Vulkan, DXVK/VKD3D under Proton, OpenGL through Mesa Zink) | the engine's real depth (AI depth only as a labelled fallback) | single-player games that pass the blocklist |

The same layer code runs in both modes; the mode comes from the environment,
the per-game setting or the panel. In Overlay mode the game process never
inherits the layer's environment (refrakt launches it with a clean one).

## Features

- **Effect chain** grouped into fixed stages (analysis → scene → neural →
  temporal/upscale → final look) with a tested, deterministic auto order
  ([docs/architecture.md](docs/architecture.md)).
- **Effects**: sharpen (CAS-style, silhouette-guarded), clarity, colour grade,
  tonemap, LUT, bloom, vignette, film grain, chromatic aberration, lens
  distortion, depth of field, depth fog, SSAO, GTAO (XeGTAO-based), SSGI,
  **SSR** (AMD FidelityFX SSSR + denoiser), TAA / stabiliser, FSR2-style
  accumulation, mouse late-warp, A/B split view and debug views
  (depth, motion, HUD mask, confidence, depth alignment).
- **ReShade `.fx` support** via the BSD-3 ReShade effect compiler: most
  permissive shader packs compile, ReShade presets import, a curated pack list
  can be fetched (opt-in "from author" tier for packs that can't be
  redistributed). See [docs/fx.md](docs/fx.md).
- **Presets**: None, Natural, Bodycam, Cinematic, Performance (refrakt's own
  effects only, same look in post and injector mode). Heavy parts (SSGI,
  DLSS 5) are per-preset options, asked once in the panel or set with
  `--with` / `--without`.
- **Depth**: refraktd runs refrakt's own depth model (trained on real engine
  depth and synthetic renders; ONNX Runtime CUDA/TensorRT, a few ms per frame),
  with temporal filtering, edge snapping to colour edges, an uncertainty map
  that depth effects respect, and adaptive model rate. In Inject mode the
  engine's own depth is used. See [docs/depth-effects.md](docs/depth-effects.md)
  and [docs/depth-results.md](docs/depth-results.md).
- **Motion**: `VK_NV_optical_flow` with a compute fallback, shared with
  temporal effects and third-party `.fx` that read motion vectors.
- **HUD mask** (pixel-exact, feathered) so depth effects, sharpen and clarity
  leave the HUD alone; in Inject mode an optional pre-UI colour grab.
- **Upscaling in Overlay mode**: SGSR as the default gamescope upscale filter
  ([docs/upscale.md](docs/upscale.md)).
- **Latency**: `low_latency = auto` (NVIDIA low-latency sleep plus a present
  gate) by default in Inject mode, opt-in FPS limiter, Smooth Motion toggle,
  gamescope frame-lead patch, forced fullscreen and direct scan-out when no
  effects run ([docs/latency-results.md](docs/latency-results.md)). refrakt
  never caps a game's frame rate unless you ask it to.
- **OpenGL games in Inject mode** through Mesa Zink ([docs/zink.md](docs/zink.md)).
- **Game library and hints**: Steam, Lutris, Heroic, Flatpak and custom games
  with a remembered mode/preset per game (`refrakt games`, `refrakt play`), and
  per-game effect hints (e.g. "this game already has SSR").
- **Panel** (`refrakt-panel`, Qt Quick, bound to the Home key): Play / Look /
  Settings, presets, effect list with costs and inline settings, auto or
  manual order, latency options in plain language.
- **Optional add-ons** (bring-your-own vendor files, never shipped): DLSS DLAA
  experiment, a DLSS5-style neural effect through an external helper, and
  Reflex 2 Frame Warp for single-player Proton games
  ([docs/framewarp.md](docs/framewarp.md)).
- **Training tooling** (`ml/`): data recorder in the layer, dataset builder,
  training and evaluation for the depth model ([ml/README.md](ml/README.md)).
  Datasets and weights made from third-party games or assets are not
  distributed.

**Frame rate policy:** refrakt never caps a game's frame rate by default. The
FPS limiter is strictly opt-in. Games can stay uncapped or at their own maximum
setting; in Overlay mode refrakt only works on gamescope's output frames.

## Safety and fair-play notes

- **Roblox:** Roblox's Terms of Use forbid custom shaders / client
  modifications, even ones that only post-process the screen and are not
  detectable. Using refrakt with Roblox is at your own risk and may violate the
  ToS. refrakt never injects into the Roblox (Sober) process in post mode, but
  that does not make it permitted.
- **TF2 / Source games:** fine offline and on servers that allow it.
- **VAC / anti-cheat:** Overlay mode does not load anything into the game
  process. Inject mode does, so it is **for single-player games only**: never
  use it in VAC-secured or other anti-cheat protected online games. refrakt
  refuses games on its built-in blocklist (anti-cheat games, detected
  anti-cheat files) in the launcher and in the layer itself, with no override.
- Vendor binaries (NVIDIA/AMD/Intel DLLs/`.so`) are never shipped; they are
  bring-your-own or provided by the driver. `refrakt nvidia-files` finds the
  NVIDIA runtime files that your installed games ship and copies them locally
  (docs/nvidia-files.md).

## Build

Requirements: meson (≥ 1.1), ninja, a C++20 compiler (GCC or Clang), Vulkan
headers, and `glslangValidator` or `glslc` (shaders are compiled to SPIR-V at
build time; no `.spv` files are committed).

```sh
meson setup build
ninja -C build
meson test -C build
```

Every component is an `auto` meson feature (`-Dlayer=`, `-Dcore=`, `-Deffects=`,
`-Dtemporal=`, `-Dmotion=`, `-Danalysis=`, `-Ddepth=`, `-Dfx=`, `-Dlatency=`,
`-Ddepthd=`, `-Dgui=`, `-Dcli=`, `-Dml=`): if its prerequisites are missing it
is skipped and the rest still builds. The summary at the end of `meson setup`
shows what will be built. Optional extras: Qt6 Widgets (+ layer-shell-qt) for
`refrakt-panel`, libpng for `refraktd --bench`, xcb for the latency bench app,
`-Dml_python=~/.cache/refrakt/ml-venv/bin/python` to run the `ml/` tests.

The layer (`libVkLayer_refrakt.so`) statically contains core, the latency
module, all effects (shader, C++, temporal, ReShade `.fx`) and all providers
(motion, analysis, depth client).

## Install from a build (user-local)

```sh
python3 cli/refrakt.py install --build-dir build
refrakt uninstall                        # removes exactly what install wrote
```

`refrakt install` copies, from the build dir, into your home only:

| What | Where |
|------|-------|
| `refrakt` CLI, `refrakt-panel`, `refraktd`, `refrakt-fetch-model` | `~/.local/bin/` |
| `libVkLayer_refrakt.so` (+ latency bench app) | `~/.local/lib/refrakt/` |
| implicit layer manifest (enabled only with `REFRAKT=1`) | `~/.local/share/vulkan/implicit_layer.d/refrakt.json` |
| effect SPIR-V + `effects.json` | `~/.local/share/refrakt/effects/` |
| `refraktd.service` (systemd user unit) | `~/.config/systemd/user/` |
| default config (only if none exists) | `~/.config/refrakt/refrakt.ini` |
| fish / zsh completions, `refrakt-panel.desktop`, KDE Home shortcut | `~/.local/share/...` |

For packagers, `meson install` installs the same pieces under the prefix.

Depth needs a model: run `refrakt-fetch-model` (Depth Anything V2 Small,
Apache-2.0, into `~/.local/share/refrakt/models`), then
`systemctl --user enable --now refraktd`.

## Usage

```sh
refrakt play -- %command%                # Steam launch option: the game's remembered mode/preset
refrakt run -- %command%                 # Overlay mode: game in nested gamescope + refrakt
refrakt inject -- %command%              # Inject mode (single-player, blocklist-checked)
refrakt games list                       # detected games; per-game mode/preset
refrakt run --fps 141 --low-latency nv_sleep -- ./game
refrakt run --smooth-motion -- flatpak run org.vinegarhq.Sober
refrakt on | off                         # master switch (config, hot reloaded)
refrakt effects                          # list available effects
refrakt config set general.chain sharpen,vignette
refrakt order auto [--write]             # stage-based auto order
refrakt status                           # live fps / frame-time / GPU ms per effect
refrakt-panel                            # quick settings (bound to the Home key)
```

The config lives in `~/.config/refrakt/refrakt.ini` and is reloaded within a
second of any change. Custom ReShade `.fx` files go into
`~/.local/share/refrakt/shaders/` and show up as `fx:<file>:<technique>`.

Sober allows a single instance: `refrakt run` waits up to 15 s for a running
`org.vinegarhq.Sober` (see `flatpak ps`) to exit and otherwise refuses to start
a second one, which would abort or crash with SIGSEGV in Sober's loader.

gamescope prints `No CAP_SYS_NICE, falling back to regular-priority compute`
unless its binary has that capability. `refrakt gamescope setcap` runs
`sudo setcap cap_sys_nice=eip` on refrakt's patched gamescope
(`~/.local/lib/refrakt/gamescope/bin/gamescope`) after asking; `--remove`
undoes it, `-n` only prints the command. refrakt never does this on its own.
Caveat: a binary with file capabilities runs in secure mode, and the Vulkan
loader then ignores `HOME`, `XDG_DATA_HOME` and `VK_ADD_IMPLICIT_LAYER_PATH`,
so a refrakt layer installed under `~/.local/share/vulkan` is **not loaded**
into that gamescope (`refrakt run` warns about this). `LD_PRELOAD`-based overlays
stop working too. `refrakt gamescope update` installs a new binary, which drops
the capability.

Development without installing: `refrakt run` finds `build/layer/VkLayer_refrakt_dev.json`
and sets `VK_ADD_IMPLICIT_LAYER_PATH` itself; `REFRAKT_EFFECTS_DIR=build/shaders/effects`
points the layer at the freshly built shaders. Tests that load the layer should go through
`tools/layer-test-env.sh [-c INI] [-m post|injector] -- CMD`: build-tree layer, scratch
`XDG_DATA_HOME` / config / log, so an installed refrakt never shadows the build and the user's
files stay untouched (meson test `layer_load_order` checks this with vulkaninfo).

## Licence

All refrakt code is [MIT-0](LICENSE). Third-party code lives in
`third_party/` directories with its own licence and is listed in
[THIRD_PARTY.md](THIRD_PARTY.md). GPL/AGPL code is not accepted.
