# refrakt architecture

Status: design for milestone 1 (M1). Items marked *later* must not be built
yet, but nothing in M1 may block them.

## 1. Goals and constraints

- Linux-first, ReShade-like post-processing for **any** game regardless of
  graphics API (Vulkan, OpenGL, DXVK/VKD3D under Proton, Flatpak apps such as
  Sober `org.vinegarhq.Sober`).
- Minimal added latency; never change present cadence.
- Reference machine: CachyOS, KDE Plasma 6 (Wayland), RTX 5060 Ti 16 GB,
  NVIDIA 620.85.02, 4K 60 Hz monitor, gamescope 3.17.
- All own code MIT-0, clean-room (see section 9).

## 2. Process model

### 2.1 Post mode (default, M1)

```
 game process (any API)            gamescope process (nested, --backend sdl)
 clean env, no refrakt vars        VK_INSTANCE_LAYERS / implicit-layer env set
 ┌──────────────┐  wayland/xwayland ┌────────────────────────────────────────┐
 │ game renders │ ───────────────▶ │ composite → [refrakt layer] → present  │──▶ KDE
 └──────────────┘                   └────────────────────────────────────────┘
```

- The refrakt Vulkan layer is enabled only for the gamescope process.
- The game is started by gamescope as its child. The launcher must strip every
  refrakt/layer variable from the child environment (`env -u VAR ...`), so the
  game never loads the layer, even if the variable would normally be inherited.
- `gamescope --backend sdl` is required for the layer. **Measured:** with the
  default `wayland` backend on KDE the layer sees no swapchain and no present.
- Composite hook (preferred when available): the patched gamescope (patch 0002,
  §2.4) dlopen()s `librefrakt_gamescope.so` (`gshook/`) when `REFRAKT_GS_HOOK`
  is set, forces composition and lets refrakt record its chain into gamescope's
  own composite command buffer, on layer 0 (the game) only, before overlays and
  the cursor are composited on top. Works with `--backend wayland` and DRM.
  `refrakt run` uses it (wayland backend, no layer) when the selected gamescope
  binary contains the hook and the library is found; `--no-gs-hook` or a user
  `-g "--backend sdl"` falls back to sdl + layer. Same core/chain/providers,
  config hot reload and stats.json (`"mode": "gamescope"`); processed at the
  game's resolution on gamescope's compute queue. Not in the hook (yet): fps
  limiter / low-latency modes, NVOF (motion uses its compute fallback), .fx
  passes that need a graphics queue.
- Measured gamescope swapchain on the reference machine: 3840x2160,
  `VK_FORMAT_A2B10G10R10_UNORM_PACK32`, `FIFO`, minImageCount 3, usage
  includes `STORAGE`. `vkQueuePresentKHR` is called with no wait semaphores.
  gamescope enables `VK_KHR_present_id` / `VK_KHR_present_wait`.
- **Measured:** a full-frame 4K compute pass costs ~0.12–0.2 ms and did not
  change present cadence.
- Frame rate: the game's frame rate inside gamescope is not limited by
  refrakt. Only the final composited image is processed at the display
  cadence. Any limiter is opt-in (M3).

### 2.2 Injector mode (*later*)

- The same layer is loaded into the game process (Vulkan games, DXVK/VKD3D).
- Benefits: real depth buffer, engine motion, pre-UI hooks, training-data
  capture (M5).
- Never use in anti-cheat-protected online play.

### 2.3 Mode detection

One shared library, mode selected at `vkCreateInstance` time:

1. `REFRAKT_MODE=post|injector|off` (explicit), else
2. config file value, else
3. heuristic: process name is `gamescope` → post; otherwise **off**
   (the layer stays passive unless explicitly asked to inject).

Injection blocklist (`layer/blocklist/`, no override of any kind): outside
gamescope the layer evaluates a compiled-in list (exe names, Steam AppIDs,
Flatpak ids incl. Sober/Roblox) plus anti-cheat auto-detection (mapped EAC /
BattlEye libs, `PROTON_EAC_RUNTIME`/`PROTON_BATTLEYE_RUNTIME`, anti-cheat folders
near the exe) once at instance creation; blocked -> passthrough for the process.
The list checksum is verified at build (static_assert) and run time. The CLI
uses the same code via `refrakt-blockcheck` (`refrakt inject check -- <cmd>`).

All mode-specific behaviour sits behind a small interface (frame source, depth
source, present hook); effects and the chain never know which mode is active.

### 2.4 gamescope patches

Optional "soft fork", no maintained fork: `refrakt gamescope update`
(`tools/gamescope-softfork/softfork.py`) fetches the newest upstream release
tag into `~/.cache/refrakt/gamescope-src`, applies `patches/gamescope/*.patch`
(`git am --3way`, falling back to older tags), builds with meson and installs
into `~/.local/lib/refrakt/gamescope`. `refrakt run` uses that build when
installed and selected (`use-stock` / `use-patched`), else the system
gamescope. Missing build dependencies are reported, never installed. Patch
0001: nested vblank lead (~10 ms less nested latency, docs/gamescope-latency.md).
0002: refrakt composite hook (`REFRAKT_GS_HOOK`, §2.1; ABI in
`include/refrakt/gamescope_hook.h`, kept in a new file so it rebases easily).
0012: the hook says per frame whether it needs the composite
(`refrakt_gs_wants_composite`): with no effect active gamescope skips it (no
recomposite of the game's frame), and the nested lead also applies to the
Wayland backend. `refrakt run` always runs gamescope fullscreen (`-f`, no
windowed option) and no longer passes `--force-composition`
(docs/latency-results.md).

## 3. Frame data flow (post mode)

```
vkQueuePresentKHR(swapchain image i)
  → refrakt intercept
      1. record command buffer on the present queue:
         a. providers (analysis stage) read image i      [read-only]
         b. scene → neural → temporal → final passes     [ping-pong storage images,
                                                          last pass writes image i]
      2. submit, signal a semaphore
  → call down-chain vkQueuePresentKHR with that semaphore as wait
```

- Swapchain images have `STORAGE` usage, so passes may write the final result
  in place. Intermediate images are refrakt-owned (same format, or RGBA16F when
  an effect needs more precision).
- History (previous output / previous input) images are owned per effect that
  declares `needs: history`.
- No CPU readback in the hot path; GPU timestamps are collected one or more
  frames late.
- If the chain is empty or disabled, the present is passed through untouched.
- Copies: on the layer's compute path `copy_in` writes the RGBA16F working image
  and the unmodified `input[parity]`; `Chain::recordFrame` then runs in place
  (`FrameContext::source` = input, `colorPrev` = last input) and makes no copy.
  Only the core-direct path (swapchain without STORAGE) copies into a pooled
  working image and back.
- GPU timestamps: a `GpuTimer` slot (ring of 16) is read only once its frame is
  older than `framesInFlight`, i.e. its submission is known complete, so a slot
  is never read before the reset recorded with it executed (stale values under
  the new frame's pass names).
- SPIR-V: every build-time shader targets `vulkan1.0` (SPIR-V 1.0), valid for any
  instance `apiVersion` (1.0 apps such as vkcube, 1.2 DXVK/vkd3d), so no
  per-API variant or runtime choice is needed. ReShade .fx code is generated
  at runtime and also emitted as SPIR-V 1.0 (the lowest version each module
  needs; `[fx] spirv` / `$REFRAKT_FX_SPIRV` can force 1.1-1.3).
  Exception: refraktd's Vulkan depth backend (`daemon/shaders/vkd_*.comp`) targets
  `vulkan1.3`; it runs on its own VkDevice, not inside a game's instance
  (docs/vulkan-depth.md).
- Shared Vulkan objects: core `ResourcePool`/`ShaderCache` serve GenericComputeEffect,
  LowResPass and the C++ effects. motion, analysis, depth, temporal and fx keep
  their own images, layouts and function tables (they need things the pool does
  not model: mip chains, exportable/dma-buf memory (depth), NVOF images and a
  second queue (motion), per-pass formats and render targets (fx), persistent
  history with explicit layout tracking (temporal)), but all of them create their
  pipelines through the shared on-disk `VkPipelineCache` (`ShaderCache::vkCache()`).

## 4. Stages, effects, providers

### 4.1 Stages (fixed order)

| # | Stage | May modify image | Examples |
|---|-------|------------------|----------|
| 0 | `analysis` | **no** | depth, motion, HUD mask, scene cut, luma stats |
| 1 | `scene` | yes | AO, GI, fog, DoF |
| 2 | `neural` | yes | `dlss5` (client of the external dlssnr-helper, docs/dlss5.md) |
| 3 | `temporal` | yes | temporal AA, upscale, frame-gen hooks |
| 4 | `final` | yes | colour grade, sharpen, grain, vignette |

### 4.2 Effect declaration

Each effect declares:

- `id` — unique, `[a-z0-9_.-]+`.
- `stage` — one of the five stages.
- `needs` — subset of {`depth`, `motion`, `hud_mask`, `scene_cut`, `history`}.
- `optionalNeeds` (effects.json) — providers requested only while a parameter
  is on, never flagged when missing, e.g. dof `{"hud_mask": "respect_hud"}`.
  Changing the gate parameter rebuilds the chain so the provider set follows.
- `provides` — (analysis stage only) subset of {`depth`, `motion`,
  `hud_mask`, `scene_cut`, `luma`}.
- `after` / `before` — lists of effect ids.
- `priority` — integer, default 0 (lower runs earlier among unconstrained
  peers).
- `resolution_scale` — float in (0, 1], default 1.0. Effects with scale < 1
  will later get an automatic guided upsample using the full-res frame
  (M1: field + interface only).

### 4.3 Providers

Per-frame shared data computed at most once per frame and only if some
enabled effect needs it. Interface (M1):

```
Provider { kind; stage = analysis; prepare(frame_ctx); record(cmd, input_image);
           resource() -> image/buffer view; valid_this_frame() }
```

M1 ships only a trivial `scene_cut` / `luma` provider stub (average luma,
cut = luma delta over threshold). Depth (M4), motion (M3, `VK_NV_optical_flow`)
and HUD mask (M3) plug into the same interface.

Motion backend (2026-12, after the wave-4 visual QA): the default was the
**compute** backend (same-frame block matching, ~0.3 ms at 1080p). NVOF
delivers the flow of the previous frame pair one frame late; with uneven game
frame pacing TAA then reprojected with the wrong shift and faded thin wires
during pans (TF2 warp error: compute .088 vs NVOF .138). Same-frame NVOF (2026-12-10) removed that lag; the default is now `auto` = same-frame NVOF perf
fast while its measured stall fits the frame budget, else compute (providers/motion/README.md).
NVOF stays selectable with `[provider.motion] backend = nvof` or `REFRAKT_MOTION_BACKEND`; the layer only adds the optical-flow
queue at vkCreateDevice when one of those asks for it, so switching needs an
app restart. Both backends zero low-confidence vectors on textureless pixels
(3x3 luma range < 1/64), where NVOF used to return arbitrary ~10 px vectors.

## 5. Ordering rules

### 5.1 Auto order (default)

Input: the set of enabled effects. Output: a total order plus diagnostics.
Result depends only on the declarations, never on input list order.

1. **Validation.** Duplicate `id` → error, chain rejected.
   Non-analysis effect with `provides` → warning, `provides` ignored.
   `resolution_scale` outside (0, 1] → warning, clamped.
2. **Needs.** For every need other than `history`, some enabled analysis
   effect must provide it. If none: warning, and the effect is **disabled**
   (passed through) for this chain.
3. **Stage partition.** Effects are grouped by stage; stages are emitted in
   the fixed order 0..4. Stage order always wins.
4. **Constraint edges.** For each `A.after` containing `B` add edge B→A; for
   each `A.before` containing `B` add edge A→B.
   - Unknown or disabled id → warning, edge ignored.
   - Edge between different stages: if consistent with stage order it is
     already satisfied (dropped silently); if it contradicts stage order →
     warning, edge ignored.
   - Implicit: within the analysis stage, a provider of X precedes any
     analysis effect that needs X.
5. **Topological sort per stage** (Kahn). When several nodes are ready, pick
   the smallest by (`priority`, `id` lexicographic, byte-wise).
6. **Cycles.** If nodes remain after Kahn, report a warning listing them,
   then append the remaining nodes in (`priority`, `id`) order, ignoring
   the constraints among them.

### 5.2 Manual order

The user's list is used as given except that analysis effects are always
moved to the front (warning if they were not). Warnings (never errors) are
produced for: a later-stage effect placed before an earlier-stage effect;
each violated `before`/`after` constraint; unmet needs (effect disabled as in
5.1 rule 2).

### 5.3 Tests

`tests/` must cover: stage ordering, before/after, priority and id
tie-breaks, permutation invariance of auto order, cycles, unknown ids,
cross-stage contradictions, needs without provider, manual-order warnings.

## 6. Latency principles

- No added frames of queueing: process on the present queue in the same
  submission path; never hold an image across a present.
- No CPU–GPU sync in the hot path (no fences waited per frame, no readback).
- GPU budget measured per pass with timestamp queries; target total < 1 ms at
  4K for M1 effects.
- Present mode, image count and cadence of the down-chain swapchain are not
  changed.
- Low latency (`low_latency = auto`, the default since 2026-12-14): in injector
  mode refrakt paces the game after each present (NVIDIA `VK_NV_low_latency2`
  sleep with markers, or its own GPU queue gate), backs off when the game has
  its own Reflex, fails open; in post mode `auto` paces nothing
  (latency/README.md, docs/latency-results.md). Also: fps limiter,
  NVIDIA Smooth Motion (`NVPRESENT_ENABLE_SMOOTH_MOTION=1`; works for Sober
  inside gamescope, broken for Sober directly on KDE). Default: no limit.
- Low-resolution effects plus guided upsample (later) to stay in budget.

## 7. Configuration and CLI (M1)

- `refrakt run [--preset P] -- <game command>`: starts
  `gamescope --backend sdl ... -- env -u <layer vars> <game>` with the layer
  enabled for gamescope only.
- Presets: plain text (TOML-like) listing effects, parameters and optional
  manual order.
- `refrakt order <preset>`: prints the resolved order and diagnostics.

## 8. Later milestones (design hooks only)

ReShade `.fx` via the BSD-3 ReShade effect compiler; NVOF motion; native depth
model runner (ONNX Runtime / TensorRT) sharing images via dma-buf; driver DLSS
(`libnvidia-ngx`) DLAA experiment; mouse late-warp; Home-key overlay;
frame-time governor; A/B split view; training-data recorder; benchmark
harness; DLSS5 as a separate bring-your-own-DLL add-on.

## 9. Licence policy

- All refrakt code: MIT-0, an SPDX licence header (MIT-0) in every source
  file (checked by `tools/check-licences.sh` in CI).
- Third-party code only in `third_party/<name>/` with its own licence file and
  a row in `THIRD_PARTY.md`. Permissive only (MIT, BSD, Apache-2.0, Zlib, ...);
  **never GPL/LGPL/AGPL**.
- No vendor binaries in the repo (NVIDIA/AMD/Intel DLLs or `.so`); they are
  bring-your-own or provided by the driver.
- No committed SPIR-V or generated shader headers; shaders compile at build
  time.
- Clean-room: code from other layer projects with GPL/AGPL or unclear licences
  (e.g. DLSS5VKLayer-Plus) may be read for ideas but never copied.
- ML weights: only MIT/Apache-licensed teachers/weights for anything shipped or
  used to produce training labels; CC-BY-NC models for evaluation only.
