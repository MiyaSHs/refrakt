<!-- SPDX-License-Identifier: MIT-0 -->
# latency

Frame pacing for refrakt (`refrakt_latency` static lib, linked into the layer).
Default is **`auto`** (since 2026-12-14): in injector mode refrakt paces the game
for low latency; in post mode it paces nothing. Measurements and the choice
between the mechanisms: docs/latency-results.md.

Config (`~/.config/refrakt/refrakt.ini`):
```ini
[general]
fps_limit = 0        ; 0 = unlimited
low_latency = auto   ; auto | off | limiter | nv_sleep
```

## Modes

| mode | injector (layer in the game) | post mode (layer in gamescope) |
|---|---|---|
| `auto` (default) | NV sleep **and** the queue gate if the driver has `VK_NV_low_latency2`, else the gate (`limiter`) | `off` (a `fps_limit` still caps) |
| `off` | nothing (pass-through; `fps_limit` > 0 still means "cap") | same |
| `limiter` | after each present: GPU queue gate (`FrameGate`, depth 1) + CPU cap if `fps_limit` > 0 | CPU cap before gamescope's present; no-op without `fps_limit` |
| `nv_sleep` | after each present: `vkLatencySleepNV` (+ Reflex markers), driver cap = `fps_limit` | before gamescope's present, no markers |

- **Injector paces after the present call**, i.e. before the game samples
  input for its next frame. Pacing before the present would delay the frame the
  game just finished instead.
- **`FrameGate`**: after the game's present of frame N, an empty
  `vkQueueSubmit` with a fence on the present queue, then wait for the fence of
  frame N-1. The game can build frame N+1 while the GPU renders N, but never
  queues more, so a GPU-bound game loses its 1-2 queued frames of latency
  (`REFRAKT_LL_GATE_DEPTH=1..3`, bench only).
- **NV sleep markers** (injector): `SIMULATION_END`, `RENDERSUBMIT_START/END`
  and `PRESENT_START` before the present, `PRESENT_END` after it,
  `SIMULATION_START` for the next frame after the sleep; present id from the
  app's `VkPresentIdKHR` or a layer counter. Without markers the driver sleep
  did nothing measurable (docs/latency-results.md). `REFRAKT_LL_NV_MARKERS=0`
  turns them off (bench).
- **The game's own Reflex wins**: if the app enables `VK_NV_low_latency2` (DXVK /
  vkd3d-proton through dxvk-nvapi) or `VK_NV_low_latency` (NVAPI Vulkan Reflex)
  itself, refrakt adds nothing, never sleeps and never gates (only a
  `fps_limit` cap applies). No double sleep.
- **Fail-open**: an NV sleep error or 3 timeouts (100 ms each) switch NV sleep
  off for the device (the gate stays); a gate error or a wait
  over 500 ms switches the gate off. Both are logged once. If the device can't
  be created with the extension, the layer retries without it.
- `REFRAKT_LL_LOG=<file>` (bench, injector): per-frame CSV
  `start_ns,present_ns,gpu_done_ns` (`FrameLog`).

`makePlan(mode, fps_limit, nvAvailable, Context{injector, appOwnsNvLatency})`
turns config + capabilities into what to run (unit tested in `tests/`).

## Important: what gets paced in post mode

In post mode the layer lives inside **gamescope's** process (nested gamescope,
`--backend sdl`; with the composite hook there is no layer at all), hooking gamescope's own swapchain. Both mechanisms therefore pace
**gamescope's composite/present loop, not the game**. The game keeps rendering at
its own rate into gamescope; capping gamescope only drops/holds composited frames.
Effects:
- `limiter` below the game's rate is a compositor cap, not a game fps cap
  (use the game's own limiter or gamescope `-r` for that).
- `nv_sleep` reduces queueing between gamescope's composite and the display. It
  cannot shorten the game's own input-to-render latency, because the game's
  render loop is not in this process.

Injector mode (layer in the game's own Vulkan process) paces the game itself,
which is where it pays off; `auto` therefore does nothing in post mode.

## Layer integration

1. `vkCreateDevice`: `DeviceCreatePatch` adds `VK_NV_low_latency2` (+
   `VK_KHR_timeline_semaphore` if listed) and the `timelineSemaphore` feature when
   the device supports it; retry with the original create info on failure.
2. After device creation: `NvLowLatency::init(device, nextGetDeviceProcAddr, patch.nvLowLatency2Enabled())`.
3. `vkCreateSwapchainKHR`: if enabled, `SwapchainCreatePatch` chains
   `VkSwapchainLatencyCreateInfoNV{latencyModeEnable = TRUE}`; then `setMode()`.
4. `vkQueuePresentKHR`: per the plan, before the down-call (post mode) or after
   it (injector): limiter, `nv.sleep(swapchain)` with markers, `FrameGate`.
   A plan is rebuilt on config change or when a mechanism failed (fail-open).
5. `vkDestroySwapchainKHR`: `forgetSwapchain()`. `vkDestroyDevice`: `destroy()`.

`FrameLimiter::stats()` gives interval p50/p99, mean fps, late frames, wake-up
overshoot for `stats.json`.
