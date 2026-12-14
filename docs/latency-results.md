<!-- SPDX-License-Identifier: MIT-0 -->
# Latency: stock vs injector vs post mode (measured 2026-12-14)

User decisions 2026-12-14: low latency on by default in the injector (choose
`limiter` / `nv_sleep` by measurement, fail-open), post mode always fullscreen
with as little gamescope latency as possible (no VRR on the user's 4K 60 Hz
display), and an honest comparison. Tools: `tests/latency/compare-modes.sh` +
`compare_modes.py` (Vulkan test app), `tests/latency/tf2-compare.sh` +
`tf2_compare.py` (TF2).

## Setup and caveats

- RTX 5060 Ti (Blackwell), NVIDIA 620.85.02, kwin 6.8.3. Everything ran in a
  hidden `kwin_wayland --virtual` (1920x1080, 60 Hz virtual output), muted.
- **Shared machine**: depth training kept the GPU at 75-99 % and the CPU load
  average at 35-48 during all runs. Absolute numbers are therefore noisy; every
  run is **interleaved** (each round runs every config once, order rotated per
  round) and the verdicts use per-round ratios against the stock run of the same
  round (median and range over rounds).
- **Virtual output**: KWin's virtual output has no real scanout; its
  `wp_presentation` time is a timer. Absolute latency on the real DRM output
  will differ (typically lower for stock; the scanout itself adds the same to
  every mode). Comparisons between modes are what carries over.
- Test app (`tests/latency/latency_app`, SDL + Vulkan, FIFO): e2e = input
  sample (acquire) to "shown" (present-wait, `VK_KHR_present_wait`). In post
  mode the app's present-wait returns when gamescope latches the frame, so
  gamescope's own commit -> KWin presented time (gs>D, from patch 0012's
  `refrakt_present_log`) is added. `light` = vsync-bound (60 fps);
  `gpu` / `gpu2` = GPU-bound (`--gpu-load 15`, ~30 fps under contention) with
  the app allowing 3 / 2 frames in flight.

## Injector mode (layer in the game, effects off)

`low_latency = auto` (new default): NV sleep (`VK_NV_low_latency2` with Reflex
markers) **and** the GPU queue gate, both after the present (before the game's
next input sample). Without the NV extension: the gate alone. 5 rounds x 400
frames per config.

| scenario | config | e2e p50 ms | e2e p95 | fps | frametime p99 ms | latency vs stock (per-round median, range) | fps vs stock |
|---|---|---|---|---|---|---|---|
| gpu (3 in flight) | stock | 115.6 | 154.8 | 29.1 | 58.6 | 1.00 | 1.00 |
| | inj-off | 108.4 | 201.4 | 31.4 | 69.5 | 0.80 (0.66..2.13) | 1.23 |
| | **inj-auto** (NV + gate) | **58.4** | **98.0** | 30.3 | 74.1 | **0.45 (0.33..0.93)** | 1.06 |
| | inj-nv_sleep (NV only) | 94.9 | 188.1 | 30.7 | 66.3 | 0.75 (0.32..1.98) | 1.13 |
| | inj-limiter (gate only) | 76.5 | 102.4 | 30.1 | 53.9 | 0.66 (0.58..0.81) | 1.07 |
| gpu2 (2 in flight) | stock | 86.2 | 118.4 | 26.6 | 61.7 | 1.00 | 1.00 |
| | inj-off | 85.7 | 130.7 | 28.6 | 66.7 | 0.93 (0.80..1.35) | 1.06 |
| | **inj-auto** (NV + gate) | **55.2** | **92.8** | 32.9 | 71.0 | **0.69 (0.40..0.80)** | 0.94 |
| | inj-nv_sleep (NV only) | 78.6 | 124.5 | 30.8 | 65.0 | 0.77 (0.43..1.39) | 1.12 |
| | inj-limiter (gate only) | 78.7 | 110.8 | 29.0 | 57.9 | 0.93 (0.71..1.15) | 1.07 |
| light (vsync-bound) | stock | 82.7 | 83.1 | 60.0 | 17.9 | 1.00 | 1.00 |
| | inj-auto | 82.8 | 83.1 | 60.0 | 26.2 | 1.00 (0.95..1.02) | 1.00 |

Earlier runs that decided the design (same tools):
- NV sleep **without** Reflex markers did nothing measurable (gpu: e2e p50 76.9
  vs stock 78.5 ms, 2 rounds), so the layer sets markers (`SIMULATION_*`,
  `RENDERSUBMIT_*`, `PRESENT_*`) itself.
- NV sleep alone and the gate alone each win in one scenario and lose in the
  other (6 rounds: gate 0.74x at 3 in flight but 1.03x at 2; NV 0.85x / 0.82x).
  Together they won every round in both, so `auto` = both.
- Light (vsync-bound) load: no mode changes latency (all ~82 ms): the frames
  wait in the FIFO present queue, not on the GPU, which neither mechanism bounds.

Verdict, injector:
- **GPU-bound: better than stock**, about 30-55 % less input-to-display
  latency, every round below stock. Fps: no measurable loss (ratios 0.94-1.06,
  within the contention noise). Frametime p99 is somewhat higher than stock
  (71-74 vs 59-62 ms) in these contended runs; inj-off shows the same spread
  (67-70), so most of it is noise from the shared GPU, but a small pacing cost
  can't be ruled out.
- **Vsync-bound: equal** latency and fps; frametime p99 26 vs 18 ms over 4
  rounds (one round with hitches) - watch in real games.
- The layer itself (inj-off) costs nothing measurable.
- The game's own Reflex (DXVK / vkd3d-proton through dxvk-nvapi, NVAPI Vulkan
  Reflex) always wins: refrakt then adds no sleep and no gate.

## Post mode (nested gamescope, `--backend wayland -f`, composite hook)

Patch 0012 + `gshook`: gamescope composites only while refrakt has an effect
active; with effects off the game's buffer goes to KWin like stock gamescope
(before: forced composite + CPU wait for it every frame). `-before` = the same
binary with `refrakt_hook_bypass=0 nested_vblank_lead_us=0` (the behaviour
before this work). Light scenario, 4 rounds.

| config | e2e p50 ms | e2e p95 | gs>D p50 | fps | frametime p99 | latency vs stock |
|---|---|---|---|---|---|---|
| stock (app directly on KWin) | 82.7 | 83.1 | - | 60.0 | 17.9 | 1.00 |
| post-off-before (forced composite, no lead) | 67.2 | 78.9 | 18.2 | 57.7 | 33.4 | 0.60 |
| **post-off** (bypass, lead 6000 us) | **40.8** | **41.1** | 7.8 | 59.6 | 18.0 | **0.40** |
| post-off, lead 9000 us | 43.8 | 44.1 | 10.8 | 59.1 | 33.3 | 0.40 |
| post-preset (color_grade, sharpen, vignette) | 60.8 | 76.0 | 11.4 | 59.7 | 17.5 | 0.60 |
| post-preset, lead 9000 us | 62.4 | 78.6 | 13.2 | 59.9 | 17.6 | 0.60 |

Lead sweep (effects off, 4 rounds, earlier run): 0 us 51.6, 3000 us 54.6,
6000 us 52.0 (bimodal 41..58 per round), 9000 us 43.9, 12000 us 47.1 ms.
9000 us won that run but not the final interleaved one, and has worse frametime
p99; **6000 us stays the default** (capped to 36 % of the refresh interval, so
6000 us at 60 Hz, 2500 us at 144 Hz).

GPU-bound post mode (exploration run, 2 rounds only, `--gpu-load 15 --in-flight 3`):
stock 78.5 ms / 41.5 fps, post-off-before 87.6 / 37.2, post-off 91.2 / 24.5,
post-preset 76.5 / 43.8. Too few rounds and too much contention to call; the
fps spread (24-44) is larger than any mode difference. See "Not measured".

Verdict, post mode:
- **Effects off: better than the old post mode** (-26 ms e2e p50, frametime p99
  18 vs 33 ms), and on the virtual output also **lower than the app directly on
  KWin** (0.40x). The second part is a virtual-output effect: there the app's
  FIFO queue on KWin is deep (~5 frames at 82 ms), while gamescope latches
  frames early. On real DRM stock will be lower; expect post-off to be about
  equal to stock there, not better.
- **Typical preset: better than the old forced-composite path** and below
  stock on the virtual output (same caveat); +20 ms over post-off for the
  composite (GPU wait + recomposite under heavy contention).
- No fps loss when vsync-bound.

## Real game (TF2, native, `-vulkan`)

`tests/latency/tf2-compare.sh`: TF2 offline listen server (`-insecure +sv_lan 1`,
`-nosound`), ctf_2fort, spectator camera parked, HUD off, `fps_max 0`,
1920x1080 in the hidden KWin; 75 s warm-up, then 30 s measured. One round of
all five configs back-to-back (the machine-wide game lock was shared with two
other agents' game runs, so a second round was not run; an earlier separate
inj-off run gave 531 fps / render p50 2.4 ms, which shows the run-to-run
spread). Frame timing comes from refrakt's own `REFRAKT_LL_LOG` in every
config (MangoHud's log stayed empty inside the Steam Runtime container); the
stock baseline is therefore the layer in pass-through (`inj-off`), which cost
nothing with the test app. "render" = the game's input sample (previous
present returned) -> that frame finished on the GPU. TF2 has no present-wait,
so display latency is not measured in TF2 itself; for post mode gamescope's
commit -> KWin presented time is given (gs>D).

| config | fps | frametime p99 ms | render p50 ms | render p95 | gs>D p50 ms |
|---|---|---|---|---|---|
| inj-off (layer pass-through, = stock) | 667.9 | 3.4 | 1.7 | 4.0 | - |
| inj-auto (default) | 658.7 | 3.3 | 1.8 | 3.7 | - |
| inj-limiter (gate) | 692.3 | 3.3 | 1.5 | 3.3 | - |
| post-off | 563.3 | 5.0 | 1.7 | 5.9 | 7.7 |
| post-preset | 580.2 | 5.1 | 1.9 | 6.2 | 9.4 |

- TF2 is **CPU-bound** here (560-690 fps; the GPU finishes each frame in under
  2 ms), so no GPU queue builds up and there is nothing for NV sleep / the gate
  to remove. Injector auto: **equal** to stock (fps -1.4 %, inside the spread;
  latency and frametime p99 equal). No regression, no gain, as expected for a
  CPU-bound game.
- Post mode: the composite bypass works in a real game (`composite=0` on every
  frame with effects off, `composite=1` with the preset). Uncapped fps is ~15 %
  lower than in the injector (563-580 vs 659-692; nested Xwayland + gamescope),
  which doesn't matter on the 60 Hz display but is a real cost; frametime p99
  5 vs 3.3 ms. Verdict for TF2 post mode: **worse than stock in fps**, display
  latency not measurable in TF2 (see the test-app results for that).

## NVIDIA Smooth Motion: cap at refresh / 2

Smooth Motion (`NVPRESENT_ENABLE_SMOOTH_MOTION=1`, driver frame generation)
is a fixed 2x. When refrakt enables it (`smooth_motion = true` /
`--smooth-motion`), the game is now capped at refresh / 2 (30 fps at 60 Hz)
unless the user set `--fps` or `fps_limit`:
- injector: the layer's CPU limiter (+ queue gate). With Smooth Motion on, the
  layer never uses NV sleep's minimum interval for the cap: that halved the
  rate again (30 fps cap -> 15 fps, 3/3 rounds) and NV sleep next to the CPU cap
  added jitter (frametime p99 45-47 vs 33.5 ms).
- post mode: the layer is in gamescope, not the game, so the game gets
  `DXVK_FRAME_RATE` / `VKD3D_FRAME_RATE` = refresh / 2 (D3D games under
  Proton; native Vulkan games stay uncapped in post mode).

Test app in the injector, 60 Hz, 3 rounds, app fps = rendered (half of shown):

| present mode / load | config | e2e p50 ms | e2e p95 | app fps | frametime p99 ms |
|---|---|---|---|---|---|
| FIFO (vsync on), light | Smooth Motion, no cap | 78.3 | 133.2 | 29.7 | 37.0 |
| | **Smooth Motion + cap 30** | **41.6** | **63.9** | 29.8 | 36.9 |
| mailbox (vsync off), light | Smooth Motion, no cap | (*) | | 916 | 3.7 |
| | **Smooth Motion + cap 30** | (*) | | **30.0** | **33.5** |
| mailbox, `--gpu-load 7` | Smooth Motion, no cap | (*) | | 123 | 16.8 |
| | **Smooth Motion + cap 30** | (*) | | **30.0** | **34.1** |

(*) With mailbox, present-wait reports frames that were replaced, so e2e is not
comparable there.

- With vsync on the driver already holds the game at refresh / 2 (29.7 fps
  without a cap), but frames queue up: the cap halves latency (p50 78 -> 42 ms)
  at the same fps and pacing.
- With vsync off (typical for games) Smooth Motion without a cap generates
  between frames at 120-900 fps and most generated frames are never shown; with
  the cap every rendered frame becomes exactly two refreshes (frametime p99
  33.5 ms = 2 x 16.7, no stutter).
- Verdict: **the cap is better in both cases** and stays the default.

## Game environment (forced on every game refrakt launches)

`refrakt run`, `refrakt inject` and `refrakt play` (all three build the game's
environment in `cli/refrakt.py`, `game_env()` = `GAME_ENV` + `DLSS_ENV`) always set these, with no opt-out
(user decision 2026-12-14). They only matter for Proton / DXVK games; native
games ignore them.

| variable | value | why |
|---|---|---|
| `PROTON_ENABLE_NVAPI` | 1 | Proton exposes dxvk-nvapi (`nvapi64.dll`). Needed for DLSS and for a game's own NVIDIA Reflex. Valve Proton 9 has it off by default; GE-Proton already turns it on (setting it is harmless there). On a non-NVIDIA GPU dxvk-nvapi reports no NVIDIA adapter, so the game sees no NVAPI, as before. |
| `DXVK_ENABLE_NVAPI` | 1 | DXVK reports the real NVIDIA vendor id instead of hiding it (DXVK's default on NVIDIA). Required for DLSS / Reflex in D3D11 games through dxvk-nvapi. Proton sets it too when NVAPI is on. |
| `PROTON_ENABLE_NGX_UPDATER` | 1 | Proton lets NVIDIA's NGX updater fetch newer DLSS DLLs into the **game's prefix**, as on Windows. It does not touch refrakt's own DLSS paths: the `dlss` effect uses the native Linux NGX in the layer, and `dlss5` talks to the user's separate `dlssnr-helper` (its own runner and user-supplied DLLs). So it does not break refrakt's DLSS DLL handling. |
| `DXVK_NVAPI_VKREFLEX` | 1 | Reflex passthrough for **Vulkan** games under Proton that use NVAPI Reflex: enables GE-Proton's `VK_LAYER_DXVK_NVAPI_reflex` (implicit, `enable_environment`), which maps NVAPI's Vulkan Reflex calls (`VK_NV_low_latency`) onto `VK_NV_low_latency2`. D3D11 (DXVK >= 2.4) and D3D12 (vkd3d-proton) Reflex already go to `VK_NV_low_latency2` through dxvk-nvapi with the two variables above. If the layer is not installed (Valve Proton, native games) the variable does nothing. |

**No double sleep.** When the game enables `VK_NV_low_latency2` (its own Reflex
through dxvk-nvapi / vkd3d-proton / DXVK) or `VK_NV_low_latency` (NVAPI Vulkan
Reflex) at `vkCreateDevice`, refrakt's layer records that the app owns it
(`DeviceCreatePatch::appEnablesNvLowLatency2`), adds nothing, and the latency
plan for that device never sleeps and never gates (`Context::appOwnsNvLatency`);
only an explicit `fps_limit` cap still applies. Covered by `test_latency`.

Audited and **not** set:

| variable | why not |
|---|---|
| `DXVK_ASYNC` | Only did something in the old dxvk-async fork; modern DXVK (2.x) uses graphics pipeline libraries and ignores it. |
| `DXVK_CONFIG=dxgi.maxFrameLatency=1` / `d3d9.maxFrameLatency=1` | Lowers queueing in DXVK games, but can cost fps in CPU-heavy games and changes every game's pacing; the injector's own queue gate / NV sleep does the same job measured and fail-open. |
| `__GL_MaxFramesAllowed=1` | Same idea for native OpenGL games (Source on Linux without `-vulkan`); unmeasured fps cost, and refrakt cannot inject into OpenGL anyway. |
| `PROTON_NO_ESYNC` / `PROTON_NO_FSYNC` | Defaults (on) are already the fast path; turning them off only helps broken games. |
| `VKD3D_CONFIG=dxr...`, `PROTON_HIDE_NVIDIA_GPU`, `WINE_FULLSCREEN_FSR` | Per-game toggles that change rendering or break games; not safe to force. |
| `PROTON_ENABLE_WAYLAND` | Moves the game off Xwayland; changes the whole window path (and gamescope nesting), unsafe to force. |
| `ENABLE_VKBASALT`, `MANGOHUD` | Other overlays / post-processing on top of refrakt. |

### Newest DLSS models (forced, per-game opt-out only)

For games with their own DLSS under Proton, refrakt forces the driver's newest
DLSS (4.5) DLLs and models through dxvk-nvapi's DRS overrides (`DLSS_ENV` in
`cli/refrakt.py`). Every name below was checked against the dxvk-nvapi shipped
in the installed Proton builds: GE-Proton 11-11 (dxvk-nvapi v0.9.2), CachyOS
Proton (`proton-cachyos-slr`) and Proton Experimental all contain the same
named-setting table (`NGX_DLSS_*`, `NGX_DLSSG_*`). Proton 9.0 (Beta)'s older
dxvk-nvapi has **no** DRS override support at all (the variables are ignored
there). Values are case-insensitive (dxvk-nvapi README).

| variable | value | effect |
|---|---|---|
| `PROTON_ENABLE_NGX_UPDATER` | 1 | (above) the driver's newest DLSS DLLs replace the game's |
| `DXVK_NVAPI_DRS_NGX_DLSS_SR_OVERRIDE` | on | allow the DLL override for Super Resolution (settings alone don't override NGX snippets, dxvk-nvapi wiki) |
| `DXVK_NVAPI_DRS_NGX_DLSS_RR_OVERRIDE` | on | same for Ray Reconstruction |
| `DXVK_NVAPI_DRS_NGX_DLSS_FG_OVERRIDE` | on | same for Frame Generation |
| `DXVK_NVAPI_DRS_NGX_DLSS_SR_OVERRIDE_RENDER_PRESET_SELECTION` | render_preset_latest | newest SR model ("latest" = "recommended" since DLSS 4.5) |
| `DXVK_NVAPI_DRS_NGX_DLSS_RR_OVERRIDE_RENDER_PRESET_SELECTION` | render_preset_latest | newest RR model |
| `DXVK_NVAPI_DRS_NGX_DLSS_FG_OVERRIDE_RENDER_PRESET_SELECTION` | render_preset_latest | newest FG model |
| `DXVK_NVAPI_DRS_NGX_DLSSG_MODE` | dynamic | Dynamic Multi Frame Generation: the multiplier adapts to reach the target |
| `DXVK_NVAPI_DRS_NGX_DLSSG_DYNAMIC_TARGET_FRAME_RATE` | display refresh (60 here), else `auto` | target = refresh, so generated frames fill exactly the refresh |
| `DXVK_NVAPI_DRS_NGX_DLSSG_DYNAMIC_MULTI_FRAME_COUNT_MAX` | max | allow the highest multiplier the GPU/driver supports (4x on Blackwell with DLSS 4; DLSS 4.5 allows up to 6x) |

- The FG settings only act in games that turn DLSS Frame Generation on
  themselves; refrakt never turns FG on in a game that doesn't use it.
- **Multi frame generation on Linux (RTX 5060 Ti, 620.85)**: reachable in
  principle. dxvk-nvapi answers the game's NGX DRS queries with these values
  ("Applying the following DRS settings when requested by the application"),
  and the DLSS-G DLLs then run through vkd3d-proton on the Linux driver, which
  supports DLSS-FG for Proton games in current releases (620.85 here, exact
  first version not checked); Blackwell is the generation with MFG. **Not verified in a game in this session**: it
  needs an FG game (Cyberpunk 2077 here) with FG switched on in its own
  settings, and Cyberpunk was another agent's test game (one game at a time). A fixed 3x/4x is also reachable
  (`NGX_DLSSG_MULTI_FRAME_COUNT=2/3`); refrakt uses the dynamic mode instead,
  as asked.
- MFG adds latency (one more rendered frame is held back); with dynamic mode
  at target = refresh and no VRR it generates only what the 60 Hz display can
  show. refrakt's own low-latency pacing stays off in such games because they
  enable Reflex themselves (required by DLSS-FG), so there is no double sleep.
- **Opt-out**: only per game, in `data/game_hints.json`
  (`"games": {"<AppID>": {..., "no_dlss_override": true}}`, keyed like the
  effect hints: Steam AppID, or the entry's `exe` names for non-Steam games).
  No user setting. No game sets it today. The base NVAPI /
  NGX-updater variables stay on even for excluded games.
- refrakt's own DLSS effects are unaffected: `dlss` uses the native Linux NGX
  inside the layer, `dlss5` the user's separate helper.

## What changed (code)

- `low_latency = auto` is the default in the code (`include/refrakt/config.h`),
  the CLI's default config and the panel ("Automatic (default)"). The user's
  own `~/.config/refrakt/refrakt.ini` still says `low_latency = nv_sleep` (and
  `enabled = false`), so it **overrides** the new default until changed to
  `auto` (or deleted). `nv_sleep` in the injector now also sets markers but no
  gate (0.75x / 0.77x above instead of 0.45x / 0.69x).
- Injector: pacing moved after the present call; markers; `FrameGate`;
  fail-open (NV error or 3 timeouts -> NV off for the device; gate error or a
  wait > 500 ms -> gate off).
- `refrakt run`: always fullscreen (`--windowed` removed), no
  `--force-composition` with the hook, `-r` only when the requested refresh
  differs from the monitor's (60 Hz here: no `-r`), lead capped to the refresh.
- gamescope patch 0012 (composite bypass, lead for the Wayland backend,
  `refrakt_present_log`). Built and tested from the worktree only; installing
  it (`refrakt gamescope update`) needs the user's OK.

## Not measured / follow-ups

- Real DRM output (only the virtual one is allowed for tests).
- Vsync-bound latency in the injector: a gate on present completion
  (`VK_KHR_present_wait`) could cut the FIFO queue too; not done.
- GPU-bound post mode with enough rounds.
