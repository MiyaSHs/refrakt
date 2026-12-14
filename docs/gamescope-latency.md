<!-- SPDX-License-Identifier: MIT-0 -->
# Nested gamescope latency (measured 2026-12-08)

Question: does running the game inside nested `gamescope --backend sdl` (post
mode) add about 2 refreshes compared with running it directly on KWin? If so,
where does the time go, and do we need a gamescope soft fork?

**Short answer:** nested gamescope adds **about 1.24 refreshes (20.7 ms at
60 Hz)**, not 2. The extra time is one missed KWin latch: gamescope paces its
compositing to its own present-wait return. In nested mode that return is the
*parent's* presentation time, and gamescope composites only 4 ms before it,
which is too late for KWin's latch. The "2 refreshes" number came from
comparing a free-running FIFO app (which also queues one extra frame, direct
or nested) with a direct app that has no queue. The refrakt layer adds nothing
measurable. A small gamescope patch (a nested vblank phase offset) cuts the
extra cost to about 0.6 refresh. It is worth doing, but it is optional.

## Setup

- Hidden `kwin_wayland --virtual --xwayland` at 1920x1080, 60 Hz (virtual
  output). gamescope 3.17.0, NVIDIA 620.85.02, RTX 5060 Ti. Nothing on the
  real monitor. Another agent's virtual kwin + gamescope ran on the GPU at the
  same time.
- App: `tests/latency/refrakt-latency-app` (Vulkan, FIFO, 3 images). It draws
  the frame id as 33 black/white blocks and logs `vkQueuePresentKHR` and
  `vkWaitForPresentKHR` times (CLOCK_MONOTONIC).
  - `fifo`: free-running FIFO (a typical uncapped vsync game).
  - `wp` (`--wait-prev`): waits until frame N-1 is displayed before frame N.
    This is max-frame-latency 1, the floor a Reflex-style game reaches.
- Direct: the app as a native Wayland client via SDL3 (`--sdl`). The Xwayland
  path is not usable as a baseline: its present-wait returns 0.1–2 ms after
  present, which is Xwayland's copy, not KWin's display.
- Nested: `gamescope --backend sdl -f -W 1920 -H 1080 -w 1920 -h 1080` with
  the refrakt layer in gamescope and the **probe** (`layer/src/probe.cpp`,
  `REFRAKT_PROBE_OUT=file`). The probe timestamps each gamescope
  `vkQueuePresentKHR` and reads back the frame-id pixels of the composited
  image. It also timestamps gamescope's own `vkWaitForPresentKHR` returns
  (= when KWin displayed gamescope's frame).
- Columns (ms, 510 frames each after warm-up):
  - **A>G**: app present to the gamescope present that first shows that frame.
  - **G>D**: gamescope present to displayed by KWin.
  - **A>D**: end to end.
  - **A>Wa**: what the app's own present-wait reports.
- Reproduce: `refrakt bench-latency --with-refrakt` (runs
  `tests/latency/bench-latency.sh` + `analyze_probe.py`).

## Results (60 Hz, p50 / p95)

| config | A>G | G>D | A>D (end to end) | vs direct-wp |
|---|---|---|---|---|
| direct-wp (native Wayland) | – | – | 16.6 / 16.7 | 0 |
| direct-fifo (native Wayland) | – | – | 57.5–64.7 / 66 | +2.5–2.9 refr |
| nested-wp, no `-r` | 16.6 / 16.7 | 20.7 / 21.0 | 37.3 / 37.7 | **+1.24 refr** |
| nested-wp + refrakt (sharpen, vignette) | 16.6 / 16.8 | 20.7 / 20.9 | 37.3 / 37.6 | +1.24 refr |
| nested-fifo, no `-r` | 33.3 / 33.4 | 20.7 / 21.3 | 54.0 / 54.6 | +2.24 refr |
| nested-fifo, `-r 60` (6 runs) | 33.3 | 7.0 … 22.5 (random per run) | 40 … 56 | +1.4 … +2.3 |
| nested-fifo, `-r 120` | 33.3 | 62.2 | 95.5 | +4.7 (don't) |
| nested-fifo, `--immediate-flips -r 60` | 33.3 | 12.6 | 45.9 | +1.8 |
| nested-fifo, `-c -r 60` | 33.3 | 13.3 | 46.6 | +1.8 |
| nested, app MAILBOX | 2.5 | 19.7 | 22.2 | (only 4% of frames shown) |
| nested-wp, gamescope swapchain forced MAILBOX / IMMEDIATE | 16.6 | 20.7 (no `-r`) | 37.3 | +1.24 |
| nested-wp, simulated phase patch, 6 ms | 16.6 | 10.0 / 11.8 | 26.6 / 28.4 | **+0.60 refr** |
| nested-wp, simulated phase patch, 8 ms | 16.6 | 11.9 / 12.1 | 28.6 / 28.7 | +0.72 refr |
| nested-wp, simulated phase patch, 12 ms | 16.6 | 16.2 / 17.1 | 32.8 / 33.8 | +0.98 refr |

Observations:

- **A>G is exactly one gamescope latch (+1 queued frame for FIFO apps).**
  gamescope accepts FIFO commits only on its vblank tick
  (`handle_done_commits_xwayland`, `steamcompmgr.cpp`), the same way KWin
  treats a direct client. A `wp` app that presents just after a tick waits
  16.6 ms in both cases. A free-running FIFO app queues one more frame (33.3
  ms). Direct native Wayland FIFO on NVIDIA is worse still (57–65 ms).
  `--immediate-flips` does not change A>G: FIFO commits still wait for the
  vblank tick.
- **G>D is the extra cost of nesting.** Without `-r`, gamescope's timer is
  phase-locked to its present-wait return (`present_wait_thread_func` ->
  `MarkVBlank`, `rendervulkan.cpp`). It wakes `drawTime + redzone` (2.4 ms +
  1.65 ms) before the predicted "vblank". In nested mode that "vblank" is when
  KWin *displays* gamescope's frame. KWin's latch on the virtual output is
  about 8–10 ms earlier, so gamescope's frame always misses it: G>D =
  16.7 + 4.0 = 20.7 ms, every run and every frame.
- With `-r 60` (what `refrakt run` passes today) the timer is a free-running
  60 Hz rate override, not phase-locked to KWin. G>D was then random per run
  (7–22 ms). The two clocks also drift, which risks periodic judder.
  `--immediate-flips` and `-c` only looked better because of this random phase.
- Gamescope's own swapchain mode (FIFO, MAILBOX, IMMEDIATE, forced through
  the layer) changes nothing: the time is lost in the phase, not in WSI
  queueing.
- Delaying gamescope's present-wait return by `refresh - X` (probe knob
  `REFRAKT_PROBE_VBLANK_SHIFT_US`) shifts gamescope's wakeup X ms earlier. With
  X = 6 ms, G>D drops from 20.7 to 10 ms. That is the gain a real patch would
  give, minus nothing.
- refrakt itself: no measurable difference (≤0.2 ms GPU, inside the 4 ms
  budget gamescope already reserves).
- The app's own present-wait inside gamescope (A>Wa) equals A>G. gamescope
  reports "presented" when it composites, 10–21 ms before the frame is really
  displayed. Frame pacing tools inside the game see too low a latency.

## Recommendation

1. **No soft fork needed to ship M1.** Nested costs +1.24 refresh for a
   latency-optimal game and +2.24 for a free-running FIFO game. That is still
   lower than the same FIFO game direct on KWin with NVIDIA (57–65 ms vs 54 ms).
2. **Launcher (`cli/refrakt.py`, `build_command`): consider dropping `-r <hz>`**
   when the nested refresh equals the monitor refresh. Without `-r`,
   gamescope's phase-locks to KWin: latency is deterministic (20.7 ms) and
   there is no clock-drift judder. Keep `-r` only for a different refresh.
3. **Optional soft-fork patch (worth about 10 ms, 0.6 refresh), small and
   self-contained:**
   - `src/vblankmanager.cpp`, `CVBlankTimer::CalcNextWakeupTimeLocked`: for
     the non-VRR path, add a nested lead to `ulOffset`
     (`ulOffset = ulNewRollingDrawTime + ulRedZone + ulNestedLead`).
     `ulNestedLead` comes from a new ConVar (e.g. `nested_vblank_lead_us`,
     default about 6000). It applies only to nested backends (SDL/Wayland;
     e.g. a new `IBackend` flag set by `CSDLBackend`).
   - Clamp it so the total offset stays below `ulRefreshInterval`.
   - Better long term: in `present_wait_thread_func`
     (`src/rendervulkan.cpp`), pass the parent's real latch deadline when it
     is known (wp_presentation / commit-timing in the wayland backend) instead
     of a fixed lead.
   - Measured equivalent: phase shift 6 ms, end to end 37.3 -> 26.6 ms.
   - Caveat: the best lead depends on the parent compositor's latch margin.
     The virtual KWin output needed about 8–10 ms. Real DRM KWin is
     probably smaller (render time estimate + about 1.5 ms). Measure
     on real hardware before choosing a default.
4. Tooling for that: the probe knobs `REFRAKT_PROBE_VBLANK_SHIFT_US` and
   `REFRAKT_PROBE_PRESENT_MODE` reproduce these experiments without
   rebuilding gamescope. They are bench-only and active only when
   `REFRAKT_PROBE_OUT` is set.

## Soft-fork patch, measured (2026-12-08)

`patches/gamescope/0001-*` on gamescope 3.17.1, built and installed by
`refrakt gamescope update`. Same hidden-KWin setup, 400 frames, another
agent's KWin/gamescope sharing the GPU. G>D p50 / A>D p50 in ms:

| build | nested-wp G>D | nested-wp A>D | nested-fifo G>D | nested-fifo A>D |
|---|---|---|---|---|
| stock 3.17.0 / patch with lead 0 | 20.7 | 37.3 | 20.7 | 54.0 |
| lead only (first try), 6000 us, 3 runs | 10.0 or 26.7 (random per run) | 26.6 or 43.3 | 10.0 | 43.3 |
| lead + queue drain, 6000 us (default), 5 runs | **10.0** (all runs) | **26.6** | **10.0** | **43.3** |
| lead + queue drain, 3000 us, 2 runs | 7.0 / 7.1 | 23.6 / 23.7 | 7.0 | 40.3 |

- Lead alone was bimodal per gamescope run: if one gamescope frame got
  queued in KWin at start-up, one-in/one-out per refresh kept it there
  (G>D = refresh + lead). The patch therefore also checks each present-wait:
  a frame shown more than a refresh after it was presented means a queued
  frame, and gamescope skips one wakeup to drain it. An always-on "wait for
  the previous frame before presenting" gate was tried and was worse for
  `wp` apps (A>D 48 ms).
- 3000 us was even better on the virtual output; 6000 us stays the default
  (more margin for real DRM KWin, untested). Tune at run time with
  `gamescope_nested_vblank_lead_us=N` or `gamescopectl nested_vblank_lead_us N`.
- `refrakt run` no longer passes `-r` when the refresh equals the monitor's.

## Soft-fork fallbacks, run (2026-12-09)

In a scratch HOME / XDG_CACHE_HOME with `REFRAKT_GAMESCOPE_PATCHES` pointing at
test patches (not the real one):

- Patch that applies to 3.17.0 only (context line changed in 3.17.1):
  `update --max-tags 2` -> "3.17.1: patches do not apply, trying an older tag",
  3.17.0 built and installed, state `{"use": "patched", "tag": "3.17.0"}`.
- Patch that applies to no tag: tries 3.17.1, 3.17.0, 3.16.31, then
  "falling back to stock", exit 6, state `use: stock` (an existing patched
  install is kept but no longer used; `refrakt run` resolves `gamescope`).
- `update --dry-run` only reports which tag the patches apply to (no
  submodules, build or state change).
- `refrakt install` into a scratch HOME (with and without `XDG_DATA_HOME`)
  installs `lib/refrakt/python/refrakt_gamescope.py` and the patches; the
  installed `refrakt gamescope status` lists the patch set.

3000 vs 6000 us: a rerun on the hidden KWin was attempted but the GPU was
shared with training jobs and `vkCreateDevice` failed for gamescope and the
bench app (VK_ERROR_INITIALIZATION_FAILED), so no new numbers; the default
stays 6000 us (3000 measured better on the virtual output only, 2 runs, and
leaves less margin on real DRM KWin).

## Not measured

- A real monitor / DRM KWin (not allowed on this machine while the user may be
  gaming): KWin's latch margin and therefore absolute G>D will differ.
- VRR, refresh rates other than 60 Hz, 4K output, HDR.
- A real game render time (the bench app renders in <0.1 ms; a real game's A>G
  is roughly `refresh - render time` for `wp`).
