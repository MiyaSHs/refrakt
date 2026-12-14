<!-- SPDX-License-Identifier: MIT-0 -->
# providers/motion — provider `"motion"`

`output()`: RG16F at working resolution (`ctx.color.extent`), px offset
**current -> previous** (`prev = p + motion(p)`).
`output2()`: R16F confidence 0..1 from a forward/backward consistency test
(optionally x the cell confidence, `REFRAKT_MOTION_CONF_OUT=cell`).
Both are `VK_IMAGE_LAYOUT_GENERAL`, owned by the provider.

## Backends

| | NVOF (`VK_NV_optical_flow`) | compute fallback (vendor neutral) |
|---|---|---|
| input | luma R8 at 1/2 (default) or 1/4 res | luma R16F pyramid at 1/4 (default) or 1/2 res |
| flow | grid 4 (1/2/4/8 by env), perf MEDIUM (env), fwd + bwd: 2 sessions alternating roles, or 4 fixed-role sessions with temporal hints | global motion (coarse-to-fine SAD, +-8 then +-2) + hierarchical 8x8 block matching (predictors: zero, global, parent + 4 neighbours; +-4/+-2 search; parabola sub-pixel; one 8x8 workgroup per block, SADs from shared memory), fwd + bwd |
| queue | separate OPTICAL_FLOW queue, timeline semaphores | `ctx.cmd` only |
| latency | **same frame** when the layer splits the submit (below), else one frame late (flow N-1 -> N-2 delivered at frame N) | same frame |

NVOF writes `R16G16_SFIXED5_NV`, copied (same 32-bit class) into an
`R16G16_SINT` image for `nvof_convert.comp` (no mutable-format alias).

Grid flow post-processing (both backends):
1. `cell_conf.comp` (when smoothing or `CONF_OUT=cell`): per grid cell confidence =
   fwd/bwd consistency x local texture (structure tensor of the luma over the
   matching window `max(cell, 4)` luma px, contrast-normalised, energy
   `sqrt(lmin + 0.1 lmax)` -> smoothstep(TEX_LO, TEX_HI)) x NVOF cost (forward,
   `1 - cost / COST_SCALE`). Also accumulates the confidence-weighted global
   motion of confident cells (subsampled, fixed point).
2. `motion_smooth.comp` (smoothness prior): `v' = mix(avg, v, c)`, avg = mean of
   the 5x5 (7x7 for grid <= 2) neighbourhood weighted by cell confidence and luma
   similarity, itself with weight c, plus the global motion with weight 0.05 (it
   only wins where no confident neighbour exists, e.g. large flat areas). Cells
   with c > 0.98 are untouched. Applied to fwd and bwd grids, so the final
   consistency test sees the smoothed pair. This targets the ~10 px garbage NVOF
   vectors on flat/black areas.
3. `final.comp`: edge-aware upsample (best of 4 nearest grid vectors by 3x3 luma
   SAD, chosen once per luma pixel) to working resolution + consistency confidence
   (`1 - |f+b|^2 / (0.01(|f|^2+|b|^2) + 0.5)`).

Depth-edge dilation is NOT done here (depth of this frame is computed after
motion): `taa` / `stabilize` take the motion of the nearest-depth pixel of the
3x3 neighbourhood when the `depth` provider is live (effects/temporal, param
`depth_dilate`, env `REFRAKT_TEMPORAL_DEPTH_DILATE=0|1`). `accumulate` already
dilates inside FSR2's reconstruct pass.

Scene cut (`scene_cut` provider `scalar() > 0.5`): history reset, motion 0, confidence 0.

Backend: **`auto` by default** (2026-12-10, real-GT sweep in docs/motion-results.md): same-frame
NVOF at perf `fast` while (1) the device has NVOF, (2) the host splits the frame submit (else NVOF
would be one frame late, which is worse than zero motion on fast pans), and (3) its measured
same-frame stall p95 (last 240 frames, two 120-frame windows over) stays <= min(`auto_max_stall_ms`
4, `auto_stall_frac` 0.25 x frame interval), i.e. ~1 ms at 240 Hz, 4 ms at 60 Hz. Otherwise compute
for the rest of the session (`auto_probe_s` re-probe exists but is off: it hangs the gamescope hook).
`[provider.motion] backend = compute|nvof|auto|engine-reproject` in refrakt.ini or
`REFRAKT_MOTION_BACKEND` (env wins). The layer only applies the NVOF device patch when nvof/auto
is chosen, so switching needs an app restart. `REFRAKT_MOTION_LUMA_DIV=2|4` (unset: NVOF 2, compute 4).

**Injector mode, engine-reproject** (`backend = engine-reproject`; automatic for Source engine
processes under Proton (`gmod.exe`, `hl2.exe`, ...) when the backend is unset/`auto`; native Linux
builds such as `tf_linux64` only when set explicitly, see docs/injector.md): the layer (`layer/src/injector.cpp`, `cam_logic.h`)
wraps this provider. It finds the game's camera view-projection matrix in the vertex shader
constants of the main depth pass (Source `cViewProj` c8-c11 / `cModelViewProj` c4-c7, read from
DXVK's constant buffers on the CPU, see `docs/injector.md`), reprojects the engine depth of this
frame into the previous camera (`layer/shaders/engine_motion.comp`) and writes exact camera motion
(same RG16F px convention, confidence 1). Pixels whose predicted previous depth disagrees with the
previous frame's depth by more than 2 % (moving / skinned objects, disocclusions) take this
provider's optical flow (`engine_fallback = on|off`, `REFRAKT_MOTION_ENGINE_FALLBACK`); frames
without a camera fall back to it entirely. `engine_tolerance` / `REFRAKT_MOTION_ENGINE_TOL`
sets the relative depth tolerance. `engine_jitter = on` (`REFRAKT_MOTION_ENGINE_JITTER`) with
`engine_jitter_phases = 8` adds sub-pixel camera jitter (viewport shift on main-view 3D draws;
changes the game's rendering, single-player only, default off); the motion stays unjittered and
the offset reaches effects as `FrameContext::jitter` (docs/injector.md, "Camera jitter").

`final.comp` zeroes vectors on textureless pixels (3x3 luma range < 1/64)
unless forward/backward agree (confidence > ~0.35): NVOF returned arbitrary
~10-30 px vectors there (vkcube background: mean 21 px -> 0.8 px).
Compute fallback at 1080p (RTX 5060 Ti, vkcube): ~0.34 ms at 1/4, ~0.6 ms at 1/2.

## Environment (A/B switches; read at provider init)

| variable | values (default) | effect |
|---|---|---|
| `REFRAKT_MOTION_BACKEND` | `auto` \| `nvof` \| `compute` | backend |
| `REFRAKT_MOTION_LUMA_DIV` | `2` \| `4` (NVOF 2, compute 4) | luma resolution |
| `REFRAKT_MOTION_NVOF_GRID` | `1` \| `2` \| `4` \| `8` (4) | NVOF output grid; only sizes in `VkPhysicalDeviceOpticalFlowPropertiesNV::supportedOutputGridSizes` (RTX 5060 Ti: 1, 2, 4), else 4 + warning |
| `REFRAKT_MOTION_NVOF_PERF` | `slow` \| `medium` \| `fast` (auto: fast, nvof: medium) | NVOF performance level; ini `nvof_perf` |
| `REFRAKT_MOTION_AUTO_MAX_STALL_MS` / `_STALL_FRAC` / `_PROBE_S` | float (4 / 0.25 / 0) | auto rule; ini `auto_max_stall_ms`, `auto_stall_frac`, `auto_probe_s` |
| `REFRAKT_MOTION_NVOF_HINT` | `0` \| `1` (0) | 1: 4 fixed-role sessions, NVOF temporal hints on (external hint images not used) |
| `REFRAKT_MOTION_NVOF_COST` | `0` \| `1` (0) | 1: cost output (R8_UINT/R32_UINT) of the forward sessions feeds the cell confidence |
| `REFRAKT_MOTION_NVOF_COST_SCALE` | float (128) | cost that maps to confidence 0 (uncalibrated) |
| `REFRAKT_MOTION_SAMEFRAME` | `0` \| `1` (1) | same-frame NVOF when the layer offers the split |
| `REFRAKT_MOTION_SMOOTH` | `0` \| `1` (NVOF 1, compute 0) | smoothness prior (`motion_smooth.comp`) |
| `REFRAKT_MOTION_TEXCONF` | `0` \| `1` (1) | texture energy in the cell confidence |
| `REFRAKT_MOTION_CONF_OUT` | `consistency` \| `cell` (consistency) | `cell`: output2 also x cell confidence |
| `REFRAKT_MOTION_TEX_LO` / `_HI` | float (0.008 / 0.03) | texture energy smoothstep edges |

What is active is logged (`motion: NVOF backend, luma ..., grid, perf, hints, cost,
same-frame, smooth, texconf, conf_out`, then `motion: active: nvof, same-frame
motion` / `one frame late` on every change) and readable with
`refrakt::motion::queryStatus(dev, MotionStatus&)` (backend, lumaDiv, gridPx, perf,
hints, cost, sameFrame, smooth, texConf, cellConfOut, frames, ofExecMs, stallMs).
Every 120 frames: `motion: NVOF WxH grid G perf: OF exec X ms, same-frame stall Y ms`
(GPU timestamps; OF exec on the OF queue, stall = frame queue from luma done to the
OF result copied) and, from the layer, `same-frame motion split: ... us/frame` (CPU).

Costs at 1080p (RTX 5060 Ti, vkcube, GPU shared with a depth training run, so noisy):
- compute fallback ~0.34 ms at 1/4, ~0.6 ms at 1/2.
- NVOF grid 4 medium, fwd+bwd: 2.0-2.9 ms on the OF engine (outliers to 7 ms under load);
  fast: 0.5-1.3 ms. Same-frame stall of the frame queue: ~OF exec + 0.2-1 ms
  (medium 2.9 ms typ., fast 0.7-1.8 ms). CPU of the split: ~37 us/frame (extra
  vkQueueSubmit + OF submit; ~150-600 us with validation layers).
- cell confidence + smoothing at grid 4: ~0.05 ms (frame queue).

## Layer hooks (`include/refrakt/motion/motion_layer.h`)

1. `vkCreateDevice`: `DeviceCreatePatch::apply()` adds `VK_NV_optical_flow`
   (+ `VK_KHR_format_feature_flags2`, `VK_KHR_synchronization2`,
   `VK_KHR_timeline_semaphore` when listed), enables the `opticalFlow` and
   `timelineSemaphore` features (widening an existing
   Vulkan12 / KHR feature struct in place, else prepending its own) and one
   extra queue on the family with `VK_QUEUE_OPTICAL_FLOW_BIT_NV` (dedicated
   family preferred; extra index if the app already uses that family). Retry
   with the original create info if the patched call fails (`markFallback()`).
2. After success: `onDeviceCreated(dev, phys, instance, nextGipa, nextGdpa,
   setDeviceLoaderData, &patch)` — required for **both** backends (it builds
   the provider's function table from the next layer's `vkGetDeviceProcAddr`).
3. `vkDestroyDevice`: `onDeviceDestroyed(dev)` after providers are destroyed.
4. Per frame: `beginFrame(dev, splitAvailable)` on the recording thread before
   `Chain::recordFrame`; around the submit of the command buffer that contains
   the providers: `collectSubmitSync(dev, s)`; if `s.preCommandBuffers` is not
   empty, submit the pre part `[layer copy-in cmd, s.preCommandBuffers...]`
   (waits: app semaphores + `s.preWait*`, signals `s.preSignal*`, timeline values)
   then `afterPreSubmit(dev, ok, s)` (submits the OF job, appends its wait to
   `s.wait*`); then the main submit with `s.wait*`/`s.signal*` -> `afterSubmit(dev, ok)`
   (submits one-frame-late OF work). If the layer never collects (3 frames in a
   row), the provider switches to the compute fallback.

Same-frame timeline (frame s): pre_s (copy-in, luma prologue: writes lumaL0/ofLuma
of slot s&1; waits ofTL >= s-1 if a job of s-1 ran) signals mainTL = s -> OF_s
(waits mainTL >= s; fwd + bwd) signals ofTL = s -> main_s (waits ofTL >= s; copy,
convert, cell_conf, smooth, final, then effects). One-frame-late: main_s waits
ofTL >= s-1, consumes OF_{s-1}, writes luma, signals mainTL = s; OF_s is submitted
after it.

The layer offers the split on the compute copy path (the chain works in place on
`ctx.color`, which copy-in wrote in the pre part) with one swapchain per present;
CoreDirect and multi-swapchain presents run one frame late.

Post mode (gshook, `librefrakt_gamescope.so`) has NVOF only with gamescope
soft-fork patch 0008 and backend `nvof`/`auto`: gamescope then asks the hook to
patch its `vkCreateDevice` (`refrakt_gs_patch_device`, same `DeviceCreatePatch`),
and its composite submit carries the provider's timeline waits/signals
(`RefraktGsSync`, then `refrakt_gs_submitted` -> `afterSubmit`). Same-frame by
default: inside `refrakt_gs_process` the hook submits `[copy-in, luma prologue]`
on gamescope's queue (waiting on the game layer's acquire point, with the queue
family ownership acquire/release of the imported image), calls `afterPreSubmit`,
and hands the OF wait to gamescope's composite submit. `REFRAKT_MOTION_SAMEFRAME=0`
-> one frame late (no extra submit). Logged as `gamescope hook: NVIDIA optical flow
same-frame ...` / `one frame late ...`. An older gamescope (patch 0002 only) keeps
the compute fallback.

Harness (driving `MotionProvider` outside the layer): to get same-frame motion,
call `beginFrame(dev, true)` before `record()`, make sure `ctx.color` already holds
the frame when the pre part runs (upload it in an earlier submit or prepend your
upload cmd to the pre submit), and do the collect -> pre submit -> afterPreSubmit ->
main submit -> afterSubmit sequence above on one queue of `ctx.queueFamily`. With
`beginFrame(dev, false)` (or without beginFrame) the NVOF result of frame N is the
flow N-1 -> N-2.

Providers are destroyed with the frame queue idle (layer's responsibility);
the destructor waits (bounded, 2 s) for its own OF-queue work.
