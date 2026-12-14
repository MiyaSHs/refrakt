<!-- SPDX-License-Identifier: MIT-0 -->
# refrakt-ngx-helper: refrakt's own NVIDIA NGX helper

On 2026-12-14 the user decided that refrakt should ship its own helper and stop
depending on the external DLSS5VKLayer project's `dlssnr-helper`.
`refrakt-ngx-helper.exe` is one Windows program (MSVC ABI, built with clang-cl
and xwin). It runs under Wine with the driver's Wine NGX core
(`/usr/lib/nvidia/wine/_nvngx.dll`), dxvk-nvapi, DXVK dxgi and vkd3d-proton
(all taken from an installed Proton). It hosts every NGX feature that refrakt
drives from Linux.

| feature | NGX id | DLL (nvidia-files store) | API | state |
|---|---|---|---|---|
| Frame Warp (`latewarp`) | 15 | `nvngx_latewarp.dll` | Vulkan | **works**: every `refrakt-lw-helper.exe` mode, same code, same `lw_protocol.h` v1; `--selftest` 8/8 evaluates, 0.08 ms GPU at 1280x720 |
| DLSS 5 / Neural Rendering (`dlssnr`) | 16 | `nvngx_dlssnr.dll` 310.9.16.0 | D3D12 (Vulkan kept as a probe) | **blocked**: the feature loads and reports `DLSSNR.Available=1`, but `CreateFeature` returns `0xBAD0000B UnableToInitializeFeature` on every route tried (see below) |

Sources:
- `effects/ngxhelper/helper/ngx_helper.cpp` (DLSSNR side; it includes `effects/framewarp/helper/lw_helper.cpp` with its `main` renamed)
- `effects/ngxhelper/include/nx_protocol.h` (the DLSS 5 protocol)
- `effects/ngxhelper/helper/build.sh` (writes `build/ngx-helper/refrakt-ngx-helper.exe`, plus a copy named `refrakt-lw-helper.exe`)
- `cli/refrakt_ngx.py` (`refrakt ngx-helper setup|start|stop|status|config|exec`)

## Clean-room rule

Nothing from DLSS5VKLayer(-Plus) or from the installed `dlssnr-helper` was
read, opened or copied. The DLSSNR interface used here comes only from:
- the public NGX SDK headers: the generic entry points, `NVSDK_NGX_Parameter`, and the D3D12/Vulkan/CUDA init and create calls;
- strings and the export table of the user's own `nvngx_dlssnr.dll` and of the driver's `_nvngx.dll`:
  - the feature-name table `dldenoiser … latewarp, dlssnr` gives ids 15 and 16;
  - the parameter names `DLSSNR.Color`, `.Output`, `.Depth`, `.MVec`, `.Backbuffer`, `.UI`, `.UIAlpha`, `.ControlMask`, `.BidirectionalDistortionField`, `<Res>SubrectBaseX/BaseY/Width/Height`, `.DepthInverted`, `.Enabled`, `.Width`, `.Height`, `.Hint.Render.Preset`, `.Intensity`, `.LocalToneStrength`, `.LocalStructureStrength`, `.SkinStructureStrength`, `.MaskBlendMode`, `.MVecScaleX/Y`, `.Reset`, `.ScalingRatio`, `.Style`, `.UICorrection`, `.UseAutoMask`, and the callbacks `DLSSNRComputeScalingRatioCallback` / `DLSSNRGetStatsCallback`;
- the DLL's own NGX log;
- experiments.

The DLL has **no** exposure, sharpness, pass-count or optical-flow
parameter. refrakt therefore treats `passes` as chained evaluations (one
feature per pass), `sharpness` as refrakt-side, and motion as refrakt's own
motion vectors (`DLSSNR.MVec`). It never uses NVIDIA optical flow inside the
helper.

## Prefix and supervision

- `refrakt ngx-helper setup` creates `~/.cache/refrakt/ngx-pfx/pfx` (`wineboot -u`) automatically on first start. It copies the core, nvapi64, DXVK (dxgi/d3d11/d3d10core) and vkd3d-proton (d3d12/d3d12core) from the first Proton that has all of them (`REFRAKT_NGX_PROTON` overrides this), copies the helper exe, and symlinks the newest `dlssnr` / `latewarp` DLLs from the nvidia-files store. Nothing is committed and nothing is copied out of games.
- `start` launches `--nr-serve` with its channel in `/tmp/refrakt-$UID/ngx` (`nr.shm`, the `nr.req` / `nr.done` FIFOs, `helper.pid`). It waits until the header says `ready` or `failed` and prints `helper started (pid N)` (the line refraktd's Dlss5Agent already parses), or `already running`. The helper proves the model by creating the feature once at 256x256 before it reports ready. Today it therefore fails fast with "DLSSNR feature create failed".
- NGX init under Wine needs a display (`PlatformError` without one), so `start` keeps the session's display; the helper opens no window. Tests run it under `tools/lib/hidden-display.sh`.
- Log: `~/.local/state/refrakt/ngx-helper.log`. `REFRAKT_NGX_WINEDEBUG` and `REFRAKT_NGX_NVAPI_LOG=info` are for diagnostics.

## nx_protocol v1 (DLSS 5)

- Magic `RNX1`. The shm file has a 64 KiB header followed by regions for colour, answer (each W·H·8), depth (W·H·4) and mvec (W·H·8), up to 3840x2160.
- One request runs at a time: the client fills `req` and the regions, then writes a 24-byte `NxMsg` into `nr.req`. The helper evaluates, fills `ans` (result, GPU/CPU µs, evaluation count) and answers on `nr.done`.
- Settings travel with every request: style, preset, auto mask, passes, intensity, tone, structure and skin.
- The header carries the state, a heartbeat, a status text, the GPU name, DLSSNR availability, and fields for exported GPU slots. The slots are unused on the D3D12 path: CPU shm is the transport because refraktd, not the game, starts the helper, so `pidfd_getfd` zero-copy, which needs an ancestor, does not apply.
- Both sides open both FIFOs read/write, so neither open blocks.

## Why DLSSNR does not create yet (findings)

All runs below were offline, on a hidden display, muted, in capped scopes,
with about 4.5 GB VRAM free, on an RTX 5060 Ti with driver 620.85.02 and
`nvngx_dlssnr.dll` 310.9.16.

1. **Vulkan:** `NVSDK_NGX_VULKAN_Init_Ext2` succeeds and the snippet loads (`Available=1`, `FeatureInitResult` Success, min driver 615.0). `CreateFeature1(16)` then returns `UnableToInitializeFeature` within about 1 ms, before the snippet logs anything about the feature.
   - The snippet's Vulkan init never logs `InitCommon m_pDevice`, whereas latewarp's does.
   - Varying these made no difference: PerfQualityValue, ScalingRatio, create flags, `DLSSNR.Width/Height`, the app id (NVIDIA's sample id, or the id embedded in the snippet), and project-id init with engine types 0, 1 and 2.
   - The per-feature extension query (`NVSDK_NGX_VULKAN_GetFeature{Instance,Device}ExtensionRequirements`) answers `0xBAD00012`, i.e. nothing is reported.
   - Reading: the Vulkan path of this snippet build is not live.
2. **D3D12 through vkd3d-proton** (the snippet's D3D12 path is complete in its strings):
   - Init succeeds, and the snippet logs `InitCommon` and loads its cubins.
   - CreateFeature still returns `UnableToInitializeFeature` in about 1 ms.
   - The NvAPI trace shows the likely cause: the snippet asks for **`NvAPI_D3D12_CreateCuModule`**, which dxvk-nvapi reports as *not implemented*. This holds for every installed build: GE-Proton11-11 v0.9.2-94, Proton Experimental v0.9.3-28 and proton-cachyos. That build implements only the `CreateCubinComputeShader*` family (enough for latewarp).
3. **CUDA (`NVSDK_NGX_CUDA_*`):** the snippet and the core export it, but no Wine `nvcuda.dll` here works with system Wine 11.23. The Proton nvidia-libs ship old-style `.dll.so` builds, and the PE `nvcuda.dll` stubs have no unix side. So the CUDA route is not testable yet.

The external helper evidently gets DLSSNR running somehow. How it does so
could only be learned from its source, which the clean-room rule forbids, so
this was not looked at.

Routes left:
- Implement `NvAPI_D3D12_CreateCuModule` / `CreateCuFunction` / `LaunchCuKernelChain` in dxvk-nvapi on top of vkd3d-proton (`VK_NVX_binary_import`, which winevulkan already thunks). This is upstream work, MIT-licensed, and the most promising route.
- Use a Wine `nvcuda` that matches the system Wine, for the CUDA route.
- Use a newer snippet whose Vulkan path is live.

Until one of these works, the DLSS 5 effect keeps the external helper:
`helper = 0` (auto) resolves to external, and `helper = 1` (refrakt) shows a
status line and passes the image through. Offline evaluation (`--nr-eval`),
image/ms comparison against the external helper and the latency measurement
are **not done**, because there is no output to compare.

## Convergence with lw_protocol

The Frame Warp layer integration (the framewarp-layer agent) keeps using
`lw_protocol.h` v1 and `refrakt-lw-helper.exe --serve`. The unified exe
answers that protocol unchanged, and `build.sh` also installs it under the old
name.

Plan:
1. Point `refrakt framewarp` at `refrakt-ngx-helper.exe` and the `ngx-pfx` prefix. Today framewarp still has its own prefix under `~/.cache/refrakt/framewarp`.
2. Once DLSSNR runs, serve both features from one process with one NGX init per API.
3. Merge the two headers into one channel family (`/tmp/refrakt-$UID/ngx/{nr,lw}.*`), keeping lw's exported Vulkan slots and adding GPU slots to nx (the `kReqGpuSlots` flag and `slot*` fields are reserved for this).

## Commands

```sh
effects/ngxhelper/helper/build.sh                 # needs ~/.cache/refrakt/xwin (as the lw helper)
refrakt ngx-helper setup | start | stop | status [--json] | config
refrakt ngx-helper exec -- --nr-probe --size 1280x720           # caps + create
refrakt ngx-helper exec -- --nr-eval a.ppm b.ppm --out DIR      # offline frames (once create works)
refrakt ngx-helper exec -- --nr-vkprobe | --nr-cudaprobe        # the other APIs (experiments)
refrakt ngx-helper exec -- --selftest                           # Frame Warp (lw_helper modes)
```
