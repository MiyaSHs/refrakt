<!-- SPDX-License-Identifier: MIT-0 -->
# Cross-vendor depth inference: the Vulkan backend

Status 2026-12-14. Goal: run the depth model (DA2-S, ViT-S/14 + DPT head) in refraktd
without CUDA/TensorRT, at a speed close to TensorRT on NVIDIA, and on recent AMD (RDNA)
and Intel (Arc) GPUs. Selected with `REFRAKT_DEPTH_PROVIDER=vulkan|tensorrt|cuda|auto`
(or `refraktd --provider ...`).

## Summary

- **Done:** a hand-written Vulkan 1.3 compute backend (`daemon/src/vk_depth.cpp`,
  `daemon/shaders/vkd_*.comp`). It reads the weights from the same ONNX at load time and
  keeps the wire protocol unchanged. Frames are imported zero-copy from the provider's
  opaque-fd buffer, and the backend has no CUDA dependency. Output matches ORT CPU to
  ≤0.8 % of the depth range (max) and ~0.02 % (mean).
- **Speed on the RTX 5060 Ti:** after the second optimisation round (on-GPU range, one
  submit, level-scheduled barriers) Vulkan takes 0.95x its earlier time and is still 1.63x
  slower than TensorRT fp16 at 518x294 and 1.51x at 392x224 (interleaved A/B; see "Second
  round"). Accuracy on the eval subset equals TRT and ORT CPU (combined AbsRel 12.57 / 12.55 /
  12.56 %). **TensorRT stays the NVIDIA default.** `auto` = TensorRT/CUDA when
  ORT loads and a CUDA device exists; with no CUDA device (AMD/Intel) it tries Vulkan before
  ORT CPU.
- **Recommendation per vendor:** NVIDIA uses TensorRT (Vulkan as the no-CUDA fallback).
  AMD RDNA and Intel Arc use this Vulkan backend with KHR cooperative matrix, falling back
  to the FMA path. ORT MIGraphX and OpenVINO are not worth their install or interop cost
  for this one small model (see below). **AMD and Intel are untested: no hardware here.**
- **AMD/Intel wiring:** AI depth counts as available when `refraktd --providers` reports
  `vulkan` available with cooperative matrix. FMA-only GPUs show "available (slow)" with the
  measured ms (`refrakt gpu --measure`) and stay off by default. install.sh enables refraktd
  there (no CUDA/TensorRT download); `refrakt depth-model` works; the panel notes "AI depth via
  Vulkan (experimental on AMD/Intel: untested hardware)".

## Survey (step 1)

Criteria: licence, op coverage for DA2-S, fp16/coopmat, zero-copy with a Vulkan frame,
expected speed.

| Option | Licence | Fit for DA2-S | fp16 / coopmat | Zero-copy | Verdict |
|---|---|---|---|---|---|
| ncnn (Tencent) | BSD-3 | Needs pnnx conversion; ViT attention via generic ops; no fused flash attention | fp16 storage/arith; coopmat GEMM in recent versions (not checked in detail) | Own VkDevice/allocator; importing an external fd needs patching | Plausible portable route, but a second conversion step and its own device; speed on ViT unproven. Arch `ncnn` 18 MB |
| MNN (Alibaba) | Apache-2.0 | Converter from ONNX, Vulkan backend weaker than its OpenCL/CUDA ones | fp16; no coopmat path known | No external memory import | No |
| IREE | Apache-2.0 + LLVM exc. | Full ONNX via torch-mlir/onnx import, compiles to Vulkan SPIR-V | coopmat codegen exists (mainly AMD/NV tuned for big GEMMs) | HAL can import external buffers, but plumbing is heavy | Strong compiler, big toolchain (LLVM) to ship or AOT-compile per target; deferred |
| ORT WebGPU EP (Dawn) | MIT (+ Dawn BSD-3) | Op coverage OK for ViT | fp16 yes; no coopmat via WebGPU | Dawn owns the device; no fd import | Too far from the metal; no |
| Kompute | Apache-2.0 | Only a thin Vulkan wrapper; we would write every kernel anyway | n/a | yes (it's just Vulkan) | Adds nothing over raw Vulkan |
| ggml-vulkan (llama.cpp) | MIT | LLM-centric; conv/DPT ops partial. vision.cpp (MIT) runs DA2 on ggml | coopmat1 + NV coopmat2 GEMMs, good | Own device/buffers | Best reference for kernels; adopting means a ggml graph rebuild of DA2 + its runtime; kept as a reference |
| **Hand-written Vulkan (chosen)** | MIT-0 (ours) | Exactly DA2-S: 12 ViT blocks + DPT, fixed shapes | KHR coopmat 16x16x16 fp16→fp32, optional NV coopmat2, FMA fallback | Imports the provider's opaque-fd buffer directly | Small (~1.5 k lines + 8 shaders), no third-party code, full control of fusion |

Why hand-written: the network is fixed and small (2 graph shapes). The work is ~15 kernels
of 4 kinds: GEMM with fused epilogues, flash attention, LayerNorm and resize/patch. With
fixed shapes we can fold layers (proj+ConvTranspose into one GEMM with a pixel-shuffle
store, projection before upsampling, head resizes fused into conv loads, the 1x1 head conv
fused into the 3x3's epilogue). A general runtime would not do these folds. It also keeps
the zero-copy import trivial and adds no dependency.

## Vendor-specific routes (course correction 2)

refraktd already loads ONNX Runtime, so a vendor EP is the "cheap" path in code size.
Install sizes were checked with pacman on Arch (2026-12-14):

| Route | What Arch needs | Size | GPU coverage | Frame sharing |
|---|---|---|---|---|
| ORT + MIGraphX EP (AMD) | `onnxruntime-opt-rocm` (27 MB) pulls `rocm-hip-sdk` + `migraphx` | **~26.7 GB installed** (miopen-hip 8.3 GB, composable-kernel 3.8 GB, hipblaslt 2.9 GB, rocblas 1.1 GB, migraphx 0.33 GB, ...) | ROCm officially supports only some RDNA2/3/4 SKUs; consumer cards are often "works with HSA_OVERRIDE" | Vulkan opaque fd → `hipImportExternalMemory` (HIP mirrors CUDA's external memory API), then IOBinding. Not tried here |
| ORT ROCm EP | same stack | same | — | The ROCm EP is deprecated in favour of MIGraphX in recent ORT (from memory, not verified against the 1.32 release notes) |
| ORT + OpenVINO EP (Intel) | No Arch package of ORT with the OpenVINO EP: we would ship the PyPI `onnxruntime-openvino` wheel's libs. `openvino` 122 MB + `openvino-intel-gpu-plugin` 38 MB + `intel-compute-runtime` | ~0.2–0.3 GB | Arc (Xe-HPG), Xe2, iGPUs | No Vulkan import in OpenVINO; the GPU plugin can wrap OpenCL/Level Zero buffers (remote tensors). Vulkan→Level Zero needs an external-memory import in Level Zero (exists as an extension) or a host copy (~0.6 MB RGBA per frame at 518x294, fine at 60 fps but adds latency) |
| Vulkan backend (this) | nothing beyond the Vulkan driver | ~0.3 MB in refraktd | Any Vulkan 1.3 + fp16 GPU; coopmat on RDNA3+, Arc, NVIDIA Turing+ | Native (same as the CUDA path's import, minus CUDA) |

Recommendation:
- **NVIDIA:** TensorRT fp16 (fastest measured). Vulkan is the fallback when the CUDA/TRT
  runtime is missing, e.g. a slim install.
- **AMD RDNA3/4:** the Vulkan backend with KHR cooperative matrix (RADV exposes it on
  RDNA3+ via WMMA). MIGraphX would probably be faster per op, but 27 GB of ROCm and narrow
  card support are a poor trade for a 1–3 ms model. Revisit if someone with RDNA hardware
  measures Vulkan at more than ~2x MIGraphX.
- **AMD RDNA2 and older:** the Vulkan FMA path (no coopmat): correct but slow (22 ms at
  518 on the NVIDIA card; RDNA2 is untested).
- **Intel Arc:** the Vulkan backend (ANV exposes KHR cooperative matrix on Xe-HPG / Xe2).
  OpenVINO is a reasonable second option (small install), mainly if Vulkan underperforms on
  Arc; it needs the host-copy or Level Zero interop work.

**Verified here:** NVIDIA RTX 5060 Ti, driver 620.85, all three Vulkan paths (coopmat,
coopmat-acc16, FMA) and the optional NV coopmat2 GEMM. **Not verified:** any AMD or Intel
GPU, the MIGraphX/OpenVINO routes (only package sizes were checked), and whether RADV/ANV
accept subgroup size 32 for the coopmat shaders. RDNA defaults to wave64, and the shaders
ask for 32 via subgroup-size-control. If a driver refuses, the backend falls back to the
FMA path.

## Design

- **Device:** Vulkan 1.3 with `shaderFloat16`, 16-bit storage, a compute-only queue,
  `VK_KHR_external_memory_fd`, and subgroup-size-control (subgroup 32).
  - Optional `VK_KHR_cooperative_matrix` (16x16x16 fp16→fp32) and
    `VK_EXT_shader_atomic_float`, used for split-K.
  - Optional `VK_NV_cooperative_matrix2`, opt-in only.
  - Pick a device by UUID (the client's), `REFRAKT_VK_DEVICE`, or the first discrete GPU.
- **Weights:** `onnx_lite.cpp` (a minimal protobuf reader) loads the HF-style export
  (`refrakt-depth-*.onnx`) and the official-naming DA2 export (`depth-anything-v2-small.onnx`:
  `pretrained.*` / `depth_head.*`, fused qkv, an NCHW pos grid, decomposed LayerNorm; names
  mapped by `officialName()`, output layers traced from the graph).
  - Anonymous MatMul weights are found via their node names.
  - The pos-embed grid is resized with the model's own cubic Resize (a=-0.75, half_pixel).
  - Everything is stored once in one fp16 weight arena (biases and layer scales in fp32).
- **Activations:** one arena. The residual stream is fp32; everything else is fp16.
- **Kernels:**
  - `vkd_gemm`: 128 threads, double-buffered smem, BK=32. Operand modes: dense, conv NHWC,
    or conv over an align_corners bilinear upsample. Fused epilogues: bias, ReLU, exact-erf
    GELU, layer-scale residual into fp32, 1 or 2 fp16 residuals, pixel-shuffle store, and
    the 1x1 head conv. Split-K accumulates with fp32 atomics, either directly into the
    residual stream or via a workspace plus an epilogue pass (which also clears the
    workspace for the next split GEMM, so no fill dispatch).
  - `vkd_attn`: flash attention per head and 32 queries (2 subgroups). K/V blocks of 64
    are prefetched to registers. S/P/PV share one smem area; online softmax uses exp2.
  - Others: LayerNorm, patch im2col (with the source→model bilinear resize and ImageNet
    norm), resize, min/max, and `vkd_norm`: the RangeTracker update (same temporal smoothing as
    CUDA, state in a 32-byte buffer) plus the normalise to fp16 0..1.
- **Per frame:** one submit of `cmdIn` (slot copy), the pre-recorded network (140 dispatches,
  120 barriers at 518x294) and `cmdOut` (range update + normalise straight into the client's
  imported buffer, then copies of the range state and the raw depth into a host buffer). No
  mid-frame host round trip. The far ratio is computed on the CPU from the previous frame's
  raw depth while the GPU runs (one frame late, same smoothing).
- **Barriers:** each op knows the activation ranges it reads and writes; ops are grouped
  into dependency levels (RAW/WAW/WAR) with one barrier per level, so independent ops
  (e.g. the four reassemble branches and early fusion convs) share a barrier.
- **Capability field:** `refraktd --providers` prints
  `{"providers":[{"name":"tensorrt","available":..,"detail":..},{"name":"cuda",..},{"name":"vulkan",..},{"name":"cpu",..}],"auto":"tensorrt"}`.
  The vulkan entry adds `path` (`vulkan-coopmat` / `vulkan-fma`), `coopmat`, `vendor`
  (`nvidia`/`amd`/`intel`/hex id) and `device`. `refraktd --providers --measure` also runs the
  model 10 times and adds `ms` and `ms_size` (or `ms_error`); the CLI caches it per
  binary+model in `~/.cache/refrakt/vulkan-depth-ms.json`. Tests mock it with
  `REFRAKT_PROVIDERS_JSON` (+ `REFRAKT_GPU_VENDOR`).
  HELLO_ACK's `provider` is one of `vulkan-coopmat`, `vulkan-coopmat-acc16`,
  `vulkan-coopmat2` or `vulkan-fma` (TRT/CUDA names unchanged).

Env knobs:
- `REFRAKT_VK_COOPMAT=0`: force the FMA path.
- `REFRAKT_VK_ACC16=1`: fp16 accumulators.
- `REFRAKT_VK_SPLITK=N`: target workgroups for split-K (0 = off).
- `REFRAKT_VK_CM2=1`: NV coopmat2 GEMM.
- `REFRAKT_VK_PROFILE=N`: per-op timing with N repeats.
- `REFRAKT_VK_TILE`, `REFRAKT_VK_CM2_TILE`: tile experiments.
- `REFRAKT_VK_DEVICE`: device selection.
- `REFRAKT_VK_NO_SCHED=1`: one barrier per op instead of dependency levels.
- `REFRAKT_VK_DUMP_LEVELS=1`: print the level schedule (with `-v`).
- `REFRAKT_VK_LN_FUSE=1`: LayerNorm fused into the qkv/fc1 GEMM load (off: slower).

## Results (RTX 5060 Ti, trainer paused, interleaved A/B)

Each figure is a median of 2 rounds x 300 iterations. Wall time per frame in `refraktd --bench`
covers upload, inference, range and normalise for both providers.

| Model | Vulkan coopmat p50 / p90 | TensorRT fp16 p50 / p90 | Ratio |
|---|---|---|---|
| refrakt-depth-v11, 518x294 | 4.16 / 4.27 ms | 2.50 / 2.59 ms | 1.66x |
| refrakt-depth-fast, 392x224 | 2.75 / 2.84 ms | 1.94 / 2.02 ms | 1.42x |

Variants were run in a separate session with a slower baseline (default 5.19 ms at 518 /
3.46 ms at 392):
- acc16: −4 % at 518, ±0 at 392.
- split-K off: +3 % at 518, +21 % at 392.
- NV coopmat2 GEMM: +26 % (slower).
- FMA path (no coopmat): 22.6 ms at 518, 13.6 ms at 392.

Per-op GPU time at 518 (20-repeat profile, sum of ops 3.6 ms):

| Op (x12 layers) | ms | TFLOP/s |
|---|---|---|
| attention | 0.65 | 17 |
| fc2 (split-K) | 0.50 | 22 |
| fc1 (+GELU) | 0.46 | 24 |
| qkv | 0.36 | 23 |
| o-proj (split-K) | 0.24 | 11.5 |
| LayerNorms | 0.17 | — |
| head conv2+conv3 | 0.25 | 11 |
| head conv1 | 0.16 | 11.5 |
| DPT neck/fusion (~40 small ops) | ~0.6 | 5–20 |

The gap to wall time (~0.5 ms) is barriers between ~110 dependent dispatches plus the host
round trip for the range.

Optimisation log:
- Split-K: 5.3 → 5.2 ms at 518 and 4.2 → 3.5 ms at 392 (same-session baselines).
- Attention: 0.95 → 0.65 ms, from 2-subgroup workgroups (2x the workgroups),
  register-prefetched K/V and in-place P.
- BK=64: slower. NV coopmat2 workgroup GEMM: slower than the KHR subgroup kernel on this
  driver.

**Parity vs ORT CPU fp32** (normalised to the reference's range, max / mean / p99):

| Image | v11 coopmat | v11 FMA | fast coopmat | fast FMA |
|---|---|---|---|---|
| photo-a | 0.39 / 0.023 / 0.067 % | 0.33 / 0.019 / 0.070 % | — | — |
| photo-b | 0.49 / 0.005 / 0.047 % | 0.46 / 0.011 / 0.060 % | 0.57 / 0.022 / 0.10 % | 0.79 / 0.020 / 0.08 % |
| m | 0.55 / 0.017 / 0.053 % | 0.31 / 0.014 / 0.048 % | 0.13 / 0.024 / 0.07 % | 0.13 / 0.035 / 0.09 % |

These errors are fp16-level, orders of magnitude below the eval differences between model
versions; the eval subset confirms it (second round below). After the second round: DA2-S
official 0.42 %, v11 0.52 %, fast@392 0.65 % max (photo-b).

**Server / zero-copy:** a separate refraktd on its own socket
(`REFRAKT_DEPTH_PROVIDER=vulkan`) passed `stress_depthd --vk` with 40 cycles over the
opaque-fd transport: 77 HELLOs, 739 frames ok, re-HELLO/size changes/abrupt closes, clean
shutdown. The memfd transport also passed (20 cycles).

## Second round (2026-12-14): toward TRT on NVIDIA

Interleaved ABBA A/B in `refraktd --bench synthetic`, v11 at 518x294, 6 rounds x 200
iterations, trainer paused per round (SIGSTOP/SIGCONT). The GPU was shared with a capture
job, a trainer and other agents' tests throughout, so absolute ms drift between sessions;
the per-round ratios are what count.

| Step | Ratio vs previous Vulkan | Kept |
|---|---|---|
| On-GPU range + single submit (no mid-frame host wait) | 0.953 | yes |
| + split-K workspace cleared by the epilogue, level-scheduled barriers (one per op → 120 for 140 dispatches) | 0.933 | yes |
| LayerNorm fused into the qkv/fc1 A-load (AMODE 4, 96 barriers) | 1.16x slower than the row above | off (`REFRAKT_VK_LN_FUSE=1`) |
| Neck fusion: proj in r2c2's epilogue, resize folded into the next r1c2, min/max in the head epilogue, split-K finished in-kernel by the last slice (115 dispatches, 103 barriers) | 1.03x slower | no (dropped) |
| r1c1 per stage hoisted next to the encoder | ±0 (noise) | no |
| TensorRT fp16 (reference) | 0.57–0.64 | — |

Why the fusions lost:
- LN fusion makes every column tile of qkv/fc1 recompute its rows' statistics and stream
  fp32 X through the K loop; that costs more than the 24 LN dispatches + barriers it saves.
- In-kernel split-K fixup (tile counter + atomic exchange) is slower than the separate small
  epilogue pass; with split-K off the neck fusion was still 1.6 % slower: the fused 1x1
  projection runs as scalar FMA in the epilogue instead of on the tensor cores.
- The remaining gap is in the big ops (attention 0.65 ms, the MLP GEMMs ~1 ms at
  17–24 TFLOP/s vs TRT's fused kernels), not launch overhead: at 120 barriers the wall time
  barely moves when barriers are cut.

Not tried: a coopmat2 flash attention. The coopmat2 GEMM was already 26 % slower than the KHR
subgroup kernel on this driver, so a coopmat2 attention is unlikely to beat the current one
without driver changes; left for when the NV driver's coopmat2 codegen improves.

Final A/B of the kept state against the first-round binary and TRT (6 x 200, same session):

| Model | Vulkan round 2 / round 1 | TRT / Vulkan round 1 | Vulkan round 2 vs TRT |
|---|---|---|---|
| refrakt-depth-v11, 518x294 | 0.948 | 0.581 | 1.63x slower |
| refrakt-depth-fast, 392x224 | 0.946 | 0.625 | 1.51x slower |

Decision: Vulkan does not beat TRT end to end on this GPU, so `auto` keeps TensorRT on NVIDIA.

**Accuracy end to end (eval subset through `refraktd --raw-out`).** evaluate_multi
protocol, refrakt-depth-v11 at 518x294, 40 held-out frames per set (15 sets, 606 frames), the
same frames for all three. Vulkan = `refraktd --bench <frame> --raw-out` (fresh process per
frame), TRT = fp16 engine built by `trt_bench.build` from the same ONNX.

| | Combined AbsRel | delta1 | edge F1 | edge-band AbsRel |
|---|---|---|---|---|
| Vulkan coopmat | 12.57 % | 89.06 % | 77.39 % | 22.71 % |
| ORT CPU fp32 | 12.56 % | 89.06 % | 77.37 % | 22.74 % |
| TensorRT fp16 | 12.55 % | 89.08 % | 77.33 % | 22.69 % |

Per set the median AbsRel of Vulkan is within 0.02 points of ORT CPU and 0.13 of TRT
everywhere (e.g. tf2 15.25 / 15.27 / 15.23 %, synth-studio 5.51 / 5.51 / 5.52 %,
cp2077 32.14 / 32.13 / 32.04 %); palworld, outside the combined score, is noisy for all
three. Accuracy is the same as TRT within noise.

## Not done / next steps

1. **TRT parity on NVIDIA** (second round above): the gap is now in attention and the MLP
   GEMMs. Candidates: LN statistics produced by the previous residual epilogue (instead of
   recomputed per tile), a larger-tile fc1/fc2 GEMM with a 3-stage pipeline, a coopmat2
   flash attention once the driver's coopmat2 is competitive.
2. Test on an RDNA3 and an Arc card: subgroup-32 acceptance, coopmat speed, the FMA path on
   RDNA2.
