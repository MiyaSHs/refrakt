# ML plan: depth (and motion)

Goal: a small monocular depth model running live in post mode at **~4 ms** per
frame on the reference GPU (RTX 5060 Ti), good enough for AO/fog/DoF, robust on
thin structures, temporally stable.

## 1. Measured baselines

80 TF2 frames compared against **real engine depth**. Metric: AbsRel, median
over frames (lower is better).

| Model | AbsRel (median) | Cost | Notes |
|-------|-----------------|------|-------|
| MoGe-3 ViT-L, full res | **.059** | 36 ms at 518x294 SSR0; 174 ms at default res | SSR adds 28–60 ms per step for < 1.5% median gain |
| DA3MONO-LARGE | .138–.153 | — | wins on thin structures/fences |
| DA3-SMALL | .166 | — | |
| DA2-Small (ONNX) | .128 | **3.8 ms** | only option already within the live budget |
| moge2-vits | .128 | — | |

Thin-structure case (chain-link fence frame): MoGe-3 1.63 vs DA3MONO .44 —
MoGe fails badly on fences, DA3 handles them. Neither teacher is best
everywhere.

Conclusions: the big teacher (MoGe-3) is accurate but ~10–45x too slow; small
off-the-shelf models are fast but 2x worse. We need our own small model.

## 2. Answer: real depth, teacher labels, or both? — Both, real depth first

We do **not** have to rely on another model's output. The plan uses real
engine depth as the primary training signal and teacher pseudo-labels only to
fill gaps:

1. **Primary supervision — real engine depth.** In injector mode (M5) the
   recorder captures colour + the game's real depth buffer (+ projection
   parameters, motion where available) from games where injection is safe
   (offline/local: TF2 and other Source games on local servers, open-source
   engines, single-player Vulkan/DXVK titles without anti-cheat). Real depth is
   exact geometry, so a student trained on it can exceed its teachers, exactly
   where teachers are weakest.
2. **Teacher pseudo-labels — only where real depth is missing.**
   - Masked regions of captured frames: HUD/UI, sky/far plane, viewmodel,
     transparent surfaces, particles, where engine depth is wrong or absent.
   - Games where real depth cannot be captured (e.g. Roblox/Sober: no injection
     there, post-mode frames only).
   - Teacher = MoGe-3 + DA3MONO with **per-region arbitration**: MoGe-3 by
     default, DA3MONO where thin-structure/high-frequency detectors fire or
     where the two disagree strongly and DA3 is more edge-consistent; regions
     where both are unreliable get zero weight.
3. **Optional — fine-tune the big teacher itself** on real depth (LoRA on
   MoGe-3 ViT-L), then re-label the no-real-depth games with the improved
   teacher. Offline only, so its speed does not matter.

## 3. Student model

- Start from a permissively licensed small backbone (DA2-Small-class or
  moge2-vits-class, MIT/Apache weights only), ~4 ms at runtime resolution
  (≈ 518x294 or lower, guided-upsampled to 4K).
- Output: relative (affine-invariant) inverse depth, plus a confidence map.
- Temporal stability: train with consecutive frames and a motion-warped
  consistency loss; at runtime reuse the M3 motion provider and scene-cut to
  reset history.

## 4. Losses and data

- Real-depth pixels: scale-shift-invariant loss + gradient-matching loss
  (edges, thin structures) at full weight.
- Pseudo-label pixels: same losses at reduced weight, multiplied by teacher
  confidence / arbitration mask.
- Temporal consistency loss on frame pairs.
- Dataset split by game *and* by map, so evaluation measures generalisation.
- Recorder stores lossless colour + float depth + metadata; data stays local
  to the user.

## 5. Evaluation

- Benchmark harness: AbsRel median, δ<1.25, thin-structure subset (fences,
  wires, foliage), temporal flicker, and latency on the reference GPU.
- Baselines: the table in section 1. Ship criterion: better than DA2-Small's
  .128 AbsRel at ≤ 4 ms, and no regression on the fence subset vs DA3MONO.

## 6. Runtime

Native runner (ONNX Runtime with TensorRT EP, or TensorRT directly) in a
separate thread/process, exchanging images with the layer through dma-buf /
exported Vulkan memory; no CPU copies. Depth lags at most one frame; motion
reprojection hides the lag.

## 7. Licences

- Teachers and starting weights: MIT/Apache only. Models under CC-BY-NC (or
  other non-commercial terms) may be used **for evaluation only**, never as
  teachers, starting points or shipped weights.
- Each model used is listed in `THIRD_PARTY.md` with its licence.
- Training code is MIT-0; trained weights produced from permissive inputs are
  released under a permissive licence.
