<!-- SPDX-License-Identifier: MIT-0 -->
# tools/motion-eval: offline motion-vector evaluation

Replays a real frame sequence through refrakt's `motion` provider (or a ReShade
FX motion shader) headless (no swapchain, no window, no audio), dumps the
vectors, and scores them against engine ground truth.

Build (not installed, never linked into the layer; `-Dmotion_eval=auto`):

    meson setup build-eval && ninja -C build-eval tools/motion-eval/refrakt-motion-eval

## Dataset layout

`<game>-flow/`: `<id>.png` (current), `<id>_prev.png`, `<id>_flow.npy` (f16
HxWx2, px, **current -> previous**: `prev = p + flow(p)`), `<id>_valid.png`
(0/255), `<id>_invdepth.npy`, optional `<id>_occ.png` (255 = occluded),
`meta.jsonl` (`id`, `src_frame`, `prev_frame`, `session`/`clip`).
`make_synthetic.py OUT BG.png FG.png` writes a small dataset in this layout with
exact GT (two translated layers, thin bars, per-frame varying speeds) for
testing the plumbing.

## refrakt-motion-eval

    refrakt-motion-eval --dataset DIR [--clip C] --out PRED [--backend nvof|compute|auto]
                        [--env REFRAKT_MOTION_NVOF_GRID=1 --env ...] [--res 3840x2160]
                        [--max-frames N] [--no-save] [--no-split] [--validation]
    refrakt-motion-eval --dataset DIR --out PRED --fx-root ~/.cache/refrakt/fx-repos \
        --fx ~/.cache/refrakt/fx-repos/lumenitefx/Shaders/lumenite_PocketMV.fx:Lumenite_PocketMV:tFlow:tConfidence

- Frames are ordered by (clip, `src_frame`); before the first frame of a clip
  and after every gap in `src_frame` the frame's `<id>_prev.png` is fed first
  (not saved), so every saved frame has its real predecessor as history.
- Device: like the layer's `vkCreateDevice` (`DeviceCreatePatch` adds NVOF,
  only when the backend can be NVOF), then `onDeviceCreated`. Each PNG is
  uploaded and blitted (linear, `--res`) into an RGBA16F working image
  (DisplaySdr: sRGB-encoded 0..1, as the layer's copy-in), the provider records
  into the frame command buffer and the frame is submitted with the layer's
  protocol: `beginFrame(dev, split)` -> record -> `collectSubmitSync` ->
  [same-frame split: pre submit (copy-in + provider prologue) ->
  `afterPreSubmit`] -> main submit -> `afterSubmit`. One frame at a time, in
  order, no `scene_cut` provider, all on the frame queue family.
  `--sameframe 0` (also sets `REFRAKT_MOTION_SAMEFRAME=0`) or `--no-split`
  emulates a layer without the split: NVOF then delivers the flow of
  N-1 -> N-2 at frame N (not corrected here; metrics.py measures it).
- `--min-frames N` replays the sequence until N frames (timing runs: the
  provider publishes its OF exec / stall averages only every 120 samples, so
  use >= 260).
- Output: `<id>_mv.npy` (f16 HxWx2 at working res, current -> previous px),
  `<id>_conf.npy` (f16 HxW), `frames.jsonl`, `timing.json` (GPU timestamps
  around `record()` plus the provider's pre part when split; frames 0-1 left out;
  median/p95/mean; `status` = `motion::queryStatus()`: backend, grid, perf,
  same-frame ...; `of_exec`/`of_stall` from the status when the provider reports
  them; `--of-wait` adds a wall-clock OF-queue measurement in one-frame-late mode),
  `refrakt.log`.
- `--depth` (built when the depth provider is): also runs the depth provider after the motion
  provider each frame, talking to a running `refraktd` (its socket under `XDG_RUNTIME_DIR`), and
  saves `<id>_depth.npy` (working-res depth) and `<id>_dunc.npy` (`depth.2` R). `--fps F` sets the
  frame clock (`ctx.timeSeconds = frame / F`, default 60); the adaptive-rate scheduler runs on it.
  `--motion-gt` uses no motion provider and uploads the dataset's `<id>_flow.npy` (HxWx2 f32, current
  -> previous px) as `motion`, standing in for exact engine motion (engine-reproject).
- `--fx FILE:TECHNIQUE:FLOWTEX[:CONFTEX]`: compiles and runs the technique with
  refrakt_fx (the same `FxEffect` the layer uses), finds the named textures by
  recording the `vkCreateImage` calls of refrakt_fx (via
  `fx::setDeviceProcAddr`) and matching them to the module's texture list, and
  reads them back each frame. `--fx-units uv` (default: offset in UV, x W/H),
  `px` or `texpx` (px of the texture's own size); `--fx-sign -1` flips the
  direction. Low-res textures are upsampled (nearest) to working res.

### LumeniteFX PocketMV (proprietary, AGNYA licence: run from the cache, never copy)

`tFlow` is RG16F at BUFFER/8 and stores the **UV offset current -> previous**
(`PS_Confidence` samples the previous luma at `uv + flow`), y down like
refrakt, so `mv_px = flow * (W, H)` with sign +1 (`--fx-units uv`, the
default). It is same-frame (current luma vs. the luma stored at the end of the
previous frame; the lag fit says 0), zero on FRAME_COUNT 0, and the last
a-trous pass zeroes vectors below ~0.2 px. `tConfidence` (R16F, BUFFER/8) is a
photometric/length confidence, temporally filtered. Includes: `ReShade.fxh`
comes from `reshade-shaders-slim` in the same fx-repos root (refrakt_fx
`includePathsFor(root)`), so pass `--fx-root ~/.cache/refrakt/fx-repos`.

## metrics.py

    ~/.cache/refrakt/ml-venv/bin/python tools/motion-eval/metrics.py --dataset DIR \
        PRED1 PRED2 ... @zero [--names a,b,..] [--json all.json]
    metrics.py --table all.json      # reprint

On GT-valid pixels: EPE mean/median, KITTI Fl outliers (> 3 px and > 5 % of
|gt|), EPE at depth edges (within 2 px of an inverse-depth jump > 15 %), on thin
structures (near layer, i.e. > 15 % nearer than the farthest point of its 31x31
window, removed by a 7x7 opening = <= ~6 px wide), occluded / non-occluded
(`_occ.png`), flat (7x7 luma std < 0.01) / textured (> 0.04), by |gt| (0-2,
2-8, 8-32, > 32 px), confidence (EPE of the top/bottom 20 % by confidence,
sparsification AUSE = area between the confidence and oracle curves),
photometric warp error (mean |cur - prev(p + mv)|, RGB 0..1, with the GT
flow's own error for reference), and latency: the prediction of frame N against
the GT of N, N-1, N-2 (same clip) -> `lag0/1/2` EPE and the best lag. Predictions
at another resolution are resampled (vectors scaled). `@zero` = zero motion.
Writes `PRED/metrics.json` and prints a markdown table (plus GPU ms from
`timing.json`).

## run_sweep.sh

    tools/motion-eval/run_sweep.sh -d ~/.cache/refrakt/datasets/<game>-flow [-c CLIP] [-n 60] [-q]

NVOF grid 1/2/4/8 x perf slow/medium/fast (same-frame; runs whose `status`
shows another grid/perf than requested are dropped as unsupported: grid 8 on
the RTX 5060 Ti), NVOF grid 4 medium with `--sameframe 0` and with
`REFRAKT_MOTION_SMOOTH=0/1`, compute luma div 4 and 2 (+ div 4 smooth 0),
LumeniteFX PocketMV, zero; quality at the dataset resolution, timing at 1080p
and 4K (`-t` distinct frames replayed to `-m` 260, `--no-save`). Every harness
run waits for `MIN_FREE_MB` (2500) free VRAM and runs in a
`systemd-run --user --scope -p MemoryMax=$MEM_MAX` (6G) scope. metrics.py
streams frames (only the GT of N, N-1, N-2 in memory).
Output: `~/.cache/refrakt/motion-eval/<dataset>/{results.md,results.json,timing.md}`.

Limitations: GPU times are taken on a shared GPU (whatever else runs inflates
p95); the harness waits for each frame (no frames in flight), so NVOF jobs
never get skipped for a busy command buffer as they can in a game at high fps;
the colour path is SDR only (PNG, DisplaySdr).

- `dlaa_ab.py RUN POSES.jsonl [--add RUN2 POSES2] [--base dlaa] [--json OUT] [--sheet PNG]`:
  AA A/B over deterministic GMod clip replays (one dump burst per config, indexed by the
  barcode): static error vs the jitter-mean reference, shimmer, wobble, motion-compensated
  instability, ghosting at disocclusions / characters, detail, and a crop sheet. See
  `docs/motion-results.md` "DLAA in Source".

## refrakt-ss-eval (screen-space AO / GI quality)

Headless: runs one native effect (`refrakt_gtao`, `refrakt_ssgi`) on PNG frames
with given depth and optional GT motion, saves the output as f16 `.npy` and
GPU timings (`timing.json`). Built with `-Dscreenspace=enabled`.

    REFRAKT_CONFIG=qa.ini refrakt-ss-eval --frames a.png[,b.png] | --seq DIR:FIRST:COUNT \
        --effect refrakt_gtao --out DIR [--param k=v ...] [--ai-depth PAT | --engine-depth PAT] \
        [--flow PAT] [--res WxH] [--repeat N] [--save-from K] [--rgb] [--no-save]

Shader-only effects from effects.json (e.g. `outline`, `toon`) also run: set
`REFRAKT_EFFECTS_DIR=<build>/shaders/effects`.

`{id}` in PAT is the frame stem; `--ai-depth` feeds the depth provider's file
mode (needs `[depth] enabled = true` in the config), `--engine-depth` uploads an
R32F `depth` image. Metrics: `tools/visual-qa/ao_quality.py` (static: noise,
stair, err vs a reference tag, halo), `ao_pan.py` (pan flicker / err),
`ao_sheets.py` (before/after sheets); docs/screenspace.md "AO quality".
