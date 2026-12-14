<!-- SPDX-License-Identifier: MIT-0 -->
# refrakt ML tools (`ml/`)

Python tooling for refrakt's own depth model (plan: `docs/ml-plan.md`): turn captures into datasets,
label what real depth can't cover with teachers, train a small student, export ONNX for `refraktd`,
and score it on the TF2 benchmark. Nothing here is built or shipped by meson; `ml/meson.build` only
registers the unit tests.

**Data and weights are not distributed.** Datasets captured from games, models converted from third-party
character or map assets, and depth weights trained on them stay on the machine that made them: refrakt ships
only the tooling. Use only assets whose terms allow your use.

## Environment

```bash
ml/setup_venv.sh                       # -> ~/.cache/refrakt/ml-venv (reuses ~/.cache/proj-bench/venv's torch/MoGe/DA3)
export HF_HOME=~/.cache/proj-bench/hf  # cached weights; add HF_HUB_OFFLINE=1 once everything is downloaded
PY=~/.cache/refrakt/ml-venv/bin/python
cd ml                                  # run modules as python -m refrakt_ml.<tool>
```

## Dataset format

One directory per session (`meta.jsonl` + per-sample files), the same layout as the TF2 benchmark set:
`<id>.png` (8-bit sRGB), `<id>_invdepth.npy` (float32 inverse depth, or an affine function of it; 0 =
invalid), `<id>_valid.png`, optional teacher files `<id>_teacher.npy` / `_tweight.png` / `_tsrc.png`,
optional `hud.png`. `meta.jsonl` carries `game`, `map` (split keys), `t`, `prev` (id of the previous
consecutive frame, for temporal pairs), `depth_kind` (`inv` with near/far, else `affine_inv`), ...

## 1. Ingest a capture session

```bash
$PY -m refrakt_ml.ingest ~/captures/team-fortress-2/20261208-195450 --out data/tf2-2fort --near 7 --far 28377.9 --map 2fort
```
Includes the confirmed parallax-cap fixes: whole-window draw counts (old sessions: `--min-draws`
disabled with a message), MSAA hint (layer.log message surfaced; all-flat sessions reported as "turn
MSAA off"), reversed-Z median-z fallback for sessions without sky, `--delete-raw` never deletes when 0
frames were kept, colour taken from the scene target copied in the same pass as the depth
(`--colour auto`), scale-free flat/duplicate tests. Also drops near-clipped and mostly-sky frames.

## 2. Teacher labels

```bash
$PY -m refrakt_ml.label data/tf2-2fort --refine-steps 1      # MoGe-3 ViT-L (SSR 0-1) + DA3MONO-LARGE
```
Both teachers are aligned (robust trimmed affine fit) to the real depth when the frame has some,
else DA3 is aligned to MoGe. Arbitration (`refrakt_ml/arbitrate.py`): DA3 on thin structures (top-hat)
and fence-like high-frequency regions, MoGe where they agree, the more image-edge-consistent teacher at
half weight where they disagree (zero when neither is), sky = 0 at half weight. Only MIT/Apache
teachers are accepted (DA3-LARGE-1.1 is CC-BY-NC: evaluation only).

## 3. Train the student

```bash
$PY -m refrakt_ml.train --data data/tf2-2fort --data data/other --holdout team-fortress-2/2fort --out runs/r1 --minutes 120
```
Student: Depth Anything V2 Small (Apache-2.0, transformers), 518x294 crops. Loss: SSI L1 + multi-scale
gradient matching on real depth (weight 1) with teacher labels filling masked pixels
(`--teacher-weight`, x arbitration weight; full weight on frames without real depth); HUD pixels get
zero weight. Temporal term: consecutive frames (`prev`) -> static-pixel flicker loss; otherwise a
shifted, re-jittered copy -> shift-consistency loss. `--holdout` splits by game, map or game/map.

## 4. Export ONNX for refraktd

```bash
$PY -m refrakt_ml.export_onnx runs/r1/student.pt runs/r1/refrakt-depth.onnx --h 294 --w 518
```
Same I/O names as the default DA2-Small model (`pixel_values` (1,3,H,W) ImageNet-normalised ->
`predicted_depth` (1,H,W) relative inverse depth), but a static resolution; a `.json` sidecar records
it. Checked against PyTorch with onnxruntime. Install into `~/.local/share/refrakt/models/`.

## 5. TF2 benchmark

```bash
$PY -m refrakt_ml.evaluate --data /path/to/tf2set --ckpt runs/r1/student.pt   # or --onnx X.onnx / --da2s
```
Same protocol as the depth benchmark (half-res GT, affine fit in inverse depth, AbsRel, delta1, edge
band AbsRel, depth-edge F1 with 2 px tolerance, depth-space variant); prints mean and median.
`--ids-file` scores a subset (e.g. fence frames). Reproduces the DA2-Small ONNX baseline:
median AbsRel .1285 (benchmark: .1283), mean .382.

## Smoke results (2026-12-08, RTX 5060 Ti)

- labels on 8 TF2 frames: 92% MoGe, 3% DA3, 1% sky, 5% zero weight;
- 1 min training on those 8 frames: 500 steps (batch 4 + 4 second views, bf16), loss 0.45 -> ~0.15;
  overfits as expected (AbsRel median .054 on the 8 training frames, .19 on the other 72 vs .14 for
  pretrained DA2-S). Not a real model; the real run needs many sessions;
- ONNX export parity 1e-6.

## First real run: refrakt-depth-tf2-v0 (2026-12-09, RTX 5060 Ti)

Data: 1352 TF2 frames, 6 maps (engine depth + MoGe-3/DA3 teacher fill). Train on 4 maps (878 frames),
held out cp_dustbowl + pl_badwater (474 frames). 70 min each, cosine LR, resumed once
(`--resume-elapsed`). DA2-S student: batch 4, 14446 steps; moge2-vits student: batch 2, 8305 steps.

`evaluate --maps cp_dustbowl,pl_badwater`, 518x294 input (MoGe-3 at full res), mean / median:

| model | AbsRel | delta1 | edge F1 | edge-band AbsRel (mean) |
|---|---|---|---|---|
| DA2-Small (pretrained) | .332 / .185 | .673 / .761 | .489 / .533 | .518 |
| DA3-SMALL | .421 / .246 | .566 / .583 | .379 / .389 | .626 |
| MoGe-2 ViT-S normal | .398 / .214 | .644 / .718 | .499 / .544 | .573 |
| **student DA2-S (final) = tf2-v0** | .276 / **.135** | **.765 / .850** | **.540 / .571** | .477 |
| student DA2-S (step 3500, 25 min) | **.234** / .143 | .746 / .816 | .487 / .503 | **.400** |
| student moge2-vits (final) | .254 / .141 | .748 / .843 | .510 / .540 | .434 |
| MoGe-3 ViT-L SSR0 (teacher, reference) | .181 / .111 | .781 / .881 | .685 / .752 | .278 |

The DA2-S student is exported as `refrakt-depth-tf2-v0.onnx` (518x294, parity 9e-7). Mean AbsRel got
worse from step 3500 to the end while median/delta1/edge F1 improved: a few frames regress badly, so
more maps (not longer training) are the next step. refraktd `--bench synthetic --size 518x294 --trt`
(TensorRT fp16, 200 iters, GPU shared with the desktop): tf2-v0 min 1.87 / p50 4.01 ms, DA2-S
min 1.89 / p50 4.11 ms (same graph, same cost).

## Teacher LoRA: MoGe-3 ViT-L fine-tuned on engine depth (2026-12-09)

```bash
$PY -m refrakt_ml.moge_lora --data DATA --holdout cp_dustbowl --holdout pl_badwater --out runs/lora --minutes 70 --tokens 1200,2100 --snapshot-minutes 25
$PY -m refrakt_ml.evaluate --data DATA --maps cp_dustbowl,pl_badwater --zoo moge3 --refine 0 --lora runs/lora/lora.pt
$PY -m refrakt_ml.label DATA2 --lora runs/lora/lora.pt          # relabel (DATA2: copy of DATA with symlinked frames)
$PY -m refrakt_ml.train --data DATA2 --holdout ... --init runs/tf2-v0/student.pt --out runs/v1 --minutes 25 --cosine
```
Rank-16 LoRA on all 24 ViT-L block linears (qkv/proj/fc1/fc2, 6.3 M params) + full neck and points head
(10.9 M); real engine depth only (878 frames, 4 maps), SSI L1 on 1/z + gradient matching + SI-log on z;
bf16 + gradient checkpointing, batch 2, peak 7.7 GB. 70 min, 4943 steps. `lora.pt` is 69 MB (not in git).

Holdout cp_dustbowl + pl_badwater (474 frames), SSR 0, mean / median:

| teacher | AbsRel | delta1 | edge F1 | edge-band AbsRel (mean) |
|---|---|---|---|---|
| MoGe-3 ViT-L (pretrained) | .181 / .111 | .781 / .881 | .685 / .752 | .278 |
| + LoRA, 25 min snapshot | .171 / .095 | .829 / .915 | .737 / .797 | .291 |
| **+ LoRA, 70 min (final)** | **.155 / .083** | **.844 / .938** | **.759 / .820** | **.256** |

## Multi-game training (2026-12-09)

Results: `docs/depth-results.md`. Everything runs under one nohup'd driver that shares the GPU with capture
agents (`docs/depth-capture-rules.md`):

```bash
nohup $PY -m refrakt_ml.gpu_guard --pidfile ~/.cache/refrakt/train-multi/main.pid &      # VRAM floor, Xid stop
nohup $PY -m refrakt_ml.driver --config ~/.cache/refrakt/train-multi/driver.json --reserve-gb 3 &
touch ~/.cache/refrakt/train-multi/PAUSE    # SIGSTOP all jobs (user playing); rm to resume
```

The live config is `ml/configs/driver-night.json`. Copy it to `~/.cache/refrakt/train-multi/driver.json`; the driver expands `~/` paths. The driver re-reads that file every loop, so commit the repo copy whenever you change it.
- Jobs: `main` (in-game quality) and `da3l` (HQ / parallax, DA3-Mono-L, 18 frozen blocks, batch 1, ggst 20 %, stylized boost 5, `--w-edge 0.6`, backbone LR 1e-6).
- `"alternate"`: while 2 or more GMod captures run, `main` and `da3l` take turns in 90-minute slots.
- `"scope"`: `da3l` runs in its own systemd scope (MemoryHigh 4.5G / MemoryMax 5G, OOM score 900). If it is OOM-killed, its RAM start line rises from `ram_start_gb` to `ram_start_oom_gb` for the rest of the night.

- `multidata.py`: datasets under `~/.cache/refrakt/datasets/<game>` are used once they have a split file
  (`split.json` `{"train": [...], "test": [...]}` of ids / maps / scenes / models); per-game balanced sampling
  (share ~ n^0.5), compact disk cache, augmentations (colour, blur, JPEG, down-up resolution, HUD overlays).
- `train_multi.py`: SSI + gradient + edge/thin band + teacher edge distillation + temporal; per-dataset held-out
  eval (`evaluate_multi.py`, combined = mean of per-set medians) every 20 min, `best.pt` / `NEW_BEST`; datasets
  folded in as they land; `--kd` distils a smaller student from a bigger one; SIGTERM = checkpoint + exit.
- `students.py`: `da2s-l{4,6,8,9}` (DA2-S with fewer ViT blocks, initialised by pruning a fine-tuned DA2-S),
  `cnn-<encoder>` (timm CNN + DPT-lite decoder).
- `trt_bench.py`: TensorRT fp16 / INT8 (entropy PTQ on game frames) latency, min / p50 / p99.
- `promote.py`: new best -> score vs registered best and tf2-v0 -> ONNX + parity -> refraktd TensorRT check ->
  `~/.local/share/refrakt/models/refrakt-depth-vN.onnx` (+ `refrakt-depth-best` link; fast track
  `refrakt-depth-fast-vN` / `refrakt-depth-fast`) -> zoo.json, docs, commit.

### Promotion rule: what the post effects show (2026-12-11)

Promotion and `best.pt` selection follow what is visible through the post effects and parallax, not raw
accuracy (`postscore.py`; `train_multi.py --select post`, the default).

The main criterion is foreground / background separation (`evaluate.separation`), measured at GT silhouettes.
A silhouette is a GT depth discontinuity with a jump of at least 25 %; the near side is the foreground.
- `sep`: separation accuracy. This is the share of silhouette pixels where the prediction steps the right way
  and recovers at least 50 % of the GT gap within 2 px of the true edge. Higher is better.
- `bleed`: the share of pixels 2-8 px from a silhouette that are pulled more than 25 % of the gap toward the
  other side, measured against that side's own predicted plateau 9-12 px out. Background pulled toward the
  character counts, and so does the character pulled back. Lower is better.

A character glued to the wall scores `sep_global` 0 % even when the edge detector still finds its outline
(synthetic check: 30 % of the gap gives eF1 95 % but `sep_global` 0 %).

Local fit (2026-12-13). The prediction is first aligned to GT with one global scale and shift in inverse depth.
A model whose far range is compressed (DA3 on cp2077) then shows shrunken steps against the background, so
`sep` and `bleed` now re-fit scale and shift per silhouette pixel on its 65x65 window (both sides, Huber-robust)
before measuring. On cp2077 vistadelrey DA3 goes from 1.8 % to 28.1 %, v6 from 22.3 % to 30.3 %.
A local fit also re-scales a weak step of the right sign (the glued case above scores 45 % locally), so the
global-fit versions stay as `sep_global` / `bleed_global`. Each is a hard no-regression guard, with no more
than 3 % relative regression vs the reference (`postscore.GLOBAL_GUARD`). The weighted score uses the local values.

`edge_dip` (2026-12-13, lower is better; weight 0.05, taken from `wobble` and `sky_rank`) measures AO halos.
A model can bend the background away from the camera right next to a silhouette, and GTAO renders that valley
as a dark ring. On the background side of each silhouette, the metric measures how far the 3-30 px band sinks
below the 30-60 px band, as a fraction of the fg-bg gap. It subtracts the same quantity on GT and averages
max(0, difference). The metric is scale- and shift-invariant, so no alignment is needed. On 12 GMod hero
frames, v6 scores 8.8 % and DA3 1.0 %.

Anti-halo training loss (`losses.halo_loss`, `--w-halo`; 2026-12-14). It uses GT only. `halo_band` marks the
background side of GT depth discontinuities: valid pixels 3-30 px from an edge that are at least 1.25x
farther than the edge's foreground. On that band the loss is the L1 of the normalised residual after the
per-image scale/shift fit (the residual `ssi_loss` already returns). `--w-halo -0.1` calibrates the weight
after `--halo-calib` steps (default 50, halo off meanwhile), so that the term is 10 % of the total loss; the
calibrated weight is kept in the run state.

Interior noise (added the same day, after the v9 candidate looked noisier inside characters than v6) carries the
largest combined weight (`inoise` + `photo_noise` = 0.34, ahead of `sep`; the user's priority is cleaner models).
It is also a hard guard: no main-track promotion when photo noise is above v6's, and no `best.pt` when dataset
`inoise` is more than 3 % above the run's first eval.
- `inoise` (`evaluate.interior_noise`): high-frequency energy of the aligned prediction where the GT is smooth,
  on the near half of the frame at least 4 px from GT edges, in % of the depth range. Lower is better.
- `inoise_gt` is the same measure on the GT itself, as a dataset audit.
- `photo_noise` (`interior.py`): the same measure inside the character on the user's photos. The mask is the
  near component of DA3-Mono-L's depth, eroded.

Weighted score: the candidate/reference ratio per metric; below 1 means the candidate is better. Each metric is
the weighted mean of the per-set medians over every game set; ggst counts 0.25, because its faces use custom
normals and fake geometry, so its GT does not match what is drawn. Weights in descending order:

| metric | weight |
|---|---|
| `inoise` | 0.20 |
| `sep` | 0.18 |
| `photo_noise` | 0.14 |
| `bleed` | 0.14 |
| `eF1` (edges) | 0.10 |
| `wobble` (flicker) | 0.055 |
| `edge_dip` (AO halo) | 0.05 |
| `sky_rank` (ordering) | 0.045 |
| `absrel_edge` | 0.03 |
| `tex` | 0.03 |
| `art_flat` | 0.02 |
| `void_flat` | 0.01 |

The flat-background terms are minor on purpose. Bumps in a plain background barely show; a character stuck to
the background does.

Flicker (`wobble`) is the `raw` variant of `tools/depth-flicker/flicker.py`. That is the CPU model of the post
pipeline (downscale, model, range tracker, joint-bilateral upsample), run on the 10 standard pans, jitters and
ggst chains. It costs about 1.5 min per ONNX model on 4 CPU threads, with outputs cached per model file and mtime.

Main track (`quality` -> `refrakt-depth-best`):
1. No primary metric may regress by more than 3 % (relative), and the weighted score must be below 1.
2. Guard only: accuracy (100 - AbsRel) and within-25 % may drop at most 2 points per set versus the reference.
   On palworld and ggst only within-25 % is checked, and there on the depth-capped range (`d1_cap`, the
   nearest 75 % of valid pixels by GT depth, refitted). The plain global fit collapses palworld's far terrain
   (every model, DA3 included, scored < 20 % within-25 %), so on 2026-12-14 the guard read noise: B@20k
   "failed" it and was waived by hand. `d1_cap` replaces that; a better range-robust guard is still to do.
   C/D (2026-12-14) showed the gap is real: on `d1_cap` v6 stays 4-8 points ahead of every from-base model and
   DA3 (v6 trained with palworld 0.25-0.4; C/D had 0.10). For the E/F round palworld is back at 0.20 and its
   `d1_cap` guard is checked against B@20k, not v6.
   Photo-flatness hard guard (from E/F on): the mean art-check flat score on the user's 6 photos must be
   <= v6's and <= 1.3x B@20k's. C/D failed it visibly (a background glow brightening toward the figure).
3. The speed gate is unchanged (TensorRT fp16 A/B vs v6: median <= 1.05x, p95 <= 1.10x).
4. Hero rule: hero-test edges (and its flat score, when scored) must improve. tf2 / cp2077 accuracy and
   palworld within-25 % may drop at most 0.5 points.

Step 1 runs against the track's registered best. The default moves only when the candidate also wins step 1
against the current default, plus steps 3 and 4.

HQ track: the same weighted rule, without flicker (the release is PyTorch fp32 with no ONNX). Its gate versus
DA3-Mono-L zero-shot requires:
- edges on palworld within 1 point (the ggst edge check is reported but advisory: its face GT edges are unreliable);
- separation higher than zero-shot;
- bleed no higher than zero-shot.

This replaces the old art flat-score condition. In training, `--gate-ref` takes these from the step-0 eval, or
from `OUT/gate_ref.json` for runs started before the metric existed.

`best.pt` in training: the weighted score must beat the current best, without flicker (no ONNX in the loop) and
with `art_flat` only under `--art-eval`. The accuracy guard is checked against the first eval of the line.
`--select absrel` restores the old combined-AbsRel rule.

- `hq.py`: non-real-time edge refiner for 2D -> 3D parallax (MoGe-3 coarse depth + RGB -> hard occlusion steps,
  boundary map); `hq.py infer IMG --ckpt hq.pt --out DIR`; boundary metrics (edge F1 @1/2 px, flying pixels, DBE).

## Synthetic studio (`refrakt_ml/synth/`, 2026-12-11)

The synthetic studio is our own headless renderer. It turns posed character models (glTF/GLB/VRM) into depth
training frames with exact labels: the depth is the rendered geometry, not a model prediction.

```bash
SPY=~/.cache/refrakt/synth-venv/bin/python     # numpy, pillow, opencv-python-headless, trimesh, moderngl
$SPY -m refrakt_ml.synth.studio fetch                     # CC0 Poly Haven HDRIs + textures -> ~/.cache/refrakt/synth-assets
$SPY -m refrakt_ml.synth.studio gen --frames 5000         # -> ~/.cache/refrakt/datasets/synth-studio (resumable)
$SPY -m refrakt_ml.synth.studio bench [--views-per-model 64]
$SPY -m refrakt_ml.synth.studio sheet OUT.jpg; $SPY -m refrakt_ml.synth.studio qc
$SPY -m refrakt_ml.synth.studio online --name refrakt-synth --slots 256   # shared-memory ring, no disk
```

### Models

`~/.cache/refrakt/synth-models/index.json` lists posed, smoothed static GLBs. They are made by the Blender
converter, an external converter (not included; bpy is GPL).

Sources:
- the GMod hero playermodels (your own workshop item lists, see `tools/capture/gmod/hero_models.py`);
- user imports from `~/refrakt-assets/import/<author>/` (PMX, FBX, VRM, glTF).

Pose (`synth-models`): an idle action if the file has one, otherwise the arms are lowered from the T/A pose.

### Posed models (`synth-models-posed`, 2026-12-13)

`~/.cache/refrakt/synth-models-posed/index.json` lists skinned GLBs with 24 poses each, retargeted from the CMU
motion capture database (terms and handling: `docs/synth-data-sources.md`). Each GLB holds one skinned mesh in
its bind pose (smoothed like the static set) and an animation whose key i is pose i. `glb.load_glb(path, pose=i)`
reads key i, skins positions and normals on the CPU (linear blend skinning), recentres the model (lowest point
at y = 0) and returns the pose meta from the sidecar `<id>.json`. The renderer still gets a static mesh. Every
model load picks a pose at random; the cache key is `<id>#<pose>`.

How the private converter makes the poses (`posing.py`, `cmu_poses.py`):
- Pose library: 7500 frames from 1300 CMU clips, 1500 per category (locomotion, sit/crouch/kneel,
  reaching/gestures, fighting/dance, idle). Categories come from keywords in the clip descriptions. Frames
  with an arm across the torso or crossed legs are weighted up, and low-pelvis frames are favoured in the
  sit category. Hanging, climbing, lying and acrobatic clips are left out, and so are airborne frames.
- Retarget: one CMU -> ValveBiped bone map. Rotation only, in world space:
  R = D_cmu x A x R_bind. D_cmu is the joint rotation relative to the clip's T-pose, with the root yaw
  removed. A aligns the model's bind-pose bone direction with the CMU T-pose direction. Pelvis height = CMU
  hip height x the model's standing pelvis height. Source helper bones (wrist, ulna, elbow, ankle, knee)
  blend between their neighbours. Hair, skirt and jiggle chains hang partly back towards their bind
  orientation, a rough stand-in for gravity.
- Per model: ~20 % relaxed standing (`rest`); the rest are stratified over the 5 categories, half as captured
  (`cmu`) and half with random spine, neck, arm and hand offsets (`procedural`, up to 8-30 degrees per axis).
- Rejected: self-intersection, tested with bone capsules plus mesh sample points inside non-adjacent capsule
  cores. Both tests are calibrated on the model's own rest pose, so thighs or skirts that already touch are
  allowed. Also rejected: feet more than 15 % of the pelvis height below the floor, and seats that do not fit.
  Accepted poses are grounded.
- Sitting poses with the pelvis off the floor and the feet not under it get a box seat under the pelvis. The
  seat is scene geometry: it has exact depth and instance 0, so it is never in the character mask.
- Groups: each character slides in towards a placed one until the posed capsules (and seats) touch, plus a
  0-4 % gap. They can overlap in view but do not interpenetrate.
- Scale: posed characters are scaled by their rest-pose height, so a sitting pose is not stretched to full
  height.

Records also carry `pose` (`cmu` | `procedural` | `rest`, or `static` for old GLBs), `pose_clip` and `props`.
Each `views[]` entry adds `pose_index`, `pose_category`, `pose_frame`, `cross_arm` and `cross_leg`. `studio
qc` reports pose coverage, and `studio sheet --n 16` puts self-occlusion frames first.
`--author-share NAME=0.5` (optional) gives a named author that share of model loads, and therefore of frames.
The rest is split evenly over the other authors (by author, not by model count). Default: uniform over models.

Smoothing: Catmull-Clark subdivision, level 1, or level 2 below 12k tris. Seams are welded first. Game meshes
are faceted, so their depth showed flat polygons that the smooth-shaded RGB cannot explain. The angle between
depth normals and shading normals drops from 9.0 to 2.3 degrees (median) and from 36 to 12.5 degrees (p90).
`--flat` renders the unsmoothed `.flat.glb`, which exists for test models, for comparison.

### Renderer

moderngl on an EGL standalone context: no window, no display, no audio. Two passes run over the same geometry
with the same alpha test:
- **Colour:** 4x MSAA with the model textures. Shading is unlit, toon, lambert or half-lambert, with optional
  rim light and inverted-hull outlines.
- **Labels:** a single sample per pixel, at pixel centres like a game depth buffer. It writes linear view z,
  the instance id and the view-space normal.

Hair, cards and decals with alphaMode MASK or BLEND are alpha-TESTED in both passes, so depth is written
exactly where colour is.

### Scenes

Each model is shown for `--views-per-model` consecutive frames: one parse and upload per model. GLBs are parsed
ahead in a process pool. Every frame re-samples all of the following, so consecutive frames are not
near-duplicates:
- camera: azimuth 0-360, elevation -20 to +45, roll 0;
- framing: close (head and shoulders), medium (waist up) or full. The framed part fills 0.5-0.95 of the frame
  height and is centred;
- horizontal FOV 30-90;
- lighting and shading, outline on or off and its width;
- backdrop and post.

About 30 % of frames are groups: 2-5 resident models of the same split, packed at touching distance. They
overlap in view but do not interpenetrate.

Backdrops:
- **void** (45 %): a plate 0.1-3 m behind the characters, covering the whole frame and tilted up to 25 degrees,
  with no floor. The plate is solid, gradient, radial, stripes, checker, dots, noise or a photo texture;
- **room** (30 %): textured floor, walls and ceiling;
- **hdri** (25 %): a CC0 sky dome 40-150 m away over a textured ground.

Post (exposure, glow, grain) changes RGB only.

### Files

Default compact storage at 1024x576 is about 0.3 MB/frame:

| file | content |
|---|---|
| `<id>.jpg` | RGB, q95 |
| `<id>_invdepth.npz` | `inv`: float16 1/z, relative error <= 5e-4, deflate |
| `<id>_valid.png` | valid mask |
| `<id>_mask.png` | 0 = backdrop, 1..n = character instance |
| `<id>_normal.png` | only with `--normals` |

`--format full` writes `<id>.png` plus float32 `<id>_invdepth.npy`. `sample_io.py` lets the loaders (`data`,
`multidata`, `evaluate_multi`, `prior_cache`, `badframes`) read both formats.

Each `meta.jsonl` record carries:
- `source: "synth"`, `author` / `authors` (the original model author: the hero source tag or the import
  folder), `model_id`, `models`;
- `views` (per-model azimuth relative to the model's front, elevation, yaw), `char_h`, `n_chars`, `framing`;
- `backdrop`, `shading`, `post`, `qc`;
- `split`, and `eval_set: synth-test` on test frames.

`multidata` tags these frames as group `synth`, so `--shares synth=...` weights them. Because every record
carries its split, the hold-out is the converter's item-level split. It is shared with gmod-anime: hero-test
items plus the GMod split_plan test items.

### Online mode (`ring.py`)

`studio online` renders forever into a POSIX shared-memory ring (`/dev/shm/<name>`). The ring has fixed slots
holding RGB uint8, inverse depth float16, mask uint8 and the meta JSON. Slot states change under an flock.

Trainer side, not wired in yet:
1. An `IterableDataset` whose workers call `Ring.attach(name).get(timeout)`. Each frame is handed out once,
   oldest first. Valid = everything, because studio frames are fully drawn. Then apply the usual crops and
   augmentations.
2. Mix it into the sampler at a fixed share, in place of the disk `synth-studio` set.
3. Start the producer as a sibling job of the driver at nice 10, with its VRAM under 2 GB (accounted in the
   driver's VRAM floor). Use `--overwrite` so a slow trainer never stalls rendering.
4. Re-attach after a producer restart: `closed` flag, `written` / `dropped` counters.
5. Evaluate on the disk `synth-studio` test split, never on ring frames. The ring serves train models only by
   default (`--split train`).

### Game-map backgrounds (`scene_maps.py`, `props.py`)

The same smoothed characters, placed in real game maps. Map geometry (walls, floors, props) is genuinely flat, so
its rendered depth is correct.

```bash
$SPY -m refrakt_ml.synth.props fetch                       # CC0 Poly Haven clutter props -> synth-assets/props
$SPY -m refrakt_ml.synth.scene_maps gen --frames 10000     # -> ~/.cache/refrakt/datasets/synth-maps
$SPY -m refrakt_ml.synth.scene_maps gen --frames 10000 --index ~/.cache/refrakt/synth-models-posed/index.json \
    --out ~/.cache/refrakt/datasets/synth-maps-posed           # posed characters
$SPY -m refrakt_ml.synth.scene_maps sheet OUT.jpg; $SPY -m refrakt_ml.synth.scene_maps qc
```

Maps come from `~/.cache/refrakt/synth-maps/index.json`. An external converter (not included; Blender + SourceIO, GPL) turns GMod, TF2, HL2 and
CS:S BSPs into one GLB per map:
- Kept: world, displacements and props. Textures are base colour only, at most 512 px. SourceIO has no
  lightmaps, so lighting is the map's `light_environment` sun plus ambient, or a random sun.
- Dropped: tool faces (nodraw, clip, trigger, skip, hint, ...), skybox faces, the 3D skybox, and `$translucent` /
  `$additive` faces.
- `<id>.walk.npz` holds the walkable floor points. Floors are found by downward rays on a grid (every storey).
  Points are linked when the step is under 0.5 m and nothing blocks at knee height, and only components
  reachable from player / AI / item entities are kept. Each point has its wall clearance (8 directions at 0.3,
  1.0 and 1.6 m) and headroom. Seat ledges are stored too, for when sitting poses land.

Per frame:
- **Characters:** 1-5 per frame. A character stands only where the wall clearance is at least its radius and the
  headroom at least its height. Characters keep their radii apart.
  - Never inside walls: a body capsule (from just above the feet to the head) must not touch any triangle of the
    final map mesh. A frame is also rejected when more than 3 % of a character's silhouette is covered by map
    geometry (`sunk`) or a prop (`in_prop`) less than 0.4 m in front of it.
  - About 10 % of characters float 0.2-1.5 m above the floor for a jump / fall look (`views[].lift_m`).
  - `gen` writes `gen_stats_<time>.json` with the reject rates.
  - Posed models (`--index ~/.cache/refrakt/synth-models-posed/index.json`): each load draws a pose category, then
    one of the model's poses in it. The weights are rest 20 %, locomotion 28 %, idle 8 %, gestures 9 %,
    fight/dance 7 %, floor sits 8 % and seat poses 20 % (`POSE_W`). A seat pose sits on a map ledge the
    converter found (seat top on the ledge, its front at the ledge edge, facing away, feet on the floor or
    dangling up to 0.3 m); without a ledge nearby it gets its own box seat on the floor. The wall test uses the
    posed bone capsules (radius x 0.8, clamped 2 cm above the character's floor, since foot capsules reach
    below the soles). Records add `pose`, `pose_cat`, `pose_clip`, `seats` and per view `pose_cat`, `seat`
    (`ledge` / `box`) and the studio pose tags.
  - Model choice is uniform over models by default (`--author-share` as in the studio is optional), and
    models are cycled so every model is used before any repeats.
- **Props:** 0-5 CC0 props at real scale stand near the characters.
- **Cameras:** the eye is always in free space.
  - first person: eye 1.5-1.8 m above a walkable point, 1.5-12 m from the target;
  - over the shoulder: 2-4 m behind and above another character;
  - close / medium / full orbit framings.
- **Occluders:** about 30 % of frames get an occluder: a prop or another character on the line of sight, about
  half-way to the target. Its height is chosen so it covers 30-75 % of the target from the camera's height. Each
  character's hidden share is measured exactly by rendering it alone. It is recorded as `occlusion` per
  character, and `occluded` is set when a character is 10-90 % hidden.
- **Sky:** a CC0 outdoor HDRI dome at 550 m, drawn in RGB but labelled invalid (`_valid` 0, inverse depth 0),
  like the far plane / sky of the captured games. The far plane is 600 m.

Records use `source: synth`, `scene: map`, `game: synth-maps` and `map: <map id>`, plus `map_name`,
`map_split` and `game_src`.

Split is by map, and test frames only show test models. The held-out maps are:
- the GMod `split_plan` test maps;
- a stable ~10 % hash of map *families*. Variants share the split (`cp_well` / `ctf_well` / `arena_well`,
  `gm_fork_better` ~ `gm_fork`). Maps another dataset trains on always stay train.

### Silhouette contrast (`contrast.py`, 2026-12-14)

A character whose colours match the backdrop (white clothes on a white plate) is invisible in RGB but fully present
in depth and mask; training on it teaches the model to invent shapes. Per character, `contrast.py` compares the
mean Lab colour of a 3 px band inside the mask boundary with a 3 px band outside (frame edges are not boundary).
Score = max(share of the boundary below Delta E 4, 2 x share below Delta E 2); thresholds halve in dark areas
(L < 40) so dim scenes are not flagged for being dim. The Delta E 2 term catches near-identical colours (white on
white); soft but visible edges (grey suit on a grey plate) have ~0 share there. A frame is rejected when a
character with >= 150 boundary px scores >= 0.25.

```bash
PY=~/.cache/refrakt/ml-venv/bin/python
nice -n 19 $PY -m refrakt_ml.synth.contrast scan     # per-character stats -> ~/.cache/refrakt/train-multi/contrast/<name>.stats.json
$PY -m refrakt_ml.synth.contrast reject              # -> <name>.reject.json (ids + score)
$PY -m refrakt_ml.synth.contrast sheet OUT_DIR       # worst 32 + 32 around the threshold (RGB | RGB + mask outline)
```

- Training: `multidata.load_dataset` skips the ids in `<name>.reject.json`, next to the `badframes` list.
  `REFRAKT_CONTRAST_REJECT=0` turns it off. Dataset files are never touched.
- Generator: `studio` (static and posed) and `scene_maps` re-render frames that fail (`low_contrast` in the reject
  stats; `qc.contrast_low` in new records). The studio also stores each model's dominant rendered colours
  (k-means in Lab) on first sight, and later void plates pick colours >= Delta E 25 away from them.
- v1 data (2026-12-14): rejected synth-studio 13 / 6100 (0.21 %), synth-posed 33 / 10000 (0.33 %), synth-maps
  40 / 10000 (0.40 %). Sheets: `$REFRAKT_QA_DIR/synth-contrast/`.

### Lighting styles and post looks (`lighting.py`, `looks.py`, 2026-12-14)

GT depth does not depend on lighting; only the RGB does. `studio gen --lighting lit` replaces the old single
light with a style drawn per frame (record `light_style`, details in `light`):

| style | share | what |
|---|---|---|
| classic | 12 % | the old single light (as in the flat set) |
| three_point | 20 % | key / fill / rim around the camera (25 % fully random directions), 50 % shadow-mapped key |
| coloured | 12 % | three-point with saturated, often complementary key / rim colours |
| hard_shadow | 18 % | one hard sun, shadow map: self-shadowing and contact shadows on floor / plate |
| cel | 16 % | 2-3 band cel ramp, hard rim highlight, toon specular, 60 % shadow-mapped |
| night | 10 % | dark ambient, one coloured point / spot light with shadows, dimmed sky / unlit plates |
| backlit | 4 % | key behind the characters, strong rim, little fill, bright background |
| soft_ao | 8 % | bright ambient, soft key, strong AO |

Across styles: specular (Blinn, glossiness 8-160, or a toon highlight) and screen-space AO (16-sample
hemisphere from the label pass's view z and normals, multiplied into RGB). Characters and seats cast shadows
(2048² map, 3x3 PCF, hard or soft); everything lit receives them. Unlit void plates are lit in 70 % of shadow
frames, so that contact shadows show.

Post looks (record `looks`, applied by the writer after the old exposure / glow / grain post) port refrakt's own
effect shaders to numpy: colour grade (white balance, lift / gain / gamma, contrast, saturation, vibrance), split
toning, bloom, chromatic aberration, mild blur or adaptive sharpen, vignette, film grain and JPEG re-encode
(q 35-85). They are mild, and each is randomly on or off. The contrast QC runs on the lit RGB before the looks.
In `--lighting pair` mode it must pass on both RGBs.

Styles and looks draw from their own rng (`seed * 7919 + 17`), so the scene stream (models, poses, cameras,
backdrops, old post) is the same as in a flat run. `--lighting pair --out LIT --out-flat FLAT` renders every
accepted frame both ways. Both sets have the same ids, split, depth, mask and valid files (hard links: one copy on
disk), and records carry `ab_pair`.

```bash
$SPY -m refrakt_ml.synth.studio gen --lighting pair --index ~/.cache/refrakt/synth-models-posed/index.json \
    --seed 11 --frames 8000 --vram-limit-mb 1800 --model-budget-mb 350 --pause-for-games \
    --out ~/.cache/refrakt/datasets/synth-studio-lit-ab --out-flat ~/.cache/refrakt/datasets/synth-studio-flat-ab
$SPY -m refrakt_ml.synth.lighting sheet OUT.jpg       # per style: lit | flat twin | depth
```

#### Lighting A/B (for the training agent)

Question: do lighting styles and post looks give a meaningful gain on real games? Decide keep or drop from this.

- Data: the A/B pair samples posed models uniformly (no `--author-share`; by design there is no author
  weighting, a focus author is eval-only via `REFRAKT_FOCUS_AUTHOR`). 8,000 frames each, same ids, model-disjoint split from `synth-models-posed`.
- Arms: two runs with the same recipe and seed, differing in one dataset name only:
  - **flat:** the current mix with `synth-studio-flat-ab` in place of the posed studio set (`synth-posed`).
    The current mix is ~60 % synthetic (studio + maps, no author keys) and ~40 % clean real (cp2077), with
    GMod / TF2 / Palworld eval-only;
  - **lit:** the same with `synth-studio-lit-ab`.

  Every other dataset and share stays as in the current mix. Both A/B sets are studio frames
  (`scene != map`), so the studio share keys pick them up unchanged.
- Training: `--start da2s --max-steps 10000`, the same `--seed`, eval at 2.5k / 5k / 7.5k / 10k.
- Eval sets:
  - real games only: cp2077 (test), palworld, the GMod hero held-out (`hero-test`), tf2 held-out;
  - the user's 6 photos: `photo_noise` and the art-check flat score.

  Neither run uses the synth-test split for the decision.
- "Meaningful" means lit beats flat on the weighted score over the real sets at 10k (and at the best of the
  last two evals) by a clear margin: a score ratio <= 0.97, with `sep` / `bleed` / `eF1` not worse on any
  set by more than 3 %. Lit must also show no photo-flatness regression: its mean flat score on the 6 photos must
  be <= the flat arm's x 1.05, and `photo_noise` no higher. Inside noise between steps, or a gain only on
  synth-test, means drop the styles (keep the code, default `--lighting flat`).

## Tests

`$PY ml/tests/run.py` (pure logic, CPU, no weights; exits 77 = skipped without numpy/torch).

## Third-party models for refraktd

```bash
$PY -m refrakt_ml.export_zoo moge2-vits-normal out.onnx   # MIT, MoGe-2 ViT-S (raw point-map z, no focal/shift solve)
$PY -m refrakt_ml.export_zoo da3-small out.onnx           # Apache-2.0, Depth Anything 3 Small
```
Fixed 518x294 by default (`--h/--w`); same I/O as the student. `refrakt-fetch-model NAME` wraps this.
