<!-- SPDX-License-Identifier: MIT-0 -->
# Depth model results (multi-game training)

Three deliverables, trained continuously by `ml/refrakt_ml/driver.py` (see "How it runs"):

- **quality track** `refrakt-depth-vN` (DA2-S, 518x294): best real-time accuracy;
- **fast track** `refrakt-depth-fast-vN` (depth-pruned DA2-S, 8 of 12 ViT blocks, distilled from the quality
  track): target well under 2 ms TensorRT fp16 at 518x294 with AbsRel at or below tf2-v0;
- **HQ** `refrakt-depth-hq-vN` (non-real-time): MoGe-3 + an edge refiner for pixel-exact occlusion boundaries
  (2D -> 3D parallax layering).

The default model refraktd runs (da2-small) is unchanged. `refraktd --model refrakt-depth-best` and
`--model refrakt-depth-fast` load the latest promoted model of each track.

## Protocol

Per dataset, the held-out split (whole maps / scenes / models, from the dataset's split file; TF2: cp_dustbowl +
pl_badwater as for tf2-v0) is scored like `evaluate.py`: GT at ~540p, prediction resized, per-frame affine fit in
inverse depth, AbsRel / delta1 / edge-band AbsRel / depth-edge F1 (2 px). Tables quote per-set medians;
**combined = mean of the per-set medians** (each game counts the same). A quality model is registered only when
it beats both the registered best and tf2-v0 on the combined score; "beats tf2-v0 on every set" is noted.

## Before multi-game training (TF2 only, 474 held-out frames, all frames)

| model | AbsRel | delta1 | edge F1 |
|---|---|---|---|
| DA2-S pretrained | .185 | .761 | .533 |
| refrakt-depth-tf2-v0 | .1352 | .8497 | .5646 |
| tf2-v1 (v0 + 25 min on MoGe-3-LoRA labels, resumed) | .1362 | .8505 | .5735 |
| MoGe-3 ViT-L SSR0 (teacher) | .111 | .881 | .752 |

tf2-v1 does not beat v0: more TF2-only training has saturated, so the gains have to come from more games.

## Supervision: real engine depth only (from 2026-12-09 ~16:30)

User decision: no training on other models' outputs. From then on every run uses `--no-teacher`: pixels
without valid engine depth (sky, transparent surfaces, viewmodel, HUD) are masked out of the loss; no MoGe-3/DA3
fill, no teacher edge distillation, no KD from a bigger student. MoGe-3 / DA3 remain evaluation baselines
and the HQ refiner's coarse input (the refiner is supervised by engine depth only). The ingested datasets
store every invalid pixel as 0 (sky and viewmodel alike), so no "sky is farthest" constraint is applied
until ingest exports a separate far-plane mask. Models registered before the switch (refrakt-depth-v1..v3,
refrakt-depth-fast-v1..v2) were trained with teacher fill at half weight (TF2 only, about 5 % of pixels) plus small
distillation terms. The main run continues from v3's weights with the new losses (`main2`).

Palworld was out of the training mix from ~16:15 to ~16:50: while it had a 15-30 % share (15:11-16:10) the main
run's cp2077 AbsRel went from .22 to .48. That overlapped an LR-cycle restart, so the cause is unclear. A check of 30
frames each found the Palworld GT mostly consistent (median per-frame Spearman correlation with tf2-v0's
prediction .939, vs .961 on cp2077; 13 % of frames below .6, vs 3 %). Palworld is back at a 15 % share (user's mix:
GMod 50 %, CP2077 20 %, TF2 15 %, Palworld 15 %, size-adjusted); cp2077/tf2 are being watched for a repeat.

## Dataset notes

- **cp2077** (held out: heywood): reversed-Z, long city views; far pixels inflate AbsRel (means of 4-5 for every
  model), so compare medians.
- **palworld** (held out: seg04): third-person, character ~1e4x nearer than the terrain. Every model, tf2-v0
  included, scores delta1 ~.15-.18 and median AbsRel .6 to 6 depending on the frames sampled, and the rank correlation
  between prediction and GT is high on most frames (median .94) but low on about 13 % (TSR at 75 %,
  translucent water/particles). The huge AbsRel comes from the near/far range: the affine fit in inverse
  depth is dominated by the character, so far terrain gets large relative errors. Palworld trains (15 % share;
  its affine_inv depth, UE5 reversed-Z with an infinite far plane, is proportional to inverse depth like cp2077's)
  and is reported per set, but it is kept out of the combined score and the "beats tf2-v0 everywhere" check
  because this metric is unstable there (`REFRAKT_NOT_COMBINED`).

  *Conversion check (2026-12-09 16:50, main2 best, 8 held-out frames, GT vs prediction after the affine fit in
  inverse depth; log-log scatter kept at `~/.cache/refrakt/train-multi/palworld_scatter.png`):* no conversion bug
  found. `_invdepth.npy` holds the raw reversed-Z, which with an infinite far plane is near/z, i.e. inverse depth
  up to scale; eval and training use it directly as inverse depth (same path as cp2077), and the near cluster
  (character, depth 3-10) lies on the diagonal with the far terrain ordered correctly. What differs is the range:
  the p99/p1 ratio of GT inverse depth has a median of **7786** on palworld vs 12 (tf2), 26 (gmod-anime) and 182
  (cp2077). With an affine fit in inverse depth, terrain at about 1/500 of the character's inverse depth sits next
  to the fitted shift, so tiny shift errors become 10-100x depth errors: per-frame AbsRel is 6 to 106, with the
  far 10 % and the near half both affected. A power fit (log inv-GT ~ g log pred) gives AbsRel .30-1.4, with
  exponent g = 4.4 vs 2.3-2.7 on the other sets: the model also compresses palworld's range much more than on
  other games, a real weakness rather than a bug. The 7.11 in promote.log (16:40) was never part of the combined
  score (.1983 = mean of cp2077 / gmod-anime / tf2). Palworld stays out of the combined score and the
  promotion check until a range-robust metric is agreed on (for example AbsRel after a log-depth fit).
- **gmod-anime**: held-out workshop characters and whole maps; `<game>/stylized` = held-out frames tagged
  `stylized` (random bone scales, non-human proportions), reported separately; stylized frames are sampled 2.5x
  in training.

## Effects QA metrics (from 2026-12-09 ~17:00)

The effects QA (GTAO / CRCGI with refrakt-depth-v2 vs engine depth, `$REFRAKT_QA_DIR/v2/`) showed three
artifacts that engine depth does not have: dark halos at soft silhouettes, texture detail read as geometry
(texture copying), and dark blotches in bright sky. Engine depth only (`ml/refrakt_ml/qa_masks.py`) defines:

- **texture copy** (`tex`, lower is better): on pixels where the engine inverse depth is locally planar
  (|Laplacian| < 2 % of the value, eroded away from invalid pixels) and the luminance Sobel gradient is strong
  (> .06), mean |Laplacian| of the aligned predicted inverse depth relative to its value, x100. Perfect depth
  scores about .05-.3; a prediction that modulates depth by 20 % of luminance scores about 1.0 while its AbsRel
  moves only .02, so this metric catches what AbsRel misses.
- **sky farthest** (`sky`, higher is better): share of engine sky / far-plane pixels (invalid depth connected to
  the top border, minus the HUD mask) whose aligned prediction is at least as far as the farthest 2 % of real
  geometry. Sky is 3-23 % of pixels on average (palworld most) and appears in 30-70 % of frames.
- **silhouettes**: edge F1 and the edge-band AbsRel that were already reported.

Training (main and fast tracks, restarted at about 16:55 from their checkpoints) adds two real-depth-only terms:
`--w-flat 1.0` (|Laplacian| of the normalised SSI residual on planar engine depth, 3x on strong colour gradients)
and `--w-sky 0.1` (hinge pushing the aligned prediction on sky pixels to or beyond the 2 % quantile of the real
inverse depth). Neither uses a teacher. Promotion still uses AbsRel; `tex` and `sky` are reported next to it.

## Far range (palworld) and frame hygiene (from 2026-12-09 ~17:30)

- **Far-range loss.** Inverse-depth SSI lets far terrain collapse onto the fitted shift. Training now adds
  `--w-log 0.2`: a scale-invariant log loss (SILog, lambda .85) between the depth implied by the affine-aligned
  prediction and the engine depth, on every frame. The affine fit is detached, and a soft floor with a
  log-growing tail keeps collapsed pixels from dominating. Real depth only. At the restart it read about 1.7-2.1,
  versus about .1 for SSI, so the model's far range is the largest remaining error.
- **Range-robust metrics,** per set:
  - `absrel_pow`: AbsRel after a power fit, log(inv_gt) ~ g log(pred) + c.
  - `logrmse`: log-depth RMSE after that same fit.
  - `g`, "range flattening": the fitted exponent. 1 means the prediction has the engine's depth range; larger
    means it is compressed. At 16:50, g was 4.4 on palworld vs 2.3-2.7 on the other sets.
  - `range`: p99/p1 of the engine inverse depth.

  Palworld is still out of the combined AbsRel; `absrel_pow` and `g` are its scores.
- **Shares** are now gmod .5, palworld .2, cp2077 .15, tf2 .15. Palworld took .05 from cp2077, which is well
  ahead of tf2-v0, so GMod's share is unchanged.
- **Bad frames.** `python -m refrakt_ml.badframes` streams one frame at a time and flags three kinds of frame,
  listed in `~/.cache/refrakt/train-multi/bad_frames/<set>.json`. `load_dataset()` skips them for training and
  evaluation, and the driver rescans incrementally every 30 min.
  - near-black (mean luma < 6);
  - depth missing, non-finite, or valid on < 2 % of pixels;
  - featureless (< 3 % textured pixels) with depth on < 50 % of pixels, such as the camera inside a wall.
    Flat-shaded stylized close-ups with full depth stay.
- **RAM.** Training runs as `systemd-run --user --unit=refrakt-train -p MemoryMax=12G -p MemorySwapMax=2G`, with
  the GPU guard as `refrakt-guard`, after an OOM at 17:12.
  - Dataloader workers 3, prefetch 2.
  - Eval sets are built per evaluation and freed after.
  - npy files are memory-mapped.
  - The HQ refiner is off while a game captures and is stopped when RAM gets short.
  - driver.log records available RAM, unit anon memory and per-job RSS every 5 min.

## Data cleanliness hold (from 2026-12-09 ~18:00)

- **GMod on hold.** Captured GMod depth misses `$translucent` models: anime hair, whole-body translucent skins,
  and bottles where only the opaque labels have depth. A visible character then gets background depth.
  - Until the GMod agent delivers a cleaned frame list, the gmod-anime training share is 0. Shares are
    palworld .4, cp2077 .3, tf2 .3.
  - gmod-anime is out of the combined score (`NOT_COMBINED` default `palworld,gmod-anime`).
  - Promotion is held for both tracks (`track: hold-gmod-clean` in driver.json), and the HQ refiner is off.
  - `refrakt-depth-best` / `refrakt-depth-fast` point back to v3 / fast-v2, which saw no GMod frames.
    v4 saw 19 GMod frames and fast-v3 saw 292; both stay registered but are not aliased.
  - Rollback checkpoints: `~/.cache/refrakt/train-multi/pre-gmod-clean/{quality-v3,fast392-fast-v2}.pt`.
  - GMod returns at .5 with clean frames only, once they are flagged.
- **palworld hud.png was not a HUD.** It marked 60 % of the frame, including the whole top: a thresholded
  scene from a static stretch of capture. Since 15:32 it zeroed the training weight on those pixels of every
  palworld frame.
  - Fix: a hud.png covering more than 20 % of the frame is now ignored with a warning (`qa_masks.hud_mask`).
  - The palworld sample cache was rebuilt.
  - Palworld's real HUD (minimap, bars, prompts) is therefore unmasked for now. It has scene depth under it,
    which is label noise and should get a proper mask from the capture side.
- **Generic "visible but not in depth" check** (`python -m refrakt_ml.qa_translucent`, report only, nothing
  dropped; 120 frames per set; examples in `~/.cache/refrakt/train-multi/qa-translucent/<set>_top.jpg`).

  | set | strong silhouettes without depth edge, median share | frames > .7 | frames with sky-depth pixels | of those, textured sky > 5 % |
  |---|---|---|---|---|
  | tf2 | .49 | 17 % | 61 | 20 % |
  | cp2077 | .51 | 24 % | 51 | 31 % |
  | palworld | .61 | 33 % | 0 (bad HUD at the time) | – |
  | gmod-anime | .57 | 30 % | 35 | **77 %** |

  The silhouette number does not separate the sets by itself, because decals, signs and rock texture also
  give colour edges without depth edges. The examples are what matter:
  - **GMod:** whole characters are missing from depth, not only translucent ones (a gm_construct citizen, a
    stage character on a FNaF map). On gm_lunarbase, walls and machines are missing, so the far-plane mask
    covers indoor geometry. That explains the 77 % textured "sky", against 20–31 % elsewhere.
  - **TF2:** chain-link fences (alpha-tested) are not in depth.
  - **Palworld:** swimming frames show the character only faintly in depth under the water-surface plane, and
    HUD icons sit on scene depth.
  - **Cyberpunk:** the top frames are mostly signs and holograms with flat depth, i.e. decal-like and harmless.

## Clean restart (2026-12-09 ~18:12)

- **Restarted from GMod-free checkpoints.** Coordinator decision: no weights that saw uncleaned GMod.
  - Main restarted from `pre-gmod-clean/quality-v3.pt` (out `main3`); fast392 from
    `pre-gmod-clean/fast392-fast-v2.pt` (out `fast-392-clean`).
  - Recipe unchanged: flat / sky / log terms, no distillation, bad-frame filter, HUD guard.
  - Shares: palworld .4, cp2077 .3, tf2 .3, GMod 0.
  - The contaminated runs `main2` and `fast-392` are kept as archives, not deleted.
  - Promotion is allowed again for these clean runs.
- **HUD masks built from the data** (`python -m refrakt_ml.hud_build`, 200 frames spread over each set).
  - A pixel is HUD when its colour stays constant, or when it carries a strong edge at the same position in
    at least 40 % of frames (blended or changing HUD), then closed and dilated by 3 px.
  - Palworld: 5.2 % of the frame. It covers the compass, quest text, hotbar, health and stamina bars,
    bottom-right panel and version string. Preview: `~/.cache/refrakt/train-multi/hud/palworld_preview.jpg`.
  - cp2077 and tf2 have no HUD (captured without one), so their empty hud.png files are correct.
  - The built mask, `~/.cache/refrakt/train-multi/hud/<set>.png`, wins over the capture's hud.png.
    Cached samples get their own key, so the cache is rebuilt with it.
- **Void frames.** In tf2, 135 frames are dropped: more than 40 % pure-black pixels with no depth there. These
  are views from outside the map, plus some high views with an unrendered black skybox:
  - pl_upward 37, cp_dustbowl 32, cp_badlands 21, pl_badwater 18, ctf_2fort 14, koth_harvest 13.

  With the 8 black and 2 featureless frames, 145 of 1352 tf2 frames (10.7 %) are dropped; the other sets have
  none flagged.
- **Not easy to detect without masks; listed, not masked:**
  - TF2 chain-link fences (alpha-tested, not in depth: the far scene's depth shows through the fence).
  - Palworld swimming frames (the character under the water-surface plane barely shows in depth).

## Newer pretrained bases: Depth Anything 3 vs ours (2026-12-10, zero-shot)

Held-out sets, up to 150 frames each, at the model's input size. TensorRT fp16 latency is the minimum over 300 runs
on the RTX card while training and a GMod capture shared the GPU (ratios are reliable, absolutes slightly high).
DA3MONO-L latency was not measured (ViT-L, not a realtime candidate).

| model | accuracy % | within 25 % (d1) | edges correct % (eF1) | |log g| | ms/frame (TRT fp16, min) | cp2077 acc % | tf2 acc % | gmod acc % | gmod-styl acc % | palworld d1 % / edges % | anime-3D d1 % / edges % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| refrakt v6 (518) | 84.0 | 81.4 | 51.1 | 0.42 | 1.70 | 82.8 | 85.0 | 84.2 | 85.8 | 19 / 29 | 48 / 64 |
| refrakt fast-v3 (392) | 79.2 | 76.4 | 40.7 | 0.43 | 1.02 | 76.6 | 83.8 | 77.3 | 73.1 | 18 / 35 | 47 / 57 |
| DA2-S zero-shot (518) | 25.0 | 78.7 | 53.4 | 0.27 | 1.69 | -89.7 | 82.1 | 82.7 | 83.8 | 18 / 34 | 53 / 65 |
| DA3-S zero-shot (518) | 76.2 | 68.2 | 33.6 | 0.43 | 2.13 | 76.5 | 74.2 | 77.8 | 76.4 | 17 / 31 | 35 / 44 |
| DA3-S zero-shot (392) | 74.7 | 67.1 | 22.6 | 0.51 | 1.30 | 73.6 | 75.1 | 75.4 | 66.0 | 18 / 26 | 34 / 33 |
| DA3-B zero-shot (518) | 79.1 | 74.5 | 42.4 | 0.32 | 4.70 | 76.7 | 79.1 | 81.4 | 79.4 | 15 / 31 | 38 / 46 |
| DA3-B zero-shot (392) | 77.0 | 70.3 | 31.7 | 0.38 | 2.82 | 75.8 | 77.6 | 77.5 | 69.6 | 15 / 29 | 36 / 37 |
| DA3MONO-L zero-shot (518) | 81.1 | 76.0 | 50.0 | 0.20 | - | 77.9 | 83.6 | 81.8 | 79.0 | 18 / 39 | 46 / 70 |

accuracy = 100 - median AbsRel % (affine fit in inverse depth); combined columns = mean over cp2077, tf2, gmod (gmod-stylized is a subset of gmod). palworld and anime-3D have a ~1000x depth range where AbsRel breaks down; they show within-25 % / edges-correct % and are not in the combined score.

- DA2-S's -89.7 % on cp2077 is its known far-range failure (median AbsRel 1.9 there).
- Licences (HF model cards): DA3-SMALL, DA3-BASE, DA3MONO-LARGE, DA3METRIC-LARGE, DA3-LARGE-1.1 Apache-2.0;
  DA3-LARGE (1.0), DA3-GIANT, DA3NESTED-GIANT-LARGE CC-BY-NC-4.0 (not usable); MoGe-3 vitl / vitg MIT.
- Zero-shot, none of the DA3 models beats our fine-tuned v6 (84.0 %); DA3-S is below DA2-S's fine-tuned students and
  slower (2.1 vs 1.7 ms at 518); DA3MONO-L is the best zero-shot model (81.1 %, best range |log g| 0.20, 70 % edges
  on anime-3D) and the candidate base for the HQ / parallax track.
- ggst (anime-3D) masks: hit VFX (bright saturated pixels, dilated) and the skybox plateau are invalid
  (`refrakt_ml/vfx_mask.py`, preview `~/.cache/refrakt/train-multi/qa-vfx/ggst_vfx.jpg`); frames > 3 % VFX dropped.

## Release paths and promotion gates (from 2026-12-10)

**In-game (quality / fast tracks)**
- Every candidate is exported to ONNX and built with TensorRT fp16, like refraktd does.
- It is timed against the current default (v6) in the same process: 10 interleaved A/B rounds of 60 iterations, then the median and p95 over all iterations. VRAM is the engine's weights plus its activation memory.
- `refrakt-depth-best` moves only if the candidate meets all of these:
  - beats the default on every held-out set;
  - passes the art check (flat-background score ≤ v6's on `$REFRAKT_TEST_IMAGES`);
  - median ≤ 1.05 × v6;
  - p95 ≤ 1.10 × v6.

**HQ / parallax (track hq, `refrakt-depth-hq-vN`)**
- The model is released and run offline in PyTorch fp32, as `refrakt-depth-hq-vN.pt` plus a `.json` sidecar with `"runtime": "pytorch-fp32"`.
- bf16 is allowed only after an edge parity check.
- There is no ONNX and no TensorRT engine: the parallax project needs pixel-exact edges.
- Promotion scores, art-checks and times HQ candidates in fp32. HQ is not subject to the in-game speed gate, but its ms are reported.

Parity check behind this decision (DA3-Mono-L zero-shot, 518x294, 50 frames per set; accuracy / within 25 % / edges correct, %):

| set | PyTorch fp32 | TensorRT fp16 |
|---|---|---|
| cp2077 | 77.8 / 78.3 / 38.4 | 77.7 / 78.2 / 36.9 |
| tf2 | 85.4 / 81.8 / 61.3 | 85.4 / 81.7 / 61.3 |
| gmod-anime | 81.3 / 71.2 / 51.8 | 81.4 / 70.9 / 51.7 |
| anime-3D (ggst) | 55.7 / 46.6 / 72.5 | 55.6 / 46.4 / 71.1 |

- Per-pixel relative error of inverse depth: median 0.13 %, but p99 316 % (fp16 constant clipping), with no non-finite frames.
- fp16 keeps accuracy and within-25 %, but loses 1.4–1.5 edge points on cp2077 and ggst.

Speed and art check, same run (2026-12-10 22:15–22:36; TensorRT fp16 at 518x294 against v6; flat-background score, lower = flatter):

| model | combined accuracy / within 25 % / edges, % | median ms (v6) | p95 ms (v6) | flat score |
|---|---|---|---|---|
| v6 (default) | 83.5 / 79.3 / 49.4 | - | - | 2.52 |
| v7 | 84.0 / 80.7 / 49.1 | 1.757 (1.735) | 2.225 (2.025) | 2.21 |
| main5 best (step ~39k) | 83.5 / 81.3 / 50.0 | 1.751 (1.746) | 1.872 (1.872) | 1.75 |
| DA3-Mono-L zero-shot (HQ base) | see table above | 11.70 (1.74) | 12.54 (1.78) | 1.33 |

## refrakt-depth-v11 - default (2026-12-14)

G@15k with weight averaging (EMA 0.999), from the from-base G run (DA2-S, F mix, B recipe, no halo loss,
`exp/base-G/ema15000.pt`). The user approved it as the default, and `refrakt-depth-best` points at it. v6 stays
on disk for rollback. It passes every hard guard of the from-base eval: accuracy vs v6, sep_global / bleed_global,
photo noise and photo flat. Its photo flat score is 0.42, against v6 2.52 and B@20k 1.60. TensorRT fp16 A/B
(H paused): median 1.697 / p95 1.700 ms against v6's 1.705 / 1.709 ms, 72 MB each. refraktd TensorRT p50 2.96 ms.
Two gates are waived by the user's decision:
- palworld `d1_cap` against v6 (Palworld is eval-only and its HUD cannot be removed);
- wobble (mean 2.19 % against v6 2.94; the real-game pans are 1.3-1.8x v6 at under 1 % of the depth range,
  not visible by eye).

## refrakt-depth-v10 (2026-12-14)

E@15k of the from-base E arm (DA2-S, B recipe + 5 % halo loss; `exp/base-E/step15000.pt`), registered by hand
after promote.py crashed on a half-written dataset index. The user approved installing it. promote's post-effect
rule against v9 failed only on the palworld `d1_cap` guard (-4.4 points), tf2 accuracy and wobble. The palworld
gate is waived: Palworld is eval-only from 2026-12-14 (its HUD cannot be removed). It is not the default:
`refrakt-depth-best` stays v6 pending the wobble review. Wobble (tools/depth-flicker 'raw', % of depth range):
mean 2.09 vs v6 2.94. The mean is lower because of the anime sequences (gmod pan 3.25 vs 6.74, ggst chains
3.9-5.3 vs 6.0-8.0), but the real-game pans and jitters are 1.5-2x v6 (tf2 / cp2077 / palworld 0.23-0.93 vs
0.13-0.76).

## Results (auto-generated)

<!-- auto:begin -->
Held-out sets (median AbsRel / delta1 / edge F1 per set; combined = mean of per-set medians; '<game>/stylized' = held-out stylized characters, reported separately, not in the combined score), latest scoring 2026-12-14 12:24:01:

Effects-QA columns (combined sets, see 'Effects QA metrics' below): texture copy (lower is better), sky farthest share (higher is better); '—' = scored before these metrics existed.

| model | input | combined AbsRel | combined delta1 | combined edge F1 | texture copy | sky farthest | cp2077 | anime-3D (ggst) | gmod-anime | gmod-anime/hero-test | gmod-anime/hero-test-focus | gmod-anime/stylized | gmod-anime/void | palworld | synth-maps | synth-maps-posed | synth-maps-posed/synth-focus | synth-maps/synth-focus | synth-posed | synth-posed/synth-focus | synth-studio | synth-studio/synth-focus | tf2 | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| refrakt-depth-tf2-v0 (reference) | 518x294 | **0.2381** | 0.811 | 0.553 | 1.424 | 0.930 | 0.384 / 0.835 / 0.516 | 0.474 / 0.463 / 0.655 | 0.187 / 0.752 / 0.568 | — | — | 0.178 / 0.763 / 0.563 | — | 6.220 / 0.162 / 0.365 | — | — | — | — | — | — | — | — | 0.143 / 0.847 / 0.576 |  |
| DA2-Small pretrained (reference) | 518x294 | **0.7587** | 0.787 | 0.494 | 1.928 | 0.981 | 1.897 / 0.826 / 0.483 | 1.583 / 0.525 / 0.653 | 0.200 / 0.757 / 0.433 | — | — | 0.279 / 0.720 / 0.473 | — | 4.033 / 0.182 / 0.338 | — | — | — | — | — | — | — | — | 0.179 / 0.778 / 0.566 | scored 2026-12-10 19:54:46 |
| MoGe-3 ViT-L SSR0, full res (teacher reference) | 1918x1078 | **0.1065** | 0.883 | 0.714 | 1.755 | 0.000 | 0.091 / 0.892 / 0.720 | 0.619 / 0.545 / 0.752 | 0.124 / 0.863 / 0.644 | — | — | 0.144 / 0.811 / 0.655 | — | 1.042 / 0.217 / 0.350 | — | — | — | — | — | — | — | — | 0.104 / 0.893 / 0.777 | scored 2026-12-10 19:54:46 |
| refrakt-depth-v1 (quality) | 518x294 | **0.2216** | 0.837 | 0.555 | — | — | 0.296 / 0.845 / 0.551 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 0.148 / 0.829 / 0.559 | da2s, step 10534; refraktd TRT p50 20.93 ms (min 6.08) |
| refrakt-depth-v2 (quality) | 518x294 | **0.1861** | 0.843 | 0.582 | — | — | 0.226 / 0.847 / 0.578 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 0.146 / 0.839 / 0.586 | da2s, step 18749; refraktd TRT p50 19.64 ms (min 4.71) |
| refrakt-depth-v3 (quality) | 518x294 | **0.1603** | 0.833 | 0.534 | — | — | 0.166 / 0.839 / 0.533 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | 0.155 / 0.826 / 0.535 | da2s, step 25472; TRT check failed |
| refrakt-depth-fast-v1 (fast) | 392x224 | **2.0382** | 0.551 | 0.343 | — | — | 0.275 / 0.754 / 0.398 | — | — | — | — | — | — | 5.660 / 0.142 / 0.211 | — | — | — | — | — | — | — | — | 0.179 / 0.757 / 0.419 | da2s, step 0; TRT check failed |
| refrakt-depth-fast-v2 (fast) | 392x224 | **0.2255** | 0.788 | 0.449 | — | — | 0.288 / 0.792 / 0.444 | — | — | — | — | — | — | 12.534 / 0.153 / 0.209 | — | — | — | — | — | — | — | — | 0.163 / 0.783 / 0.455 | da2s, step 1465; refraktd TRT p50 1.14 ms (min 1.11) |
| refrakt-depth-v4 (quality) | 518x294 | **0.1566** | 0.833 | 0.552 | — | — | 0.174 / 0.844 / 0.545 | — | — | — | — | — | — | 27.695 / 0.150 / 0.216 | — | — | — | — | — | — | — | — | 0.139 / 0.823 / 0.559 | da2s, step 33807; refraktd TRT p50 1.85 ms (min 1.82); beats tf2-v0 on every set |
| refrakt-depth-fast-v3 (fast) | 392x224 | **0.2095** | 0.760 | 0.437 | — | — | 0.231 / 0.800 / 0.449 | — | 0.246 / 0.670 / 0.393 | — | — | 0.246 / 0.670 / 0.388 | — | 11.954 / 0.168 / 0.230 | — | — | — | — | — | — | — | — | 0.151 / 0.810 / 0.469 | da2s, step 7008; refraktd TRT p50 5.82 ms (min 1.14) |
| refrakt-depth-v5 (quality) | 518x294 | **0.1859** | 0.783 | 0.486 | 0.997 | 0.696 | 0.165 / 0.845 / 0.533 | — | 0.226 / 0.712 / 0.385 | — | — | 0.216 / 0.732 / 0.395 | — | 27.743 / 0.155 / 0.300 | — | — | — | — | — | — | — | — | 0.167 / 0.791 / 0.540 | da2s, step 0; refraktd TRT p50 8.77 ms (min 1.87) |
| refrakt-depth-v6 (quality) | 518x294 | **0.1692** | 0.792 | 0.470 | 0.871 | 0.000 | 0.172 / 0.804 / 0.490 | — | 0.186 / 0.762 / 0.367 | — | — | 0.177 / 0.767 / 0.360 | — | 10.926 / 0.187 / 0.289 | — | — | — | — | — | — | — | — | 0.150 / 0.811 / 0.553 | da2s, step 1567; refraktd TRT p50 8.03 ms (min 1.88) |
| refrakt-depth-v7 (quality) | 518x294 | **0.1668** | 0.810 | 0.490 | 0.834 | 0.000 | 0.169 / 0.833 / 0.513 | 3.186 / 0.504 / 0.644 | 0.181 / 0.794 / 0.402 | — | — | 0.220 / 0.746 / 0.360 | — | 18.703 / 0.167 / 0.285 | — | — | — | — | — | — | — | — | 0.151 / 0.803 / 0.554 | da2s, step 18330; refraktd TRT p50 10.21 ms (min 3.56) |
| refrakt-depth-v8 (quality) | 518x294 | **0.1508** | 0.831 | 0.577 | 0.961 | 0.000 | 0.173 / 0.849 / 0.522 | 3.326 / 0.503 / 0.662 | 0.134 / 0.822 / 0.630 | — | — | 0.138 / 0.833 / 0.620 | — | 18.159 / 0.162 / 0.298 | — | — | — | — | — | — | — | — | 0.145 / 0.821 / 0.577 | da2s, step 74125; refraktd TRT p50 8.82 ms (min 2.08); TRT fp16 A/B median 1.692 / p95 1.716 ms, VRAM 72 MB (default 1.68 / 1.707 ms); art flat 3.676 (v6 2.519) |
| refrakt-depth-v9 (quality) | 518x294 | **0.1405** | 0.853 | 0.573 | 0.941 | 0.000 | 0.155 / 0.856 / 0.529 | 3.001 / 0.503 / 0.672 | 0.127 / 0.859 / 0.614 | — | — | 0.144 / 0.817 / 0.591 | — | 16.238 / 0.165 / 0.300 | — | — | — | — | — | — | — | — | 0.139 / 0.842 / 0.577 | da2s, step 102000; refraktd TRT p50 2.10 ms (min 2.01); beats tf2-v0 on every set; TRT fp16 A/B median 1.7 / p95 1.719 ms, VRAM 72 MB (default 1.693 / 1.716 ms); art flat 4.049 (v6 2.519) |
| refrakt-depth-v10 (quality) | 518x294 | **0.1353** | 0.853 | 0.729 | 1.987 | 0.396 | 0.272 / 0.694 / 0.596 | 0.464 / 0.549 / 0.690 | 0.152 / 0.798 / 0.622 | 0.216 / 0.707 / 0.589 | 0.229 / 0.677 / 0.525 | 0.157 / 0.797 / 0.593 | 0.044 / 0.987 / 0.932 | 12.650 / 0.171 / 0.308 | 0.143 / 0.827 / 0.751 | 0.130 / 0.861 / 0.741 | 0.115 / 0.878 / 0.790 | 0.149 / 0.828 / 0.778 | 0.060 / 0.986 / 0.918 | 0.058 / 0.990 / 0.920 | 0.046 / 0.992 / 0.927 | 0.053 / 0.994 / 0.937 | 0.145 / 0.812 / 0.545 | da2s, step 15000; refraktd TRT p50 3.54 ms (min 2.13); TRT fp16 A/B median 1.698 / p95 1.726 ms, VRAM 72 MB (default 1.702 / 1.726 ms) |
| refrakt-depth-v11 (quality) | 518x294 | **0.1295** | 0.865 | 0.733 | 1.917 | 0.395 | 0.261 / 0.713 / 0.597 | 0.450 / 0.543 / 0.692 | 0.148 / 0.832 / 0.618 | 0.205 / 0.743 / 0.585 | 0.218 / 0.691 / 0.530 | 0.153 / 0.807 / 0.588 | 0.038 / 0.989 / 0.934 | 22.335 / 0.152 / 0.290 | 0.133 / 0.846 / 0.760 | 0.125 / 0.867 / 0.755 | 0.107 / 0.908 / 0.784 | 0.131 / 0.847 / 0.774 | 0.053 / 0.987 / 0.916 | 0.053 / 0.991 / 0.922 | 0.046 / 0.991 / 0.925 | 0.049 / 0.994 / 0.942 | 0.141 / 0.819 / 0.557 | da2s, step 15000; refraktd TRT p50 2.96 ms (min 2.27); TRT fp16 A/B median 1.697 / p95 1.7 ms, VRAM 72 MB (default 1.705 / 1.709 ms) |

Each row was scored when it was registered (later rows may include more held-out sets). `refraktd --model refrakt-depth-best` / `refrakt-depth-fast` load the latest of each track; the default model is unchanged.


Range flattening per set (fitted exponent g: 1 = engine range, > 1 compressed, < 1 over-expanded; track |log g|) / AbsRel after the power fit, latest models:

| model | cp2077 | anime-3D (ggst) | gmod-anime | gmod-anime/hero-test | gmod-anime/hero-test-focus | gmod-anime/stylized | gmod-anime/void | palworld | synth-maps | synth-maps-posed | synth-maps-posed/synth-focus | synth-maps/synth-focus | synth-posed | synth-posed/synth-focus | synth-studio | synth-studio/synth-focus | tf2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| refrakt-depth-tf2-v0 (reference) | 1.59 / 0.264 | 2.43 / 1.520 | 1.29 / 0.170 | — | — | 1.26 / 0.154 | — | 1.23 / 1.711 | — | — | — | — | — | — | — | — | 1.17 / 0.124 |
| refrakt-depth-v8 | 0.87 / 0.254 | 1.22 / 0.746 | 0.57 / 0.198 | — | — | 0.58 / 0.191 | — | 0.80 / 0.727 | — | — | — | — | — | — | — | — | 0.57 / 0.204 |
| refrakt-depth-v9 | 0.86 / 0.246 | 1.31 / 0.967 | 0.57 / 0.200 | — | — | 0.60 / 0.207 | — | 0.83 / 0.727 | — | — | — | — | — | — | — | — | 0.58 / 0.204 |
| refrakt-depth-v10 | 0.74 / 0.452 | 1.08 / 3.778 | 0.57 / 0.210 | 0.60 / 0.339 | 0.60 / 0.343 | 0.57 / 0.225 | 0.19 / 0.157 | 0.69 / 1.083 | 0.62 / 0.202 | 0.61 / 0.202 | 0.61 / 0.186 | 0.63 / 0.221 | 0.33 / 0.129 | 0.34 / 0.114 | 0.28 / 0.117 | 0.29 / 0.114 | 0.55 / 0.198 |
| refrakt-depth-v11 | 0.82 / 0.579 | 1.14 / 4.196 | 0.61 / 0.195 | 0.65 / 0.314 | 0.65 / 0.329 | 0.60 / 0.205 | 0.19 / 0.144 | 0.73 / 1.026 | 0.64 / 0.179 | 0.65 / 0.186 | 0.67 / 0.150 | 0.67 / 0.170 | 0.37 / 0.121 | 0.38 / 0.104 | 0.32 / 0.103 | 0.32 / 0.104 | 0.60 / 0.174 |

TensorRT latency, RTX 5060 Ti (`refrakt_ml.trt_bench`, enqueueV3 timed with CUDA events, 300 iterations, GPU otherwise idle unless noted):

| model | input | precision | min ms | p50 ms | p99 ms | GPU util/mem at start |
|---|---|---|---|---|---|---|
| refrakt-depth-tf2-v0 | 518x294 | fp16 | 1.71 | 1.73 | 1.85 | 99, 2114 |
| refrakt-depth-tf2-v0 | 518x294 | int8 | 2.00 | 2.02 | 2.98 | 99, 2122 |
| refrakt-depth-best | 518x294 | fp16 | 1.71 | 1.73 | 1.89 | 99, 2114 |
| refrakt-depth-best | 518x294 | int8 | 1.97 | 2.00 | 2.09 | 99, 2121 |
| da2s | 392x224 | fp16 | 1.01 | 1.03 | 1.21 | 98, 2113 |
| da2s | 392x224 | int8 | 1.03 | 1.04 | 1.19 | 98, 2121 |
| da2s | 322x182 | fp16 | 0.85 | 0.96 | 1.08 | 98, 2123 |
| da2s | 322x182 | int8 | 0.77 | 0.77 | 1.06 | 33, 2125 |
| da2s-l8 | 518x294 | fp16 | 1.27 | 1.29 | 1.38 | 98, 2119 |
| da2s-l8 | 518x294 | int8 | 1.49 | 1.51 | 1.69 | 98, 2127 |
| da2s-l8 | 392x224 | fp16 | 0.76 | 0.78 | 0.94 | 97, 2129 |
| da2s-l8 | 392x224 | int8 | 0.79 | 0.87 | 1.00 | 97, 2131 |
| da2s-l6 | 518x294 | fp16 | 1.06 | 1.09 | 1.17 | 98, 2119 |
| da2s-l6 | 392x224 | fp16 | 0.66 | 0.68 | 0.81 | 77, 2123 |
| cnn-mnv4m | 518x294 | fp16 | 0.58 | 0.60 | 0.85 | 96, 2117 |
| cnn-mnv4m | 518x294 | int8 | 0.77 | 0.79 | 1.30 | 96, 2125 |
| cnn-effvitb1 | 518x294 | fp16 | 0.77 | 0.82 | 1.25 | 96, 2119 |
<!-- auto:end -->

## How it runs

`nohup python -m refrakt_ml.driver --config ~/.cache/refrakt/train-multi/driver.json --reserve-gb 3 &`
(work dir `~/.cache/refrakt/train-multi`; `driver.log`, per-job logs, `zoo/zoo.json`). While a capture agent
holds `capture-slot-1.lock` the jobs run VRAM-capped (game + training < 13.5 GB, >= 2.5 GB free; the optional
fast job is the first to go); when no game runs they restart with bigger batches. New datasets are folded in
within 15 min of their split file appearing; teacher labels (MoGe-3 + DA3MONO) are computed in full mode only
for frames where engine depth is missing. Each new best is promoted (ONNX export with parity check, refraktd
TensorRT engine build + inference, registration, this file, a commit). `touch PAUSE` in the work dir
SIGSTOPs everything (user playing); `gpu_guard` adds a VRAM floor and stops all jobs on an Xid.
