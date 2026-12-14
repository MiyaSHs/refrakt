<!-- SPDX-License-Identifier: MIT-0 -->
# Post-mode upscaling (Overlay mode)

The user asked on 2026-12-14 for the best upscaler in Overlay mode, not just FSR 1.

## How it works

In Overlay mode the game renders below the output resolution inside nested gamescope (`-w/-h`). The refrakt hook runs the effects at that game resolution on layer 0, before gamescope's own filter pass. That filter (`-F`) then upscales the frame inside the composite it already does.

The filters are gamescope's own shaders, so nothing new is vendored. They add only their GPU time. There is no extra queued frame, so the latency they add is that GPU time: about 0.2 to 0.4 ms (see the GPU table below).

### Settings and precedence

The filter is picked from these sources, highest first:

1. `refrakt run --upscaler auto|fsr|sgsr|nis|linear|nearest|pixel` (CLI flag).
2. `games.ini [game.<id>] upscaler` (`refrakt games set <id> --upscaler ...`).
3. `refrakt.ini [upscale] filter` (also the panel: Settings → Upscaler).
4. The game hint in `data/game_hints.json` (`"upscale": {filter, render_scale, reason}`, per game or per engine).
5. auto.

The render scale (output / game) is picked the same way:

1. `--render-scale 1.5` (also accepts `67%`).
2. `games.ini` `render_scale`.
3. `refrakt.ini [upscale] render_scale` (panel: Game resolution Native / 75 / 67 / 50 %).
4. The hint.
5. Default 1, which means native: no upscaling and no `-F`.

Sharpness is `[upscale] sharpness`, in gamescope units (0 is the sharpest, up to 20). If it is not set, each filter uses its own default: SGSR 5, FSR 2, NIS 16. If the user passes their own `-g "-F ..."` or `--sharpness`, that always wins.

### What auto does

auto takes the first filter in `UPSCALE_AUTO_ORDER` = SGSR, FSR, linear that both:

- this gamescope supports (it checks the binary for `sgsr`; older builds fall back to FSR), and
- costs at most 8 % of the frame time at the output size.

The cost is extra ms per output megapixel over the plain linear composite, measured below.

At 4K the extra costs are SGSR +0.16 ms and FSR +0.26 ms. Both fit even at 240 Hz: the budget there is 0.33 ms.

## Offline evaluation (tools/upscale-eval)

### Data

`make_data.py` builds the test set:

- Native 1536x864 crops. The stills are panned by an exact number of pixels per frame:
  - Cyberpunk fence / street / foliage (photo);
  - TF2 (stylized);
  - a GMod anime model and Guilty Gear Strive (anime / cel);
  - a fast textured foreground disc over a pan (ghosting).
- A real GMod clip (41 frames).
- Each set is downscaled ×1.5 and ×2 (area filter). A synthetic HUD (text plus a crosshair) is drawn at native size and area-downscaled for the game-resolution input. The scores compare the upscaled frames against the native ones.

### Metrics

`metrics.py` scores each frame against native on:

- PSNR, SSIM (Y channel) and LPIPS-alex.
- sharp: gradient ratio on the reference's strongest edges.
- ring: overshoot of the local min/max, in 8-bit levels.
- HUD PSNR / HUD sharp: on the HUD mask only.
- flicker: temporal change in excess of the reference, after removing the known pan.
- ghost x: error on the trail behind the moving disc, relative to the frame.

### Methods

| Name | What it is |
|---|---|
| `linear` / `fsr` / `sgsr` / `nis` | gamescope's exact shaders (EASU+RCAS, SGSR1+RCAS, NIS), run by `upscale_eval.cpp` with the host constants gamescope uses. `@S` = `--sharpness S`. |
| `lanczos` | OpenCV reference. |
| `a4k_m` / `a4k_vl` / `a4k_rm` | Anime4K CNN x2 M / VL / Restore+M, run through ffmpeg libplacebo. |
| `t_*` | FSR2-style temporal upscaler with zero jitter (`temporal_ref.py`, our own torch code). It uses Lanczos upsampling, bicubic history reprojection, a YCoCg clamp, depth disocclusion, an accumulation cap of 12 and RCAS. `gt` uses exact motion and `est` uses DIS optical flow (the stand-in for NVOF / compute motion). `_hud` resets history under the HUD mask. |

### Results: frame means, synthetic sequences (photo, stylized, anime)

The `sgsr@5` / `fsr` / `nis@16` rows are the settings `refrakt run` uses.

**×1.5 (e.g. 1440p → 4K):**

| method | PSNR | LPIPS | ring | HUD PSNR | HUD sharp | flicker | ghost x |
|---|---|---|---|---|---|---|---|
| linear | 29.74 | 0.134 | 0.03 | 15.56 | 0.59 | 0.61 | 1.17 |
| fsr (sharpness 2) | 31.36 | 0.047 | 0.70 | 17.65 | 0.74 | 1.73 | 0.99 |
| sgsr (2, gamescope default) | 31.35 | 0.046 | 1.09 | 18.23 | 0.84 | 1.98 | 0.95 |
| **sgsr@5** | 31.85 | **0.037** | 0.47 | **18.25** | **0.84** | 1.60 | 0.98 |
| nis (2, gamescope default) | 28.65 | 0.104 | 4.61 | 17.34 | 0.95 | 2.42 | 0.84 |
| nis@16 | 31.86 | 0.062 | 0.45 | 18.07 | 0.78 | 1.13 | 1.04 |
| lanczos | 31.77 | 0.085 | 0.15 | 17.86 | 0.75 | 0.80 | 1.14 |
| Anime4K M | 31.67 | 0.098 | 0.05 | 17.69 | 0.76 | 0.63 | 1.08 |
| Anime4K VL | 31.97 | 0.097 | 0.04 | 18.04 | 0.77 | 0.64 | 1.08 |
| temporal, est. motion + HUD mask | 31.95 | 0.052 | 0.54 | 17.88 | 0.74 | 0.48 | 1.43 |
| temporal, exact motion + HUD mask | 32.20 | 0.052 | 0.51 | 17.88 | 0.74 | 0.14 | 1.65 |

**×2 (e.g. 1080p → 4K, 720p → 1440p):**

| method | PSNR | LPIPS | ring | HUD PSNR | HUD sharp | flicker | ghost x |
|---|---|---|---|---|---|---|---|
| linear | 28.21 | 0.197 | 0.16 | 14.15 | 0.47 | 0.86 | 1.21 |
| fsr | 29.72 | 0.084 | 0.49 | 16.08 | 0.66 | 2.22 | 1.03 |
| sgsr | 29.71 | 0.075 | 1.01 | 16.78 | 0.79 | 2.74 | 0.93 |
| **sgsr@5** | 30.10 | **0.073** | 0.48 | 16.80 | 0.78 | 2.24 | 0.96 |
| nis | 26.68 | 0.158 | 5.55 | 15.16 | 0.88 | 3.48 | 0.85 |
| nis@16 | 29.76 | 0.127 | 0.68 | 16.07 | 0.70 | 1.68 | 1.06 |
| Anime4K VL | **31.19** | 0.110 | 0.22 | **17.61** | **0.80** | 1.29 | 0.95 |
| temporal, est. motion + HUD mask | 29.93 | 0.110 | 0.44 | 16.00 | 0.65 | 0.66 | 1.37 |
| temporal, exact motion + HUD mask | 30.07 | 0.116 | 0.36 | 16.00 | 0.65 | 0.17 | 1.64 |

**Real GMod clip** (estimated motion only):

| scale | fsr | sgsr@5 | nis | Anime4K VL | temporal est. |
|---|---|---|---|---|---|
| ×1.5 PSNR / LPIPS | 28.26 / 0.054 | 28.58 / **0.045** | 23.00 / 0.119 | 29.14 / 0.103 | 28.51 / 0.078 |
| ×2 PSNR / LPIPS | 26.39 / 0.102 | 26.47 / **0.086** | 21.29 / 0.184 | 27.98 / 0.114 | 26.59 / 0.136 |

The per-class tables (photo / stylized / anime / clip) come from `tools/upscale-eval/report.py`.

### Comparison sheets

The sheets are in `$REFRAKT_QA_DIR/upscale/`: native compared with each method, 2× nearest crops. They cover fence bars, HUD text over a pan, GGST cel art, the anime model, the fast disc's trail, the real clip and foliage.

## GPU cost

Measured on an RTX 5060 Ti (shared with training), median ms of the filter passes in `refrakt-upscale-eval --time`:

| filter | 1440p → 4K | 1080p → 1440p | 1080p → 4K |
|---|---|---|---|
| linear (gamescope's plain composite) | 0.21 | 0.10 | 0.21 |
| FSR 1 (EASU + RCAS) | 0.47 | 0.21 | 0.46 |
| SGSR 1 + RCAS | 0.37 | 0.17 | 0.38 |
| NIS | 0.50 | 0.24 | 0.48 |

The other candidates:

- **Anime4K** (libplacebo, rough: `time_anime4k.sh`):
  - CNN_x2_M: +5.9 ms (→ 1440p) and +6.6 ms (→ 4K).
  - CNN_x2_VL: +20 and +26 ms.
- **Temporal** (FSR2-style), estimated from refrakt's existing passes at 4K: accumulate about 2.2 ms plus compute motion about 1.3 ms (docs/motion-results.md). It also needs depth.
- **DLSS RR / dlssd as an upscaler** (`refrakt-ngx-probe --out-size --quality`). NGX accepts render < output. Wall ms per frame:

  | config | wall ms |
  |---|---|
  | 1440p → 4K quality | 21–45 |
  | 1080p → 4K performance | 17–28 |
  | 1080p → 1440p quality | 9–22 |
  | 720p → 1080p | 4.7–10 |

## Verdict

- **Winner: SGSR 1 + RCAS at sharpness 5, the new auto.** Of the filters that fit a sub-ms budget, it has:
  - the best LPIPS at both scales and on the real clip;
  - PSNR above FSR 1;
  - the crispest HUD text;
  - ringing equal to FSR's;
  - the lowest cost: +0.16 ms at 4K, below FSR 1.
- **Two settings changes from the stock gamescope defaults:**
  - gamescope's default sharpness 2 over-sharpens SGSR, so ringing doubles and flicker rises;
  - NIS needs about 16 (gamescope's default 2 rings at 5–12 levels; PSNR 21–23 dB on the clip).
- **Cel / line art:** at ×2, SGSR leaves a faint fine grid pattern on smooth cel gradients (sheet `pan_ggst_x2`). FSR 1 stays clean there, so GUILTY GEAR -STRIVE- carries a `"upscale": {"filter": "fsr"}` hint.
- **FSR 1** is the fallback where gamescope lacks SGSR.
- **NIS** is never better than SGSR here. It stays available as a manual choice.
- **Anime4K** gives the highest PSNR and HUD scores at ×2, with no ringing. But its LPIPS is worse (soft, a "painted" look on photoreal content) and it costs 6–26 ms. That is too expensive for a post pass, so it is not wired in.
- **Temporal (FSR2/3-style, no jitter)**:
  - It is clearly the most stable: flicker 0.5–0.7 with estimated motion, against 1.6–2.2 for the spatial filters.
  - Without jitter, it does not add detail at ×2: LPIPS 0.11 against 0.073 for SGSR.
  - It ghosts more behind fast objects: ghost x 1.37–1.65 against about 1.0.
  - It wrecks the HUD unless the HUD mask resets the history (HUD sharp 0.26–0.32 without the mask).
  - It would need a gamescope patch so the hook can output at full resolution, and it costs about 3.5 ms at 4K.
  - Conclusion: not worth it now. It is a follow-up only if a jittered input ever becomes available.
- **DLSS RR as an upscaler** works through NGX, but costs 17–45 ms at 4K output. That is a whole frame budget, so it is excluded from auto and not wired in.

## Rebuilding the evaluation

The scripts live in `tools/upscale-eval/`:

```
tools/upscale-eval/build.sh                  # SPIR-V + harness from gamescope's source (GAMESCOPE_SRC)
python tools/upscale-eval/make_data.py       # ~/.cache/refrakt/upscale-eval/data
ANIME4K_GLSL=... python tools/upscale-eval/run_eval.py [--methods fsr,sgsr@5,...] [--seq ...]
python tools/upscale-eval/report.py          # tables + sheets in $REFRAKT_QA_DIR/upscale
```

They need torch, opencv, lpips (alex) and ffmpeg with libplacebo for Anime4K. The shaders include gamescope's FSR / SGSR / NIS headers from its source tree, and Anime4K is read from a local checkout. Nothing third-party is vendored.
