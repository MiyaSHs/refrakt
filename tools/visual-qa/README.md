<!-- SPDX-License-Identifier: MIT-0 -->
# Visual QA helpers

The layer's debug dump (`layer/src/debug_dump.h`), post/compute path only:

- `REFRAKT_DUMP=dir` enables it; `REFRAKT_DUMP_EVERY=N` dumps every N frames,
  `REFRAKT_DUMP_MAX` caps the count (default 50). Writing a tag into `dir/request`
  dumps the next frame (checked every 10 frames) into `dir/<seq>_<tag>/`.
- Per dump: `source.png` (unmodified input), `prev.png` (previous input),
  `processed.png` (chain output), raw float16 `.npy` (H x W x 4) of every live provider
  image (`motion`, `motion.2` = confidence, `depth`, `hud_mask`, `scene_cut`) and
  `info.json` (frame, chain, sizes, formats). NaN/Inf pixels are painted magenta and logged.
- Each dump stalls the present thread (fence wait + PNG encode): debug use only.

Scripts (python needs numpy + Pillow, e.g. `~/.cache/refrakt/ml-venv`):

- `drive.py DUMPDIR CASES [settle]` — rewrites `$QA_DIR/refrakt.ini` (the session's
  `REFRAKT_CONFIG`) per case (`base,look,temporal,depth` or effect names) and requests a dump.
- `montage.py DUMPDIR OUTDIR PREFIX` — source | processed, |diff| x4, provider views
  (motion as HSV: white = still, dark = low confidence; depth; HUD mask) + 1:1 centre crops.
- `mvcheck.py DUMP` — warps `prev` by +mv / 0 / -mv and compares with `source`
  (the sign with the lowest error is the right one).
- `mvscale.py DUMP...` — panning shots: best global shift vs the provider's median vector.
- `killtree.sh PATTERN` — SIGKILL a process and its descendants.
- `static.sh -v CLIP ...` plays a video clip in a loop instead of a still image
  (moving content for the motion provider and temporal .fx).
- `fx/MotionProbe.fx` + `motion_probe.py OUT/dumps` — moving-capture check of the
  shared .fx motion textures (`texMotionVectors`, `Deferred::MotionVectorsTex`,
  `MotVectTexVort`): the probe writes their UV deltas into the colour, the script
  compares them with the true shift between `prev.png` and `source.png` and with
  the provider's median. Link `fx/` into a `REFRAKT_SHADER_DIR` and run with
  `QA_KEEP_DUMPS=1 QA_DUMP_EVERY=20` on a clip with known pans.

Run everything inside a hidden `kwin_wayland --virtual`, never on the real session.
