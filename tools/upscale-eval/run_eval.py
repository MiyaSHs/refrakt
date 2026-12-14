# SPDX-License-Identifier: MIT-0
"""Runs every upscaler candidate on the make_data.py sequences and scores it (docs/upscale.md).

    run_eval.py [--data D] [--out O] [--seq NAME,..] [--scale 1.5,2] [--methods m1,m2,..]

Methods
  linear, fsr, sgsr, nis   gamescope's own shaders via refrakt-upscale-eval (build.sh), sharpness 2;
                           `fsr@S` etc. = gamescope --sharpness S (0 sharpest .. 20)
  bicubic, lanczos         OpenCV (references; gamescope has neither)
  a4k_m, a4k_vl, a4k_rm    Anime4K (MIT) via ffmpeg's libplacebo filter (mpv hook shaders):
                           Upscale_CNN_x2_M, Upscale_CNN_x2_VL, Restore_CNN_M + Upscale_CNN_x2_M;
                           x2 then libplacebo's downscaler for 1.5x
  t_gt, t_gt_hud           temporal_ref.py with exact motion (+ HUD mask), the best case
  t_est, t_est_hud         temporal_ref.py with estimated motion (DIS on render-res frames, stand-in for
                           refrakt's compute/NVOF flow) + photometric rejection (+ HUD mask)
Writes <out>/results.json (per seq/scale/method: frame-mean metrics) and keeps three frames per run
(first, middle, last) as PNG under <out>/frames/ for the sheets; other frames are scored and dropped.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import Scorer  # noqa: E402
from temporal_ref import TemporalUpscaler, dis_flow  # noqa: E402

HOME = os.path.expanduser("~")
BIN = f"{HOME}/.cache/refrakt/upscale-eval/bin"
A4K = os.environ.get("ANIME4K_GLSL", "")
HARNESS = ("linear", "fsr", "sgsr", "nis")
A4K_SETS = {
    "a4k_m": ["Upscale/Anime4K_Upscale_CNN_x2_M.glsl"],
    "a4k_vl": ["Upscale/Anime4K_Upscale_CNN_x2_VL.glsl"],
    "a4k_rm": ["Restore/Anime4K_Restore_CNN_M.glsl", "Upscale/Anime4K_Upscale_CNN_x2_M.glsl"],
}
ALL = list(HARNESS) + ["bicubic", "lanczos"] + list(A4K_SETS) + ["t_gt", "t_gt_hud", "t_est", "t_est_hud"]


def rd(p):
    return np.asarray(Image.open(p).convert("RGB"))


def frames_of(d):
    return sorted(glob.glob(os.path.join(d, "*.png")))


def run_harness(method, in_dir, out_dir, size):
    """method or method@S (gamescope --sharpness S, default 2)."""
    m, _, sharp = method.partition("@")
    subprocess.run([f"{BIN}/refrakt-upscale-eval", "--spv", BIN, "--method", m, "--in-dir", in_dir,
                    "--out-dir", out_dir, "--out-size", f"{size[0]}x{size[1]}", "--sharpness", sharp or "2"],
                   check=True, stdout=subprocess.DEVNULL)
    return sorted(glob.glob(os.path.join(out_dir, "*.ppm")))


def run_a4k(name, in_dir, out_dir, size):
    shader = os.path.join(out_dir, "shader.glsl")
    os.makedirs(out_dir, exist_ok=True)
    with open(shader, "w") as f:
        for s in A4K_SETS[name]:
            f.write(open(os.path.join(A4K, s)).read() + "\n")
    vf = (f"libplacebo=w={size[0]}:h={size[1]}:custom_shader_path={shader}:upscaler=ewa_lanczos:"
          f"downscaler=mitchell:dithering=none:format=rgb24")
    env = {k: v for k, v in os.environ.items() if k not in ("DISPLAY", "WAYLAND_DISPLAY")}
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-init_hw_device", "vulkan",
                    "-framerate", "60", "-start_number", "0", "-i", os.path.join(in_dir, "%04d.png"),
                    "-vf", vf, "-start_number", "0", os.path.join(out_dir, "%04d.png")], check=True, env=env)
    os.remove(shader)
    return sorted(glob.glob(os.path.join(out_dir, "*.png")))


def disc_lo(meta, t, s, shape):
    h, w = shape
    c = meta["fg_centers"][t]
    yy, xx = np.mgrid[0:h, 0:w]
    return ((xx + 0.5) * s - c[0]) ** 2 + ((yy + 0.5) * s - c[1]) ** 2 <= 110 ** 2


def gen_temporal(method, seq_dir, s, meta, size):
    ins = frames_of(os.path.join(seq_dir, f"in_x{s:g}"))
    first = rd(ins[0])
    up = TemporalUpscaler(first.shape[0], first.shape[1], size[1], size[0],
                          photometric=method.startswith("t_est"))
    prev = None
    for t, p in enumerate(ins):
        lo = rd(p)
        hud = None
        if method.endswith("_hud"):
            hud = rd(os.path.join(seq_dir, f"hud_x{s:g}", os.path.basename(p)))[..., 0] > 127
        depth = None
        if method.startswith("t_gt"):
            fp = os.path.join(seq_dir, f"flow_x{s:g}", os.path.basename(p)[:-4] + ".npy")
            flow = np.load(fp).astype(np.float32) if t > 0 and os.path.exists(fp) else None
            if meta["kind"] == "fg":
                depth = np.where(disc_lo(meta, t, s, lo.shape[:2]), 1.0, 0.3).astype(np.float32)
        else:
            flow = dis_flow(lo, prev) if prev is not None else None
        yield up.step(lo, flow, hud, depth)
        prev = lo


def gen_cv(method, seq_dir, s, size):
    interp = {"bicubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}[method]
    for p in frames_of(os.path.join(seq_dir, f"in_x{s:g}")):
        yield cv2.resize(rd(p), size, interpolation=interp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=f"{HOME}/.cache/refrakt/upscale-eval/data")
    ap.add_argument("--out", default=f"{HOME}/.cache/refrakt/upscale-eval/out")
    ap.add_argument("--seq", default="")
    ap.add_argument("--scale", default="1.5,2")
    ap.add_argument("--methods", default=",".join(ALL))
    a = ap.parse_args()
    import lpips
    import torch
    lp = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    res_path = os.path.join(a.out, "results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    seqs = sorted(os.listdir(a.data))
    if a.seq:
        seqs = [x for x in seqs if x in a.seq.split(",")]
    os.makedirs(a.out, exist_ok=True)
    tmp_root = tempfile.mkdtemp(prefix="upscale-eval-", dir=a.out)
    try:
        for seq in seqs:
            sd = os.path.join(a.data, seq)
            meta = json.load(open(os.path.join(sd, "meta.json")))
            refs = [rd(p) for p in frames_of(os.path.join(sd, "ref"))]
            size = (refs[0].shape[1], refs[0].shape[0])
            hud = rd(os.path.join(sd, "masks", "hud.png"))[..., 0] > 127
            trails = None
            if meta["kind"] == "fg":
                trails = [rd(os.path.join(sd, "masks", f"trail{t:04d}.png"))[..., 0] > 127 for t in range(len(refs))]
            keep = {0, len(refs) // 2, len(refs) - 1}
            for s in [float(x) for x in a.scale.split(",")]:
                for m in a.methods.split(","):
                    if m.startswith("t_gt") and meta["kind"] == "clip":
                        continue
                    key = f"{seq}|x{s:g}|{m}"
                    work = os.path.join(tmp_root, key.replace("|", "_"))
                    in_dir = os.path.join(sd, f"in_x{s:g}")
                    if m.partition("@")[0] in HARNESS:
                        gen = (rd(p) for p in run_harness(m, in_dir, work, size))
                    elif m in A4K_SETS:
                        gen = (rd(p) for p in run_a4k(m, in_dir, work, size))
                    elif m.startswith("t_"):
                        gen = gen_temporal(m, sd, s, meta, size)
                    else:
                        gen = gen_cv(m, sd, s, size)
                    sc = Scorer(refs, meta, hud, trails, lpips_model=lp)
                    per = []
                    for i, out in enumerate(gen):
                        per.append(sc.frame(i, out))
                        if i in keep:
                            fd = os.path.join(a.out, "frames", seq, f"x{s:g}", m)
                            os.makedirs(fd, exist_ok=True)
                            Image.fromarray(out).save(os.path.join(fd, f"{i:04d}.png"), compress_level=1)
                    shutil.rmtree(work, ignore_errors=True)
                    agg = {}
                    for k in sorted({k for r in per for k in r}):
                        v = [r[k] for r in per if k in r]
                        agg[k] = float(np.mean(v))
                    agg["frames"] = len(per)
                    results[key] = agg
                    print(key, " ".join(f"{k}={v:.3f}" for k, v in agg.items() if k != "frames"), flush=True)
                    json.dump(results, open(res_path, "w"), indent=1)
                    torch.cuda.empty_cache()
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
