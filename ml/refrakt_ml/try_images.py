# SPDX-License-Identifier: MIT-0
"""Run the depth models on your own images (parallax project tests).

    python -m refrakt_ml.try_images $REFRAKT_TEST_IMAGES [--models v6,fast-v3,moge3,da3mono-l] [--da3 da3mono-l]

For every image in the folder (jpg / png / webp / bmp) it writes into <folder>/refrakt-depth/:
  <name>_side.jpg       image | one colourised depth per model (turbo: near = warm, far = dark blue)
  <name>_edges.jpg      the image with each model's depth edges drawn on it (one panel per model), to judge how
                        well the silhouettes sit on the object outlines
  <name>_<model>.png    16-bit depth per model: relative inverse depth (disparity), near = 65535, far = 0,
                        normalised per image (1st..99.9th percentile), at the image's resolution
Models are loaded one at a time; the GPU must keep REFRAKT_VRAM_FLOOR_GB (default 4) free for a running game.
"""
import argparse
import glob
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ZOO = os.path.expanduser("~/.cache/refrakt/train-multi/zoo")
EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
LABEL = {"v6": "refrakt v6", "fast-v3": "refrakt fast-v3", "moge3": "MoGe-3 (ViT-L)", "da2s": "DA2-S", "da3mono-l": "DA3MONO-L", "da3b": "DA3-B", "da3s": "DA3-S"}
NEED = {"v6": 1.5, "fast-v3": 1.0, "moge3": 3.0, "da2s": 1.0, "da3s": 1.0, "da3b": 1.5, "da3mono-l": 3.0}  # GB VRAM
EDGE_COLOURS = [(255, 40, 40), (40, 255, 80), (60, 160, 255), (255, 220, 0), (255, 0, 255)]


def free_vram_gb():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.split()[0]
        return float(o) / 1024
    except (OSError, IndexError, ValueError):
        return 99.0


def wait_vram(need_gb):
    floor = float(os.environ.get("REFRAKT_VRAM_FLOOR_GB", 4))
    t0 = time.time()
    while free_vram_gb() < floor + need_gb:
        if time.time() - t0 > 5:
            print(f"  waiting for VRAM ({free_vram_gb():.1f} GB free, need {floor + need_gb:.1f})", flush=True)
            t0 = time.time() + 55
        time.sleep(5)


def fit14(w, h, long_side):
    s = long_side / max(w, h)
    return max(14, round(w * s / 14) * 14), max(14, round(h * s / 14) * 14)


def student_fn(path, long_side, fp32=False):
    from .data import normalize
    from .student import load_student
    m = load_student(path, "cuda")[0]

    def f(img):
        w, h = fit14(img.width, img.height, long_side)
        x = torch.from_numpy(np.asarray(img.resize((w, h), Image.BICUBIC))).cuda().permute(2, 0, 1).float()[None] / 255
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not fp32):
            return m(normalize(x))[0].float()
    return f, m


def da3_fn(name, long_side=518):
    from .da3 import load
    from .data import normalize
    m = load(name, "cuda")

    def f(img):  # fp32: DA3 is the HQ / parallax base, whose release path is PyTorch fp32 (pixel-exact edges)
        w, h = fit14(img.width, img.height, long_side)
        x = torch.from_numpy(np.asarray(img.resize((w, h), Image.BICUBIC))).cuda().permute(2, 0, 1).float()[None] / 255
        with torch.no_grad():
            return m(normalize(x))[0].float()
    return f, m


def moge_fn():
    from moge.model.v3 import MoGeModel
    m = MoGeModel.from_pretrained("Ruicheng/moge-3-vitl").cuda().eval()

    def f(img):
        x = torch.from_numpy(np.asarray(img)).cuda().permute(2, 0, 1).float() / 255
        with torch.no_grad():
            o = m.infer(x, num_tokens=3600, use_fp16=True, apply_mask=False)
        d = o["depth"].float()
        ok = torch.isfinite(d) & (d > 0)
        return torch.where(ok, 1 / d.clamp(min=1e-6), torch.zeros_like(d))
    return f, m


def make(name, da3):
    if name == "v6":
        return student_fn(os.path.join(ZOO, "refrakt-depth-v6.pt"), 518), 1.5
    if name == "fast-v3":
        return student_fn(os.path.join(ZOO, "refrakt-depth-fast-v3.pt"), 392), 1.0
    if name == "moge3":
        return moge_fn(), 3.0
    if name == "da2s":
        from .student import Student
        m = Student("da2s").cuda().eval()
        from .data import normalize

        def f(img):
            w, h = fit14(img.width, img.height, 518)
            x = torch.from_numpy(np.asarray(img.resize((w, h), Image.BICUBIC))).cuda().permute(2, 0, 1).float()[None] / 255
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                return m(normalize(x))[0].float()
        return (f, m), 1.0
    if name.startswith("da3"):
        return da3_fn(name), 3.0 if "-l" in name else 1.5
    if os.path.exists(name):  # any student checkpoint, at its training width
        ck = torch.load(name, map_location="cpu", weights_only=False)
        hq, w_ = str(ck.get("start", "")).startswith("da3"), int(ck.get("w", 518))
        del ck
        return student_fn(name, w_, fp32=hq), 4.0 if hq else 1.5
    raise SystemExit(f"unknown model {name}")


def to_image_res(inv, img):
    return F.interpolate(inv[None, None], (img.height, img.width), mode="bilinear", align_corners=False)[0, 0]


def norm01(inv):
    v = inv[torch.isfinite(inv)]
    lo, hi = torch.quantile(v.flatten()[:: max(1, v.numel() // 1_000_000)], torch.tensor([0.01, 0.999], device=v.device))
    return ((inv - lo) / (hi - lo).clamp(min=1e-12)).clamp(0, 1)


def turbo(x):
    import matplotlib
    return (matplotlib.colormaps["turbo"](x)[..., :3] * 255).astype(np.uint8)


def edges(inv, size, thr=0.1):
    """Depth edges (log-depth jump > thr over 2 px, as in the edge-F1 metric) at the model's own resolution,
    upscaled to the image and drawn about 3 px wide."""
    from .evaluate import depth_edges
    pos = inv[inv > 0]
    d = 1 / inv.clamp(min=float(pos.min()) if pos.numel() else 1e-6)
    e = depth_edges(torch.log(d), torch.ones_like(inv, dtype=torch.bool), thr).float()
    e = F.interpolate(e[None, None], size, mode="bilinear", align_corners=False) > 0.25
    return F.max_pool2d(e.float(), 3, 1, 1)[0, 0] > 0


def label(im, text):
    from PIL import ImageFont
    sz = max(18, im.width // 40)
    try:
        font = ImageFont.load_default(size=sz)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=font)
    d.rectangle([0, 0, x1 + 2 * (sz // 2), y1 + sz // 2], fill=(0, 0, 0))
    d.text((sz // 2, sz // 4), text, fill=(255, 255, 255), font=font)
    return im


def flat_score(img, inv, side=768, grad_thr=0.02, min_area=0.01):
    """Flat-background score (lower is better): in large uniform-colour regions (blurred colour gradient below
    grad_thr, connected areas >= min_area of the image) the depth should be smooth; score = area-weighted std of the
    residual after a plane fit of the normalised inverse depth (0..1 = 1st..99.9th percentile), in percent.
    Blobs, texture copied into depth and noise raise it; a smooth ramp (floor, sky gradient) does not."""
    from scipy.ndimage import binary_opening, gaussian_filter, label as cc
    s = side / max(img.size)
    w, h = max(8, round(img.width * s)), max(8, round(img.height * s))
    x = np.asarray(img.resize((w, h), Image.BILINEAR), np.float32) / 255
    b = np.stack([gaussian_filter(x[..., c], 2) for c in range(3)], -1)
    g = (np.abs(np.gradient(b, axis=0)) + np.abs(np.gradient(b, axis=1))).sum(-1)
    uni = binary_opening(g < grad_thr, iterations=2)
    lab, n = cc(uni)
    if not n:
        return float("nan")
    d = norm01(F.interpolate(inv[None, None].float(), (h, w), mode="bilinear", align_corners=False)[0, 0]).numpy()
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tot, acc = 0, 0.0
    for k, area in enumerate(np.bincount(lab.ravel())[1:], 1):
        if area < min_area * w * h:
            continue
        m = lab == k
        A = np.stack([xx[m] / w, yy[m] / h, np.ones(int(area), np.float32)], 1)
        coef, *_ = np.linalg.lstsq(A, d[m], rcond=None)
        acc += float(np.std(d[m] - A @ coef)) * area
        tot += area
    return 100 * acc / tot if tot else float("nan")


# art-check images (your own test pictures): $REFRAKT_TEST_IMAGES, default $XDG_CACHE_HOME/refrakt/test-images
ART = os.environ.get("REFRAKT_TEST_IMAGES") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "refrakt", "test-images")
ART_CACHE = os.path.expanduser("~/.cache/refrakt/train-multi/art-cache")


def art_check(models, folder=ART, out=None, labels=None, cache=("v6", "da3mono-l", "moge3", "fast-v3")):
    """models: names / checkpoint paths. -> {model: mean flat score}; writes out (default
    <folder>/refrakt-depth/ALL_comparison.jpg): one row per image, image | model depths, flat score per panel.
    Predictions of the fixed reference models are cached per image (mtime)."""
    files = sorted(f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(EXT))
    if not files:
        return {}
    out = out or os.path.join(folder, "refrakt-depth", "ALL_comparison.jpg")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    imgs = {}
    for f in files:
        im = Image.open(f).convert("RGB")
        if max(im.size) > 1280:
            sc = 1280 / max(im.size)
            im = im.resize((round(im.width * sc), round(im.height * sc)), Image.LANCZOS)
        imgs[f] = im
    pred = {f: {} for f in files}
    for name in models:
        todo = []
        for f in files:
            cp = os.path.join(ART_CACHE, name, f"{os.path.basename(f)}.{int(os.path.getmtime(f))}.npy")
            if name in cache and os.path.exists(cp):
                pred[f][name] = torch.from_numpy(np.load(cp))
            else:
                todo.append((f, cp))
        if not todo:
            continue
        wait_vram(NEED.get(name, 4.0 if os.path.exists(name) else 1.5))
        (fn, m), _ = make(name, "da3mono-l")
        for f, cp in todo:
            p = fn(imgs[f]).float().cpu()
            pred[f][name] = p
            if name in cache:
                os.makedirs(os.path.dirname(cp), exist_ok=True)
                np.save(cp, p.numpy())
        del fn, m
        torch.cuda.empty_cache()
    scores = {n: [] for n in models}
    rows = []
    for f in files:
        im = imgs[f]
        th = 360
        tw = round(im.width * th / im.height)
        row = [label(im.resize((tw, th), Image.LANCZOS), os.path.basename(f)[:28])]
        for name in models:
            inv = pred[f][name]
            fs = flat_score(im, inv)
            scores[name].append(fs)
            up = to_image_res(inv, im)
            pan = Image.fromarray(turbo(norm01(up).numpy())).resize((tw, th), Image.LANCZOS)
            nm = (labels or {}).get(name, LABEL.get(name, os.path.basename(os.path.dirname(name)) or name))
            row.append(label(pan, f"{nm}  flat {fs:.2f}"))
        rows.append(row)
    W = max(sum(p.width for p in r) for r in rows)
    sheet = Image.new("RGB", (W, 360 * len(rows)))
    for i, r in enumerate(rows):
        x = 0
        for p in r:
            sheet.paste(p, (x, 360 * i))
            x += p.width
    sheet.save(out, quality=88)
    return {n: float(np.nanmean(v)) for n, v in scores.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--da3", default=os.environ.get("REFRAKT_BEST_DA3", "da3mono-l"), help="the DA3 variant in the default set")
    ap.add_argument("--models", help="comma list (default v6,fast-v3,moge3,<--da3>); also da2s, da3s, da3b, da3mono-l, a .pt path")
    ap.add_argument("--max-side", type=int, default=1920, help="images are downscaled to this long side first")
    a = ap.parse_args(argv)
    folder = os.path.expanduser(a.folder)
    out = os.path.join(folder, "refrakt-depth")
    os.makedirs(out, exist_ok=True)
    files = sorted(f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(EXT))
    if not files:
        print(f"no images in {folder} (jpg/png/webp/bmp)")
        return 0
    models = (a.models or f"v6,fast-v3,moge3,{a.da3}").split(",")
    imgs = {}
    for f in files:
        im = Image.open(f).convert("RGB")
        if max(im.size) > a.max_side:
            s = a.max_side / max(im.size)
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        imgs[f] = im
    res = {f: {} for f in files}
    for name in models:
        wait_vram(NEED.get(name, 1.5))
        (fn, m), _ = make(name, a.da3)
        print(f"{name}: {len(files)} images", flush=True)
        for f in files:
            raw = fn(imgs[f])
            res[f][name] = (raw.cpu(), to_image_res(raw, imgs[f]).cpu())
        del fn, m
        torch.cuda.empty_cache()
    for f in files:
        im, stem = imgs[f], os.path.join(out, os.path.splitext(os.path.basename(f))[0])
        panels, ov = [label(im.copy(), "image")], []
        for k, name in enumerate(models):
            raw, up = res[f][name]
            n = norm01(up)
            Image.fromarray((n.numpy() * 65535).round().astype(np.uint16)).save(f"{stem}_{os.path.basename(name).replace('.pt', '')}.png")
            panels.append(label(Image.fromarray(turbo(n.numpy())), LABEL.get(name, name)))
            e = edges(raw, (im.height, im.width)).numpy()
            o = np.asarray(im).copy()
            o[e] = EDGE_COLOURS[k % len(EDGE_COLOURS)]
            ov.append(label(Image.fromarray(o), f"edges: {LABEL.get(name, name)}"))
        for kind, ps, cols in (("side", panels, len(panels)), ("edges", ov, 2)):
            w, h = ps[0].size
            sc = min(1.0, 960 / w)
            tw, th = round(w * sc), round(h * sc)
            rows = -(-len(ps) // cols)
            sheet = Image.new("RGB", (tw * min(cols, len(ps)), th * rows))
            for i, p in enumerate(ps):
                sheet.paste(p.resize((tw, th), Image.LANCZOS), ((i % cols) * tw, (i // cols) * th))
            sheet.save(f"{stem}_{kind}.jpg", quality=90)
        print("wrote", stem + "_side.jpg", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
