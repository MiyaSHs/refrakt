# SPDX-License-Identifier: MIT-0
"""Prior cache for HQ fine-tuning: frozen DA3-Mono-L zero-shot inverse depth for every training frame, so the
fine-tune can be pulled toward its own prior (train_multi --prior DIR --w-prior W) without a second model in VRAM.

    python -m refrakt_ml.prior_cache [--model da3mono-l] [--long 770] [--names cp2077,ggst,...]

Output: <out>/<model>/<dataset>/<id>.npy, fp16 inverse depth at the inference size (long side --long, multiples of
14), fp32 inference. Only train frames (never the held-out split); existing files are skipped, so it resumes.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .sample_io import rgb_path

PRIOR = os.path.expanduser("~/.cache/refrakt/train-multi/prior")


def prior_path(base, model, ds, fid):
    return os.path.join(base, model, ds, fid + ".npy")


def load_prior(base, model, ds, fid, h, w):
    """-> (h,w) float32 prior inverse depth resized to (h,w), or None."""
    p = prior_path(base, model, ds, fid)
    if not os.path.exists(p):
        return None
    t = torch.from_numpy(np.load(p).astype(np.float32))
    if t.shape != (h, w):
        t = F.interpolate(t[None, None], (h, w), mode="bilinear", align_corners=False)[0, 0]
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=os.path.expanduser("~/.cache/refrakt/datasets"))
    ap.add_argument("--names")
    ap.add_argument("--model", default="da3mono-l")
    ap.add_argument("--long", type=int, default=770)
    ap.add_argument("--out", default=PRIOR)
    a = ap.parse_args(argv)
    from .da3 import load
    from .data import normalize
    from .multidata import discover, load_dataset
    from .try_images import fit14
    m = load(a.model, "cuda").eval()
    n_new = 0
    t0 = time.time()
    for root in discover(a.datasets, a.names.split(",") if a.names else None):
        name, tr, te = load_dataset(root)
        if not te:
            continue
        for i, r in enumerate(tr):
            p = prior_path(a.out, a.model, name, r["id"])
            if os.path.exists(p):
                continue
            try:
                img = Image.open(rgb_path(os.path.join(root, r["id"])) or "").convert("RGB")
            except OSError:
                continue
            w, h = fit14(img.width, img.height, a.long)
            x = torch.from_numpy(np.asarray(img.resize((w, h), Image.BICUBIC)).copy()).cuda().permute(2, 0, 1).float()[None] / 255
            with torch.no_grad():
                y = m(normalize(x))[0].float()
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.save(p + ".tmp.npy", y.cpu().numpy().astype(np.float16))
            os.replace(p + ".tmp.npy", p)
            n_new += 1
            if n_new % 200 == 0:
                print(f"[{time.strftime('%T')}] {name} {i + 1}/{len(tr)}  ({n_new} new, {(time.time() - t0) / n_new:.2f} s each)", flush=True)
        print(f"[{time.strftime('%T')}] {name}: done ({len(tr)} train frames)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
