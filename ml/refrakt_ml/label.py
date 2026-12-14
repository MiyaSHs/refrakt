# SPDX-License-Identifier: MIT-0
"""Teacher labelling: MoGe-3 ViT-L (MIT) + DA3MONO-LARGE (Apache-2.0), affine alignment, arbitration.

    python -m refrakt_ml.label DATASET_DIR [--refine-steps 1] [--lora lora.pt] [--maps a,b] [--limit N] [--overwrite]

Writes <id>_teacher.npy (float16), <id>_tweight.png, <id>_tsrc.png per sample. Labels live in the same
affine space as <id>_invdepth.npy when the sample has enough real depth (both teachers are aligned to it
on the valid pixels, robust trimmed fit), otherwise in MoGe-3's inverse-depth space (DA3 aligned to MoGe).
Needs HF_HOME pointing at the cached weights (see README). Only MIT/Apache teachers: DA3-LARGE-1.1
(CC-BY-NC) is refused.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .align import apply_affine, fit_affine_robust, to_inverse
from .arbitrate import arbitrate

ALLOWED = {"depth-anything/DA3MONO-LARGE", "depth-anything/DA3-SMALL", "depth-anything/DA3-BASE", "Ruicheng/moge-3-vitl",
           "Ruicheng/moge-2-vitl-normal", "Ruicheng/moge-2-vits-normal"}
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def _r14(h, w, long_side):
    s = long_side / max(h, w)
    return max(14, round(h * s / 14) * 14), max(14, round(w * s / 14) * 14)


class Teachers:
    def __init__(self, dev="cuda", moge_repo="Ruicheng/moge-3-vitl", da3_repo="depth-anything/DA3MONO-LARGE",
                 refine_steps=1, moge_tokens=3600, da3_long=924, moge_lora=None):
        for r in (moge_repo, da3_repo):
            if r not in ALLOWED:
                raise SystemExit(f"{r}: not an allowed (MIT/Apache) teacher")
        from moge.model.v3 import MoGeModel
        from depth_anything_3.api import DepthAnything3
        self.dev, self.refine, self.tokens, self.da3_long = dev, refine_steps, moge_tokens, da3_long
        if moge_lora:  # fine-tune from moge_lora.py (records its base repo, checked above via moge_repo)
            from .moge_lora import load_lora_moge
            self.moge = load_lora_moge(moge_lora, dev)
        else:
            self.moge = MoGeModel.from_pretrained(moge_repo).to(dev).eval()
        self.da3 = DepthAnything3.from_pretrained(da3_repo).to(dev).eval()

    @torch.inference_mode()
    def __call__(self, rgb):
        """rgb (3,H,W) float 0..1 on device -> (moge_inv, moge_mask, da3_inv) at (H,W)."""
        H, W = rgb.shape[1:]
        o = self.moge.infer(rgb, num_tokens=self.tokens, refine_steps=self.refine, use_fp16=True, apply_mask=False)
        m_inv, m_mask = to_inverse(o["depth"]), o["mask"].bool()
        h, w = _r14(H, W, self.da3_long)
        x = F.interpolate(rgb[None], (h, w), mode="bilinear", antialias=True, align_corners=False)[0]
        x = ((x - MEAN.to(rgb.device)) / STD.to(rgb.device))[None, None]
        d = self.da3.forward(x, export_feat_layers=[])["depth"][0, 0]
        d_inv = F.interpolate(to_inverse(d)[None, None], (H, W), mode="bilinear", align_corners=False)[0, 0]
        return m_inv.float(), m_mask, d_inv.float()


def label_one(rgb, moge, mask, da3, gt=None, valid=None, min_valid=0.05):
    """Align both teachers into a common space and arbitrate. Returns label, weight, src, info."""
    info = {}
    if gt is not None and valid is not None and valid.float().mean() > min_valid:
        for name, x in (("moge", moge), ("da3", da3)):
            s, b = fit_affine_robust(x, gt, valid.float())
            info[name] = (float(s), float(b))
        moge = apply_affine(moge, *[torch.tensor(v, device=moge.device) for v in info["moge"]])
        da3 = apply_affine(da3, *[torch.tensor(v, device=da3.device) for v in info["da3"]])
        info["space"] = "gt"
    else:
        s, b = fit_affine_robust(da3, moge, mask.float())
        da3 = apply_affine(da3, s, b)
        info["da3"], info["space"] = (float(s), float(b)), "moge"
    label, weight, src = arbitrate(rgb, moge, mask, da3)
    return label, weight, src, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--refine-steps", type=int, default=1, choices=(0, 1), help="MoGe-3 SSR steps (0-1)")
    ap.add_argument("--moge-tokens", type=int, default=3600)
    ap.add_argument("--lora", help="MoGe-3 fine-tune from moge_lora.py (lora.pt)")
    ap.add_argument("--maps", help="comma list: label only these maps")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--min-invalid", type=float, default=0.0,
                    help="skip frames whose engine depth covers more than 1 - this fraction (teacher only fills invalid pixels)")
    ap.add_argument("--skip-test", action="store_true", help="skip the held-out split (multidata split file)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    recs = [json.loads(l) for l in open(os.path.join(a.dataset, "meta.jsonl")) if l.strip()]
    if a.maps:
        recs = [r for r in recs if r.get("map") in set(a.maps.split(","))]
    if a.skip_test:
        from .multidata import load_dataset
        _, tr, _ = load_dataset(a.dataset)
        keep = {r["id"] for r in tr}
        recs = [r for r in recs if r["id"] in keep]
    if a.min_invalid > 0:
        def needs(r):
            stem = os.path.join(a.dataset, r["id"])
            if not os.path.exists(stem + "_valid.png"):
                return True
            return (np.asarray(Image.open(stem + "_valid.png")) == 0).mean() >= a.min_invalid
        recs = [r for r in recs if not os.path.exists(os.path.join(a.dataset, r["id"] + "_teacher.npy")) and needs(r)]
        print(f"{len(recs)} frames need teacher labels", flush=True)
    if a.limit:
        recs = recs[: a.limit]
    t = Teachers(a.device, refine_steps=a.refine_steps, moge_tokens=a.moge_tokens, moge_lora=a.lora)
    stats = {"moge": 0, "da3": 0, "sky": 0, "none": 0}
    for i, r in enumerate(recs):
        stem = os.path.join(a.dataset, r["id"])
        if os.path.exists(stem + "_teacher.npy") and not a.overwrite:
            continue
        rgb = torch.tensor(np.asarray(Image.open(stem + ".png").convert("RGB")), device=a.device).permute(2, 0, 1).float() / 255
        gt = valid = None
        if os.path.exists(stem + "_invdepth.npy"):
            gt = torch.tensor(np.load(stem + "_invdepth.npy"), device=a.device)
            valid = torch.tensor(np.asarray(Image.open(stem + "_valid.png")) > 0, device=a.device) & (gt > 0)
        m, mm, d = t(rgb)
        label, w, src, info = label_one(rgb, m, mm, d, gt, valid)
        np.save(stem + "_teacher.npy", label.half().cpu().numpy())
        Image.fromarray((w * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()).save(stem + "_tweight.png")
        Image.fromarray(src.cpu().numpy()).save(stem + "_tsrc.png")
        s = src.cpu().numpy()
        for k, v in (("none", 0), ("moge", 1), ("da3", 2), ("sky", 3)):
            stats[k] += int((s == v).sum())
        print(f"[{i + 1}/{len(recs)}] {r['id']} space={info['space']} da3={np.mean(s == 2) * 100:.1f}% "
              f"sky={np.mean(s == 3) * 100:.1f}% zero-w={np.mean(s == 0) * 100:.1f}%", flush=True)
    tot = max(1, sum(stats.values()))
    print("pixel share:", {k: round(v / tot, 4) for k, v in stats.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
