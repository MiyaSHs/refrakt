# SPDX-License-Identifier: MIT-0
"""Per-dataset held-out evaluation + combined score (same protocol as evaluate.py on each dataset's test split).

    python -m refrakt_ml.evaluate_multi --datasets ~/.cache/refrakt/datasets [--names tf2,gmod-anime] \
        (--ckpt student.pt | --onnx m.onnx | --trt-engine m.engine | --da2s) [--res 518x294] [--max-frames 0]

Each ready dataset (multidata.dataset_ready) contributes the test-split frames that have real engine depth.
Per dataset: median and mean AbsRel, delta1, edge-band AbsRel, depth-edge F1. Combined score = mean over
datasets of the median AbsRel (each game counts the same, whatever its size); delta1 / edge F1 are averaged
the same way. A model "beats" another when its combined AbsRel is lower; promotion to default additionally
needs lower median AbsRel on every dataset (see beats_everywhere).
"""
import argparse
import json
import os
import sys

import numpy as np

from .sample_io import has_invdepth, read_invdepth, read_rgb
from .sample_io import invdepth_dtype as read_dtype
import torch
import torch.nn.functional as F
from PIL import Image

from .data import normalize
from .evaluate import EH, KEYS, metrics, prepare_gt, summarize
from .multidata import discover, load_dataset

# Reported per set but kept out of the combined score / "beats everywhere" until their GT is validated:
# palworld (third-person, ~1e4 depth range; every model incl. tf2-v0 scores delta1 ~.15-.18, rank correlation
# with predictions varies .4-.97 per frame -> suspected GT / eval issue, see docs/depth-results.md).
NOT_COMBINED = set(filter(None, os.environ.get("REFRAKT_NOT_COMBINED", "palworld,ggst").split(",")))
# ggst (anime-3D): UE infinite far + stage backdrops 300-10000x away, like palworld; reported separately with the
# range-robust columns (powAbsRel, log-RMSE, sky_rank) on top of the far cap in vfx_mask.far_clamp.
# a set joins the combined score only with enough clean held-out frames (GMod is being recaptured)
MIN_COMBINED = int(os.environ.get("REFRAKT_MIN_COMBINED", 150))


class EvalSet:
    """Held-out frames of one dataset, streamed: frames() loads one frame at a time (model input area-resized
    to w x h + GT at ~540p), so evaluation needs well under 1 GB of RAM whatever the set size."""

    def __init__(self, root, w, h, max_frames=150, subset=None):
        from .multidata import is_stylized
        self.root, self.w, self.h = root, w, h
        self.name, _, te = load_dataset(root)
        self.in_combined = subset is None and self.name not in NOT_COMBINED
        if subset == "stylized":  # separate report, not part of the combined score (it is inside its game's set)
            te = [r for r in te if is_stylized(r)]
            self.name += "/stylized"
        elif subset:  # capture tag group (multidata.GROUPS: void, hero): its own report, not in the combined score
            from .multidata import FLAT_GROUPS, GROUPS
            if subset == "hero":  # the capture's model-disjoint hold-out (unseen hero models)
                te = [r for r in te if r.get("eval_set") == "hero-test"]
                self.name += "/hero-test"
            elif subset == "hero-focus":  # hero-test frames with REFRAKT_FOCUS_AUTHOR's models
                from .multidata import has_focus_author
                te = [r for r in te if r.get("eval_set") == "hero-test" and has_focus_author(r)]
                self.name += "/hero-test-focus"
            else:
                te = [r for r in te if GROUPS[subset](r)]
                self.name += "/" + subset
            self.flat = subset in FLAT_GROUPS
        te = [r for r in te if has_invdepth(os.path.join(root, r["id"]))]
        if subset is None and len(te) < MIN_COMBINED:
            self.in_combined = False
        te.sort(key=lambda r: r["id"])
        if max_frames and len(te) > max_frames:
            idx = np.linspace(0, len(te) - 1, max_frames).round().astype(int)
            te = [te[i] for i in idx]
        self.ids = [r["id"] for r in te]

    def __len__(self):
        return len(self.ids)

    def frames(self):
        """-> (id, x uint8 (h,w,3), inv, valid, tex, sky) one frame at a time; frames with < 1000 valid px skipped."""
        import cv2
        from .qa_masks import hud_mask, sky_mask, texture_mask
        from .vfx_mask import VFX_SETS, extra_invalid
        hud_cache = {}
        for fid in self.ids:
            stem = os.path.join(self.root, fid)
            im = read_rgb(stem)
            inv = read_invdepth(stem)
            valid = np.asarray(Image.open(stem + "_valid.png")) > 0
            if self.name.split("/")[0] in VFX_SETS:  # hit VFX (visible, not in depth) and the far-plane clamp
                valid = valid & ~extra_invalid(im, inv)
            st = max(1, -(-inv.shape[0] // EH))  # ceil: at most ~540 rows (palworld 812 -> 406; RAM)
            inv, valid = np.ascontiguousarray(inv[::st, ::st]), np.ascontiguousarray(valid[::st, ::st])
            if (valid & (inv > 0)).sum() < 1000:
                continue
            hh, ww = inv.shape
            if (hh, ww) not in hud_cache:
                hud_cache[(hh, ww)] = hud_mask(self.root, hh, ww)
            x = torch.from_numpy(cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_AREA))
            ti, tv = torch.from_numpy(inv), torch.from_numpy(valid)
            sky = torch.from_numpy(sky_mask(valid & (inv > 0), hud_cache[(hh, ww)]))
            rgb = torch.from_numpy(cv2.resize(im, (ww, hh), interpolation=cv2.INTER_AREA)).permute(2, 0, 1)[None].float() / 255
            tex = texture_mask(rgb, ti[None], tv[None] & (ti[None] > 0))[0]
            del im, rgb
            mp = stem + "_mask.png"  # exact character / instance mask (synthetic studio): sep / bleed / inoise use it
            mk = torch.from_numpy(np.ascontiguousarray((np.asarray(Image.open(mp)) > 0)[::st, ::st])) if os.path.exists(mp) else None
            if read_dtype(stem) == "float16":  # terraced GT: no interior-noise reading on it (eval_set drops it)
                self.gt16 = getattr(self, "gt16", set()) | {fid}
            yield fid, x, ti, tv, tex, sky, mk


EVAL_GROUPS = ("synth-focus", "void", "hero")  # tag-group eval subsets (the other groups are sampling keys)


def make_sets(roots, w, h, max_frames=150):
    """One EvalSet per dataset, plus a '<name>/stylized' subset where the held-out split has stylized frames."""
    from .multidata import is_stylized
    sets = []
    for r in roots:
        sets.append(EvalSet(r, w, h, max_frames))
        _, _, te = load_dataset(r)
        if any(is_stylized(x) for x in te):
            sets.append(EvalSet(r, w, h, max_frames, "stylized"))
        from .multidata import GROUPS, has_focus_author
        for g in GROUPS:
            if g not in EVAL_GROUPS:
                continue
            if any((x.get("eval_set") == "hero-test") if g == "hero" else GROUPS[g](x) for x in te):
                sets.append(EvalSet(r, w, h, max_frames, g))
        if any(x.get("eval_set") == "hero-test" and has_focus_author(x) for x in te):
            sets.append(EvalSet(r, w, h, max_frames, "hero-focus"))
    return sets


@torch.inference_mode()
def eval_set(es, predict, dev="cuda"):
    """predict(x (1,3,h,w) normalised) -> (h,w) inverse depth. -> per-frame metrics dict."""
    per = {}
    for fid, xi, inv, valid, tex, sky, mk in es.frames():
        x = normalize(xi.to(dev).permute(2, 0, 1).float()[None] / 255)
        p = predict(x).float().reshape(1, 1, *x.shape[-2:])
        inv, valid = inv.to(dev), valid.to(dev)
        p = F.interpolate(p, inv.shape, mode="bilinear", align_corners=False)[0, 0]
        per[fid] = metrics(p.clamp(min=1e-6), prepare_gt(inv, valid, tex.to(dev), sky.to(dev),
                                                         mk.to(dev) if mk is not None else None))
        if fid in getattr(es, "gt16", ()):
            per[fid]["inoise"] = per[fid]["inoise_gt"] = float("nan")
        if getattr(es, "flat", False):  # art-check flat-background score on the frame itself (lower is better)
            from .try_images import flat_score
            per[fid]["flat"] = flat_score(Image.fromarray(xi.numpy()), p.cpu())  # p is already (H, W)
    return per


def evaluate_all(sets, predict, dev="cuda"):
    """-> {"sets": {name: summary}, "combined": {...}, "n": {name: frames}}"""
    out = {"sets": {}, "n": {}}
    for es in sets:
        if not len(es):
            continue
        per = eval_set(es, predict, dev)
        if not per:
            continue
        s = summarize(per)
        fl = [f["flat"] for f in per.values() if "flat" in f]
        if fl:
            s["flat"] = {"median": float(np.nanmedian(fl)), "mean": float(np.nanmean(fl))}
        out["sets"][es.name] = {k: {"median": round(v["median"], 4), "mean": round(v["mean"], 4)} for k, v in s.items()}
        out["n"][es.name] = len(per)
    names = [es.name for es in sets if es.name in out["sets"] and es.in_combined]
    out["combined"] = {k: round(float(np.mean([out["sets"][n][k]["median"] for n in names])), 4)
                       for k in ("absrel", "d1", "eF1", "absrel_edge")} if names else {}
    for k in ("tex", "sky", "sky_rank", "absrel_pow", "logrmse", "g", "glog", "sep", "bleed", "sep_global", "bleed_global", "edge_dip"):  # effects-QA / range metrics, reported next to the score (not part of promotion)
        vals = [out["sets"][n][k]["median"] for n in names if k in out["sets"][n]]
        if names and np.isfinite(vals).any():
            out["combined"][k] = round(float(np.nanmean(vals)), 4)
    return out


def beats_everywhere(a, b):
    """a, b: evaluate_all results. True when a has lower median AbsRel than b on every common dataset."""
    common = {n for n in set(a["sets"]) & set(b["sets"]) if "/" not in n and n not in NOT_COMBINED}
    return bool(common) and all(a["sets"][n]["absrel"]["median"] < b["sets"][n]["absrel"]["median"] for n in common)


LABELS = {"ggst": "anime-3D (ggst)"}  # display names: GGST (UE4, cel-shaded 3D characters) is reported as anime-3D


def label(n):
    return LABELS.get(n, n)


def table(res, title=""):
    lines = [f"{title}  combined AbsRel {res['combined'].get('absrel')}  d1 {res['combined'].get('d1')}  eF1 {res['combined'].get('eF1')}"]
    for n, s in res["sets"].items():
        lines.append(f"  {label(n):16s} n={res['n'][n]:4d}  AbsRel {s['absrel']['median']:.4f} (mean {s['absrel']['mean']:.3f})"
                     f"  d1 {s['d1']['median']:.4f}  eF1 {s['eF1']['median']:.4f}  edgeAbsRel {s['absrel_edge']['mean']:.3f}"
                     f"  tex {s.get('tex', {}).get('median', float('nan')):.3f}  sky {s.get('sky', {}).get('mean', float('nan')):.3f}"
                     f"  powAbsRel {s.get('absrel_pow', {}).get('median', float('nan')):.3f}  g {s.get('g', {}).get('median', float('nan')):.2f}"
                     f"  range {s.get('range', {}).get('median', float('nan')):.0f}"
                     f"  sep {s.get('sep', {}).get('median', float('nan')):.3f}  bleed {s.get('bleed', {}).get('median', float('nan')):.3f}")
    return "\n".join(lines)


def predictor(a, dev):
    if a.onnx:
        import onnxruntime as ort
        s = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
        return lambda x: torch.from_numpy(s.run(None, {"pixel_values": x.cpu().numpy()})[0]).to(dev)
    if a.zoo == "moge3":  # teacher reference, fed the same --res input as the students (use --res 1918x1078 or
        # hq.py eval for full resolution)
        from moge.model.v3 import MoGeModel
        mg = MoGeModel.from_pretrained("Ruicheng/moge-3-vitl").to(dev).eval()
        from .data import MEAN, STD

        def fm(x):
            rgb = (x[0] * STD.to(x.device) + MEAN.to(x.device)).clamp(0, 1)
            o = mg.infer(rgb, num_tokens=3600, refine_steps=a.refine, use_fp16=True, apply_mask=False)
            d = o["depth"].float()
            ok = torch.isfinite(d) & (d > 0)
            return torch.where(ok, 1 / d.clamp(min=1e-6), torch.zeros_like(d))
        return fm
    if a.zoo and a.zoo.startswith("da3"):
        from .da3 import load
        m3 = load(a.zoo, dev)

        def f3(x):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                return m3(x)[0]
        return f3
    if a.trt_engine:
        from .trt_bench import Runner
        r = Runner(a.trt_engine)
        return lambda x: r(x)
    from .student import Student, load_student
    m = load_student(a.ckpt, dev)[0] if a.ckpt else Student("da2s").to(dev).eval()

    def f(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return m(x)[0]
    return f


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=os.path.expanduser("~/.cache/refrakt/datasets"))
    ap.add_argument("--names", help="comma list of dataset dir names (default: every ready one but tf2-lora)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt")
    g.add_argument("--onnx")
    g.add_argument("--trt-engine")
    g.add_argument("--da2s", action="store_true")
    g.add_argument("--zoo", choices=("moge3", "da3s", "da3b", "da3mono-l", "da3-l11"))
    ap.add_argument("--refine", type=int, default=0, help="MoGe-3 SSR steps for --zoo moge3")
    ap.add_argument("--res", default="518x294")
    ap.add_argument("--max-frames", type=int, default=0, help="per dataset, evenly spaced (0 = all)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    w, h = (int(v) for v in a.res.split("x"))
    roots = discover(a.datasets, a.names.split(",") if a.names else None)
    sets = make_sets(roots, w, h, a.max_frames)
    res = evaluate_all(sets, predictor(a, "cuda"))
    res["model"] = a.ckpt or a.onnx or a.trt_engine or ((f"moge3 SSR{a.refine}" if a.zoo == "moge3" else a.zoo) if a.zoo else "da2s")
    res["res"] = a.res
    print(table(res, res["model"]))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
