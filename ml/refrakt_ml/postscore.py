# SPDX-License-Identifier: MIT-0
"""Post-effect score: what the depth effects show, not raw accuracy (by design).

The main criterion is foreground / background SEPARATION (evaluate.separation): a character cleanly cut from the
background, no depth bridge / ramp from the silhouette to the wall, no background pulled toward the character.
Bumps in a plain background barely show; a character glued to the wall does.
Primary metrics (each must not regress beyond TOL, and the weighted sum must win), largest weights first:
  sep          separation accuracy at GT silhouettes (higher is better)      combined over the in-game sets
  bleed        pixels 2-8 px from a silhouette pulled toward the other side (lower)
  inoise       noise inside objects: high-frequency energy of the prediction where GT is smooth, near half of the
               frame (evaluate.interior_noise; lower)
  photo_noise  the same inside the character on the user's photos (interior.photo_noise, DA3-derived mask; lower)
  eF1          edges correct (higher)
  wobble       temporal flicker through the CPU model of the post pipeline (tools/depth-flicker, 'raw'
               variant = downscale -> model -> range tracker -> joint-bilateral upsample) on the standard pans,
               jitters and ggst chains, % of the depth range (lower)
  sky_rank     ordering: sky / far plane farthest (higher)
  minor terms: absrel_edge (edge-band error), tex (texture copy), art_flat (art-check flat background, the user's
               images in $REFRAKT_TEST_IMAGES), void_flat (held-out void scene frames, once they exist) - lower
Guard only: accuracy (100 - AbsRel %) and within-25 % (d1) may drop at most 2 points per set vs the reference
(palworld / ggst: within-25 % only, their AbsRel breaks on the far range).

score = sum_i w_i * r_i / sum_i w_i with r_i = cand / ref (lower-better) or ref / cand (higher-better), over the
metrics both sides have; < 1 = the candidate is better for the effects.
"""
import glob
import os
import sys

import numpy as np

WEIGHTS = {"inoise": 0.20, "photo_noise": 0.14, "sep": 0.18, "bleed": 0.14, "eF1": 0.10, "wobble": 0.055,
           "sky_rank": 0.045, "absrel_edge": 0.03, "tex": 0.03, "art_flat": 0.02, "void_flat": 0.01, "edge_dip": 0.05}  # cleanliness first (2026-12-11)
HIGHER = {"sep", "eF1", "sky_rank"}
# sets left out of the dataset inoise term: synth character interiors carry real sub-edge geometry (lapels, folds;
# label roughness 0.18 > every model's prediction), so there the reading measures detail, not noise (2026-12-13)
INOISE_SKIP = ("synth-studio", "synth-maps")
FLOOR = {"edge_dip": 0.01, "bleed": 0.01, "wobble": 0.1, "inoise": 0.005, "photo_noise": 0.01}  # ratio floors: a near-zero reference must not blow the ratio up
# 2026-12-13: sep / bleed in the score use the local fit (evaluate.separation(local=True)); the global-fit
# versions are hard no-regression guards (a step re-scaled by the local fit can still be "glued" in parallax)
GLOBAL_GUARD = {"sep_global": "higher", "bleed_global": "lower"}
TOL = 0.03  # a primary metric "regresses" when it is > 3 % (relative) worse: eval / flicker noise
GUARD_PTS = 2.0
# per-set weight in the post metrics (2026-12-11: GGST faces use custom normals / fake geometry, so its GT does
# not match what is drawn - it stays an eval set at a minor weight)
SET_W = {"ggst": 0.25}
GUARD_D1_ONLY = ("palworld", "ggst")
FLICKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "depth-flicker")


def flicker_wobble(onnx_path, seqs=None):
    """Mean 'raw' wobble (% of depth range) of an ONNX model over the standard flicker sequences (CPU)."""
    sys.path.insert(0, os.path.abspath(FLICKER))
    import flicker as fl
    out = {}
    for spec in seqs or fl.DEFAULT_SEQS:
        try:
            P = fl.prepare(spec, onnx_path, 640)
        except (SystemExit, OSError, ValueError, AttributeError) as e:  # a sequence's frames vanished / re-split
            print(f"flicker: skip {spec}: {e}", flush=True)
            continue
        r = fl.metrics(P, fl.run_variant(P, "raw"))
        if np.isfinite(r["wobble"]):
            out[spec] = r["wobble"]
    return float(np.mean(list(out.values()))) if out else None, out


def art_flat(predict, side_fn):
    """Mean art-check flat score: predict(x normalised (1,3,h,w)) -> (h,w) inverse depth; side_fn(img) -> (w, h)."""
    import torch
    from PIL import Image
    from .data import normalize
    from .try_images import ART, flat_score
    sc = []
    for f in sorted(glob.glob(os.path.join(ART, "*"))):
        if not f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        img = Image.open(f).convert("RGB")
        w, h = side_fn(img)
        x = torch.from_numpy(np.asarray(img.resize((w, h), Image.BICUBIC)).copy()).cuda().permute(2, 0, 1).float()[None] / 255
        with torch.no_grad():
            inv = predict(normalize(x)).float()
        sc.append(flat_score(img, inv.cpu()))
    return round(float(np.nanmean(sc)), 3) if sc else None


def post_metrics(res, art=None, wobble=None, photo_noise=None):
    """evaluate_all result (+ art flat, + flicker wobble) -> {metric: value}."""
    sets = {n: s for n, s in res.get("sets", {}).items() if "/" not in n}  # every game set; ggst at SET_W
    m = {}
    for k in ("sep", "bleed", "inoise", "eF1", "absrel_edge", "tex", "sky_rank", "sep_global", "bleed_global", "edge_dip"):
        v = [(s[k]["median"], SET_W.get(n, 1.0)) for n, s in sets.items() if k in s and np.isfinite(s[k]["median"])
             and not (k == "inoise" and n in INOISE_SKIP)]
        if v:
            m[k] = float(sum(a * b for a, b in v) / sum(b for _, b in v))
    v = [s["flat"]["median"] for n, s in res.get("sets", {}).items() if n.endswith("/void") and "flat" in s]
    if v:
        m["void_flat"] = float(np.mean(v))
    if art is not None:
        m["art_flat"] = art
    if wobble is not None:
        m["wobble"] = wobble
    if photo_noise is not None:
        m["photo_noise"] = photo_noise
    return m


def train_metrics(res):
    """In-training eval -> post metrics (no flicker: it needs an ONNX export; the art flat score with --art-eval)."""
    return post_metrics(res, res.get("art_flat"))


def guard(cand_res, ref_res):
    """Accuracy guard: per set, accuracy and within-25 % may drop at most GUARD_PTS points. -> (ok, details)"""
    out, ok = {}, True
    for n, s in cand_res.get("sets", {}).items():
        if "/" in n or n not in ref_res.get("sets", {}):
            continue
        rs = ref_res["sets"][n]
        # d1-only sets (far range): within-25 % on the depth-capped range when measured (evaluate d1_cap)
        dk = "d1_cap" if n in GUARD_D1_ONLY and "d1_cap" in s and "d1_cap" in rs else "d1"
        drops = {dk: 100 * (rs[dk]["median"] - s[dk]["median"])}
        if n not in GUARD_D1_ONLY:
            drops["acc"] = 100 * (s["absrel"]["median"] - rs["absrel"]["median"])
        o = all(d <= GUARD_PTS for d in drops.values())
        out[n] = {k: round(v, 2) for k, v in drops.items()} | {"ok": o}
        ok &= o
    return ok, out


def per_set(res):
    """Separation / bleed / edges per set in %, for reports."""
    out = {}
    for n, s in res.get("sets", {}).items():
        o = {k: round(100 * s[k]["median"], 1) for k in ("sep", "bleed", "eF1") if k in s and np.isfinite(s[k]["median"])}
        o.update({k: round(s[k]["median"], 4) for k in ("inoise", "inoise_gt") if k in s and np.isfinite(s[k]["median"])})
        out[n] = o
    return out


def compare(cand_res, cand_pm, ref_res, ref_pm):
    """-> dict(score, primary_ok, guard_ok, ok, terms, guard): ok = primary_ok and guard_ok and score < 1."""
    terms, num, den, primary_ok = {}, 0.0, 0.0, True
    for k, w in WEIGHTS.items():
        if k not in cand_pm or k not in ref_pm:
            continue
        c, f = max(cand_pm[k], FLOOR.get(k, 1e-6)), max(ref_pm[k], FLOOR.get(k, 1e-6))
        r = (f / c) if k in HIGHER else (c / f)
        terms[k] = {"cand": round(cand_pm[k], 4), "ref": round(ref_pm[k], 4), "ratio": round(r, 4), "ok": r <= 1 + TOL}
        primary_ok &= terms[k]["ok"]
        num, den = num + w * r, den + w
    score = num / den if den else float("nan")
    guard_ok, gd = guard(cand_res, ref_res)
    for k, d in GLOBAL_GUARD.items():  # hard: <= TOL relative regression of the global-fit separation / bleed
        if k in cand_pm and k in ref_pm:
            c, f = max(cand_pm[k], FLOOR.get(k.split("_")[0], 1e-6)), max(ref_pm[k], FLOOR.get(k.split("_")[0], 1e-6))
            r = (f / c) if d == "higher" else (c / f)
            gd[k] = {"cand": round(cand_pm[k], 4), "ref": round(ref_pm[k], 4), "ratio": round(r, 4), "ok": r <= 1 + TOL}
            guard_ok &= gd[k]["ok"]
    return {"score": round(score, 4), "primary_ok": primary_ok, "guard_ok": guard_ok,
            "ok": bool(primary_ok and guard_ok and score < 1), "terms": terms, "guard": gd}
