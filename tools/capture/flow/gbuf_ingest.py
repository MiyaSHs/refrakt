# SPDX-License-Identifier: MIT-0
"""Recorder session with G-buffer targets -> guide-buffer dataset (normals, albedo, roughness, ...).

    ~/.cache/refrakt/ml-venv/bin/python tools/capture/flow/gbuf_ingest.py SESSION [SESSION ...]
        [--game NAME] [--out DIR] [--layout auto|ue5|raw] [--fov 90] [--every 1] [--report-only]

Reads a refrakt-layer recorder session recorded with --record-gbuffer (REFRAKT_RECORD_GBUFFER=1):
frames.jsonl lines carry a "gbuffer" list (index = colour attachment index of the geometry pass,
file f<frame>.gbuf<index>.raw, raw texels in the image's Vulkan format). Data only: nothing is trained.

Layouts
  ue5   Unreal Engine 4/5 deferred G-buffer (DeferredShadingCommon.ush), base pass MRT order
        SceneColor (float), GBufferA, GBufferB, GBufferC, [GBufferD, GBufferE] (velocity separate):
          GBufferA  rgb normal (world space), a per-object data. UE4/UE5 store N * 0.5 + 0.5 in a
                    10:10:10:2 target; an octahedral rg encoding is tried as a fallback; the decoding
                    that agrees best with depth-derived normals is used (both reported)
          GBufferB  r metallic, g specular, b roughness, a shading model id (low 4 bits) | mask
          GBufferC  rgb base colour (as stored), a AO / indirect irradiance
          GBufferD  custom data (per shading model), GBufferE  precomputed shadow factors
  raw   every target kept raw; each target with >= 3 channels is tested as a normal buffer
        (N*0.5+0.5 / signed / octahedral rg vs depth-derived normals) and as albedo (correlation with
        the presented colour); unknown channels are marked unknown (Cyberpunk 2077 et al.)
  auto  ue5 when the targets look like it (a 10:10:10:2 target followed by >= 2 RGBA8), else raw

Normal check: depth -> view-space normals (pinhole, --fov horizontal degrees), a best-fit rotation
(Kabsch, absorbs the unknown camera orientation since G-buffer normals are usually world space)
maps them onto the G-buffer normals; the median angle after the fit is reported (small = consistent).

Output (default ~/.cache/refrakt/datasets/<game>-gbuffer/), <id> = <game>-<session>-<frame> (same
id as mv_ingest.py for the same frame), all at G-buffer (render) resolution:
  <id>.png, <id>_valid.png, <id>_invdepth.npy, <id>_normal.npy (float16 HxWx3, unit, 0 = invalid),
  <id>_albedo.png, <id>_rough.png, <id>_metal.png, <id>_spec.png (when known),
  <id>_gbuf<k>.npy (float16 HxWxC decoded raw channels of attachment k), meta.jsonl
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mv_ingest as mi  # noqa: E402
from mv_ingest import ing, vk  # noqa: E402

A2B10G10R10, A2R10G10B10 = 64, 58
RGBA8 = (37, 43, 44, 50, 51, 57)
FLOATS = (97, 109, 122, 123, 83, 100, 76)


# ---------------------------------------------------------------- normals

def normals_ue4(t):
    n = t[..., :3] * 2.0 - 1.0
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6), np.abs(np.linalg.norm(t[..., :3] * 2 - 1, axis=-1) - 1)


def normals_signed(t):
    n = t[..., :3]
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6), np.abs(np.linalg.norm(n, axis=-1) - 1)


def normals_oct(t, signed=False):
    f = t[..., :2] if signed else t[..., :2] * 2.0 - 1.0
    n = np.stack([f[..., 0], f[..., 1], 1.0 - np.abs(f[..., 0]) - np.abs(f[..., 1])], -1)
    tt = np.maximum(-n[..., 2], 0.0)
    n[..., 0] += np.where(n[..., 0] >= 0, -tt, tt)
    n[..., 1] += np.where(n[..., 1] >= 0, -tt, tt)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6), None


def depth_normals(inv, fov_deg):
    """Inverse depth (any affine-free scale) -> view-space normals (x right, y down, z forward)."""
    h, w = inv.shape
    d = 1.0 / np.maximum(inv, 1e-6)
    f = (w / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    P = np.stack([(xx - w / 2) / f * d, (yy - h / 2) / f * d, d], -1)
    dx = np.zeros_like(P)
    dy = np.zeros_like(P)
    dx[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dy[1:-1] = P[2:] - P[:-2]
    n = np.cross(dy, dx)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    ok = (inv > 0)
    ok[1:-1] &= (inv[2:] > 0) & (inv[:-2] > 0)
    ok[:, 1:-1] &= (inv[:, 2:] > 0) & (inv[:, :-2] > 0)
    # depth discontinuities give garbage normals
    rel = np.abs(np.gradient(d, axis=0)) + np.abs(np.gradient(d, axis=1))
    ok &= rel < 0.05 * d
    return n, ok


def fit_angle(a, b, mask, n=20000, seed=0):
    """Median angle (deg) between R a and b after the best rotation (or rotation+reflection) R."""
    idx = np.flatnonzero(mask.ravel())
    if idx.size < 200:
        return float("nan"), False
    idx = np.random.default_rng(seed).choice(idx, min(n, idx.size), replace=False)
    A = a.reshape(-1, 3)[idx]
    B = b.reshape(-1, 3)[idx]
    U, _, Vt = np.linalg.svd(A.T @ B)
    best = (float("inf"), False)
    for refl in (False, True):
        D = np.eye(3)
        if (np.linalg.det(U @ Vt) < 0) != refl:
            D[2, 2] = -1
        R = (U @ D @ Vt).T
        c = np.clip(np.sum((A @ R.T) * B, -1), -1, 1)
        ang = float(np.degrees(np.median(np.arccos(c))))
        if ang < best[0]:
            best = (ang, refl)
    return best


def albedo_corr(t, colour):
    """Correlation of target luminance with the presented colour luminance (same res)."""
    if t.shape[-1] < 3:
        return float("nan")
    a = t[..., :3].mean(-1).ravel()
    b = colour.mean(-1).ravel()
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------- per frame

def load_targets(s, fr):
    out = {}
    for g in fr.get("gbuffer", []):
        p = s.file(g)
        if not os.path.exists(p):
            continue
        try:
            t, kind = mi.decode_raw(p, g["w"], g["h"], g["format"])
        except ValueError as e:
            print(f"    {g['file']}: {e}")
            continue
        out[int(g["index"])] = {"rec": g, "data": t, "kind": kind}
    return out


def guess_layout(tg):
    idx = sorted(tg)
    fmts = [tg[k]["rec"]["format"] for k in idx]
    if any(f in (A2B10G10R10, A2R10G10B10) for f in fmts):
        a = next(i for i, k in enumerate(idx) if fmts[i] in (A2B10G10R10, A2R10G10B10))
        if sum(1 for f in fmts[a + 1:] if f in RGBA8) >= 2:
            return "ue5"
    return "raw"


def ue5_roles(tg):
    idx = sorted(tg)
    roles = {}
    a = next((k for k in idx if tg[k]["rec"]["format"] in (A2B10G10R10, A2R10G10B10)), None)
    for k in idx:
        if tg[k]["rec"]["format"] in FLOATS and k < (a if a is not None else 99):
            roles[k] = "SceneColor"
    if a is None:
        return roles
    roles[a] = "GBufferA"
    names = iter(["GBufferB", "GBufferC", "GBufferD", "GBufferE"])
    for k in idx:
        if k > a and tg[k]["rec"]["format"] in RGBA8:
            roles[k] = next(names, "unknown")
        elif k > a and k not in roles:
            roles[k] = "unknown"
    return roles


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--game")
    ap.add_argument("--out")
    ap.add_argument("--layout", choices=("auto", "ue5", "raw"), default="auto")
    ap.add_argument("--fov", type=float, default=90.0, help="horizontal FOV for depth-derived normals")
    ap.add_argument("--every", type=int, default=1, help="use every n-th recorded frame")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731

    for sp in a.sessions:
        s = mi.Session(sp)
        game = a.game or s.info.get("slug") or s.info.get("name") or "game"
        out = a.out or os.path.expanduser(f"~/.cache/refrakt/datasets/{game}-gbuffer")
        frames = [f for f in s.frames if f.get("gbuffer")][::max(1, a.every)]
        log(f"{s.name}: {len(frames)} frames with G-buffer targets")
        if not frames:
            continue
        rev = frames[0].get("layer_reversed_z")
        if rev is None:
            rev = ing.vote_reversed_z(vk.decode_depth(s.file(f["depth"]), f["depth"]["w"], f["depth"]["h"],
                                                      f["depth"]["format"]) for f in frames[:40])[0]
        meta = None
        if not a.report_only:
            os.makedirs(out, exist_ok=True)
            meta = open(os.path.join(out, "meta.jsonl"), "a")
        reported = False
        for fr in frames:
            tg = load_targets(s, fr)
            if not tg:
                continue
            k0 = next(iter(tg.values()))["data"]
            H, W = k0.shape[:2]
            layout = guess_layout(tg) if a.layout == "auto" else a.layout
            roles = ue5_roles(tg) if layout == "ue5" else {}
            d = fr["depth"]
            z = vk.decode_depth(s.file(d), d["w"], d["h"], d["format"])
            if z.shape != (H, W):
                z = np.asarray(Image.fromarray(z).resize((W, H), Image.NEAREST))
            inv, dkind = ing.z_to_inv(z, bool(rev), s.info.get("near"), s.info.get("far"))
            dvalid = ing.valid_mask(z, bool(rev))
            inv[~dvalid] = 0.0
            dn, dok = depth_normals(inv, a.fov)
            c8, enc = s.colour(fr)
            if c8.shape[:2] != (H, W):
                c8 = np.asarray(Image.fromarray(c8).resize((W, H), Image.BILINEAR))
            col = c8.astype(np.float32) / 255.0

            # test every >= 3-channel target as normals / albedo
            checks = {}
            for k, t in tg.items():
                x = t["data"]
                if x.shape[-1] < 2:
                    continue
                c = {"format": t["rec"]["format"], "role": roles.get(k, "unknown")}
                tests = []
                if x.shape[-1] >= 3:
                    tests += [("n*0.5+0.5", normals_ue4), ("signed", normals_signed)]
                tests += [("oct", normals_oct), ("oct_signed", lambda v: normals_oct(v, True))]
                best = None
                for name, fn in tests:
                    n, lenerr = fn(x)
                    m = dok & np.isfinite(n).all(-1)
                    if lenerr is not None:
                        c[f"unit_frac_{name}"] = round(float((lenerr < 0.05)[m].mean()) if m.any() else 0.0, 3)
                    ang, refl = fit_angle(dn, n, m)
                    c[f"angle_{name}"] = None if not np.isfinite(ang) else round(ang, 1)
                    if np.isfinite(ang) and (best is None or ang < best[1]):
                        best = (name, ang, n, refl)
                if best:
                    c["normal_best"] = best[0]
                    c["normal_angle"] = round(best[1], 1)
                    c["normal_reflected"] = best[3]
                c["albedo_corr"] = round(albedo_corr(x, col), 3)
                if t["rec"]["format"] in RGBA8:
                    a8 = np.round(x[..., 3] * 255).astype(np.int32)
                    c["alpha_low_nibble_values"] = int(np.unique(a8 & 15).size)
                checks[k] = (c, best)
            if not reported:
                log(f"  layout {layout}, targets:")
                for k in sorted(tg):
                    r = tg[k]["rec"]
                    log(f"    att {k}: {r['w']}x{r['h']} fmt {r['format']} role {roles.get(k, '?')} "
                        f"{json.dumps(checks.get(k, (dict(),))[0])}")
                reported = True
            if a.report_only:
                continue

            sid = f"{game}-{s.name}-{int(fr.get('frame', 0)):06d}"
            Image.fromarray(c8).save(os.path.join(out, sid + ".png"), compress_level=6)
            np.save(os.path.join(out, sid + "_invdepth.npy"), inv.astype(np.float32))
            for k, t in tg.items():
                np.save(os.path.join(out, f"{sid}_gbuf{k}.npy"), t["data"].astype(np.float16))
            files = {}
            normal_src = None
            if layout == "ue5":
                inv_roles = {v: k for k, v in roles.items()}
                ka = inv_roles.get("GBufferA")
                if ka is not None and checks.get(ka, (None, None))[1]:
                    c, best = checks[ka]
                    # UE stores N*0.5+0.5; fall back to octahedral only if it fits depth clearly better
                    ue4 = c.get("angle_n*0.5+0.5")
                    use = "n*0.5+0.5" if ue4 is not None and ue4 <= best[1] + 5 else best[0]
                    n = {"n*0.5+0.5": normals_ue4, "signed": normals_signed, "oct": normals_oct,
                         "oct_signed": lambda v: normals_oct(v, True)}[use](tg[ka]["data"])[0]
                    normal_src = {"att": ka, "decode": use, "space": "world (UE GBufferA)",
                                  "depth_fit_angle_deg": c.get("angle_" + use)}
                kb, kc = inv_roles.get("GBufferB"), inv_roles.get("GBufferC")
                if kb is not None:
                    b = tg[kb]["data"]
                    for name, ch in (("metal", 0), ("spec", 1), ("rough", 2)):
                        Image.fromarray((np.clip(b[..., ch], 0, 1) * 255 + 0.5).astype(np.uint8)).save(
                            os.path.join(out, f"{sid}_{name}.png"))
                        files[name] = f"GBufferB.{'rgb'[ch]}"
                    files["shading_model"] = "GBufferB.a & 15 (in _gbuf%d.npy)" % kb
                if kc is not None:
                    Image.fromarray((np.clip(tg[kc]["data"][..., :3], 0, 1) * 255 + 0.5).astype(np.uint8)).save(
                        os.path.join(out, f"{sid}_albedo.png"))
                    files["albedo"] = "GBufferC.rgb (as stored)"
            else:
                cand = [(c["normal_angle"], k, best) for k, (c, best) in checks.items()
                        if best and c.get("normal_angle") is not None and c["normal_angle"] < 25]
                if cand:
                    ang, k, best = min(cand)
                    n = best[2]
                    normal_src = {"att": k, "decode": best[0], "space": "unknown (rotation-fit to view space)",
                                  "depth_fit_angle_deg": round(ang, 1)}
                alb = [(c["albedo_corr"], k) for k, (c, _) in checks.items()
                       if c.get("albedo_corr") == c.get("albedo_corr") and (not normal_src or k != normal_src["att"])]
                if alb and max(alb)[0] > 0.5:
                    k = max(alb)[1]
                    Image.fromarray((np.clip(tg[k]["data"][..., :3], 0, 1) * 255 + 0.5).astype(np.uint8)).save(
                        os.path.join(out, f"{sid}_albedo.png"))
                    files["albedo"] = f"att {k}.rgb (guess: luminance corr {max(alb)[0]:.2f} with colour)"
            valid = dvalid.copy()
            if normal_src:
                valid &= np.isfinite(n).all(-1)
                nn = np.where(valid[..., None], n, 0).astype(np.float16)
                np.save(os.path.join(out, sid + "_normal.npy"), nn)
            Image.fromarray(valid.astype(np.uint8) * 255).save(os.path.join(out, sid + "_valid.png"))
            rec = {"id": sid, "game": game, "session": s.name, "src_frame": fr.get("frame"),
                   "present": fr.get("present"), "w": W, "h": H, "layout": layout,
                   "targets": {str(k): {"file": tg[k]["rec"]["file"], "format": tg[k]["rec"]["format"],
                                        "role": roles.get(k, "unknown"), "reasons": tg[k]["rec"].get("reasons"),
                                        "checks": checks.get(k, ({},))[0]} for k in sorted(tg)},
                   "normal": normal_src, "files": files, "depth_kind": dkind, "reversed_z": bool(rev),
                   "color_encoding": enc, "fov_assumed": a.fov}
            meta.write(json.dumps(rec) + "\n")
        if meta:
            meta.close()
            log(f"  wrote {len(frames)} frames -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
