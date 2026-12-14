# SPDX-License-Identifier: MIT-0
"""Recorder session with engine motion vectors -> optical-flow dataset.

    ~/.cache/refrakt/ml-venv/bin/python tools/capture/flow/mv_ingest.py SESSION [SESSION ...]
        [--game NAME] [--out DIR] [--probe-pairs 8] [--min-gain 0.15] [--candidate mv0] [--dry-run]

Reads a refrakt-layer recorder session (`refrakt inject --record DIR --record-every 0 --record-mv`):
frames.jsonl lines carry "present" (frame index), "clip" and an "mv" list of candidate velocity
buffers (f<frame>.mv<rank>.raw, raw texels in the image's own Vulkan format, + format/w/h/score/
reasons/id). Only pairs of consecutive presents (present difference 1, same clip) are used.

Convention search, per candidate image (stable "id"): on up to --probe-pairs consecutive pairs the
MV (2 channels) is mapped to a flow f (current -> previous, prev_pos = p + f, colour pixels) by every
combination of
    unit      px (render pixels) | uv (0..1) | ndc (-1..1, x2 scale)
    y         as is | flipped
    sign      + | -
    encoding  raw | ue (UNORM: (v - 32767/65535) / 0.2495) | ue_gamma (ue, then sign(e) * e^2 / 2: UE5 gamma-encoded velocity)
    lag       0 (MV of frame N maps N -> N-1) | 1 (MV of frame N maps N-1 -> N-2)
and the previous colour is warped by f; the photometric error |warp(prev) - cur| on textured
pixels is compared with the zero-motion error. The best combination must beat zero motion by
--min-gain (relative), otherwise the candidate is rejected. Zero-filled static regions (UE writes
velocity only for moving objects; the TAA reconstructs camera motion from depth) are detected
(MV exactly 0 where zero motion is clearly wrong) and reported; those pixels are invalid.

Output (default ~/.cache/refrakt/datasets/<game>-flow/), per kept pair:
    <id> = <game>-<session>-<recorder frame of the current image>, shared with gbuf_ingest.py
    <id>.png          current colour, sRGB 8-bit (presented image, like the other datasets)
    <id>_prev.png     previous colour
    <id>_flow.npy     float16 HxWx2, colour pixels, current -> previous (prev_pos = p + flow(p))
    <id>_valid.png    0/255: finite, lands inside the previous frame, not HUD, not zero-filled static
    <id>_invdepth.npy engine inverse depth (refrakt_ml.ingest conventions), resized to colour res
    meta.jsonl        id, game, session, src_frame, prev_frame, presents, convention, photometric
                      error (mv vs zero), w, h, mv resolution and upscale note, jitter note
Needs numpy + PIL only.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "ml"))
from refrakt_ml import ingest as ing  # noqa: E402
from refrakt_ml import vkformats as vk  # noqa: E402

# ---------------------------------------------------------------- raw target decoding

# VkFormat -> (numpy dtype, channels, kind) ; kind: unorm / snorm / float / uint / sint / packed
RAW_FORMATS = {
    9: ("<u1", 1, "unorm"), 10: ("<i1", 1, "snorm"), 13: ("<u1", 1, "uint"),
    16: ("<u1", 2, "unorm"), 17: ("<i1", 2, "snorm"), 20: ("<u1", 2, "uint"),
    37: ("<u1", 4, "unorm"), 38: ("<i1", 4, "snorm"), 41: ("<u1", 4, "uint"), 43: ("<u1", 4, "srgb"),
    44: ("<u1", 4, "bgra"), 50: ("<u1", 4, "bgra_srgb"), 51: ("<u1", 4, "unorm"), 57: ("<u1", 4, "srgb"),
    58: ("<u4", 4, "a2r10g10b10"), 64: ("<u4", 4, "a2b10g10r10"), 68: ("<u4", 4, "a2b10g10r10_uint"),
    70: ("<u2", 1, "unorm"), 74: ("<u2", 1, "uint"), 76: ("<f2", 1, "float"),
    77: ("<u2", 2, "unorm"), 78: ("<i2", 2, "snorm"), 81: ("<u2", 2, "uint"), 82: ("<i2", 2, "sint"),
    83: ("<f2", 2, "float"),
    91: ("<u2", 4, "unorm"), 92: ("<i2", 4, "snorm"), 95: ("<u2", 4, "uint"), 97: ("<f2", 4, "float"),
    98: ("<u4", 1, "uint"), 100: ("<f4", 1, "float"), 101: ("<u4", 2, "uint"), 103: ("<f4", 2, "float"),
    107: ("<u4", 4, "uint"), 109: ("<f4", 4, "float"),
    122: ("<u4", 3, "b10g11r11"), 123: ("<u4", 3, "e5b9g9r9"),
}
UNORM_KINDS = ("unorm", "srgb", "bgra", "bgra_srgb", "a2r10g10b10", "a2b10g10r10")


def decode_raw(path, w, h, fmt):
    """Raw dump -> (float32 HxWxC, kind). UNORM -> 0..1, SNORM -> -1..1, ints as integers, floats as is.
    sRGB formats are returned as stored (0..1, not linearised)."""
    if fmt not in RAW_FORMATS:
        raise ValueError(f"unsupported target format {fmt}")
    dt, ch, kind = RAW_FORMATS[fmt]
    if kind in ("b10g11r11", "e5b9g9r9"):
        rgb, _ = vk.decode_color(path, w, h, fmt)
        return rgb.astype(np.float32), "float"
    if kind.startswith("a2"):
        v = np.fromfile(path, dtype="<u4")
        if v.size != w * h:
            raise ValueError(f"{path}: {v.size} texels, expected {w * h}")
        v = v.reshape(h, w)
        c = [v & 1023, (v >> 10) & 1023, (v >> 20) & 1023, v >> 30]
        if kind == "a2r10g10b10":
            c = [c[2], c[1], c[0], c[3]]
        a = np.stack(c, -1).astype(np.float32)
        if kind.endswith("uint"):
            return a, "uint"
        a[..., :3] /= 1023.0
        a[..., 3] /= 3.0
        return a, "unorm"
    a = np.fromfile(path, dtype=dt)
    if a.size != w * h * ch:
        raise ValueError(f"{path}: {a.size} values, expected {w * h * ch}")
    a = a.reshape(h, w, ch).astype(np.float32)
    if kind in ("bgra", "bgra_srgb"):
        a = a[..., [2, 1, 0, 3]]
    if kind in ("unorm", "srgb", "bgra", "bgra_srgb"):
        a /= float(np.iinfo(np.dtype(dt)).max)
        kind = "unorm"
    elif kind == "snorm":
        a = np.maximum(a / float(np.iinfo(np.dtype(dt)).max), -1.0)
    return a, kind


# ---------------------------------------------------------------- flow helpers (unit-testable)

UE_K, UE_C = 0.499 * 0.5, 32767.0 / 65535.0


def mv_to_flow(m, conv, rw, rh):
    """m: HxWx2 raw MV values (decoded), conv: dict(unit, yflip, sign, enc). -> flow in render pixels."""
    v = m[..., :2].astype(np.float32)
    if conv["enc"] in ("ue", "ue_gamma"):
        v = (v - UE_C) / UE_K
        if conv["enc"] == "ue_gamma":
            # UE5 VELOCITY_ENCODE_GAMMA: stored sign(V) * sqrt(|V|) * (2 / sqrt(2)) -> V = sign(e) * e^2 / 2
            v = np.sign(v) * v * v * 0.5
    if conv["unit"] == "uv":
        s = np.array([rw, rh], np.float32)
    elif conv["unit"] == "ndc":
        s = np.array([rw * 0.5, rh * 0.5], np.float32)
    else:
        s = np.array([1.0, 1.0], np.float32)
    if conv["yflip"]:
        s = s * np.array([1.0, -1.0], np.float32)
    return v * s * conv["sign"]


def resize_flow(f, w, h):
    """Render-res flow (pixels) -> colour-res flow (pixels), bilinear."""
    fh, fw = f.shape[:2]
    if (fw, fh) == (w, h):
        return f
    out = np.empty((h, w, 2), np.float32)
    for c, s in ((0, w / fw), (1, h / fh)):
        out[..., c] = np.asarray(Image.fromarray(f[..., c].astype(np.float32)).resize((w, h), Image.BILINEAR)) * s
    return out


def warp(img, flow):
    """Bilinear sample img (HxWxC float) at p + flow. -> (warped, inside mask)."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = xx + flow[..., 0]
    y = yy + flow[..., 1]
    inside = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    x = np.clip(np.nan_to_num(x), 0, w - 1.001)
    y = np.clip(np.nan_to_num(y), 0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    a = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    b = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy, inside


def textured(gray, q=60):
    gx = np.abs(np.diff(gray, axis=1, append=gray[:, -1:]))
    gy = np.abs(np.diff(gray, axis=0, append=gray[-1:, :]))
    g = gx + gy
    return g > max(np.percentile(g, q), 1e-3)


def downsample(a, k):
    if k <= 1:
        return a
    h, w = a.shape[:2]
    h2, w2 = h // k, w // k
    return a[:h2 * k, :w2 * k].reshape(h2, k, w2, k, *a.shape[2:]).mean(axis=(1, 3))


def photometric(cur, prev, flow, mask):
    """Mean abs error of warp(prev, flow) vs cur on mask (& inside). -> (err, err_zero, n)."""
    wp, inside = warp(prev, flow)
    m = mask & inside
    if m.sum() < 100:
        return float("inf"), float("inf"), 0
    e = np.abs(wp - cur).mean(-1)[m].mean()
    e0 = np.abs(prev - cur).mean(-1)[m].mean()
    return float(e), float(e0), int(m.sum())


def conventions(kind):
    encs = ["raw"] + (["ue", "ue_gamma"] if kind == "unorm" else [])
    for enc in encs:
        for unit in ("px", "uv", "ndc"):
            for yflip in (False, True):
                for sign in (1.0, -1.0):
                    yield {"unit": unit, "yflip": yflip, "sign": sign, "enc": enc}


def conv_name(c, lag):
    return f"{c['enc']}/{c['unit']}/{'yflip' if c['yflip'] else 'y'}/{'+' if c['sign'] > 0 else '-'}/lag{lag}"


# ---------------------------------------------------------------- session access

class Session:
    def __init__(self, path):
        self.path = os.path.abspath(path.rstrip("/"))
        self.name = os.path.basename(self.path)
        sj = os.path.join(self.path, "session.json")
        self.info = json.load(open(sj)) if os.path.isfile(sj) else {}
        self.frames = [json.loads(l) for l in open(os.path.join(self.path, "frames.jsonl")) if l.strip()]
        self.by_present = {int(f["present"]): f for f in self.frames if "present" in f}

    def file(self, rec):
        return os.path.join(self.path, rec["file"])

    def colour(self, fr):
        c = fr["color"]
        rgb, kind = vk.decode_color(self.file(c), c["w"], c["h"], c["format"])
        rgb8, enc = vk.to_srgb8(rgb, kind, fr.get("colorspace", 0))
        return rgb8, enc

    def mv_of(self, fr, cid):
        for m in fr.get("mv", []):
            if int(m["id"]) == cid and os.path.exists(self.file(m)):
                return m
        return None

    def pairs(self, lag=0):
        """(prev2?, prev, cur) present-consecutive triples (prev2 only when lag 1), same clip."""
        out = []
        for p, cur in sorted(self.by_present.items()):
            prev = self.by_present.get(p - 1)
            if not prev or prev.get("clip", 0) != cur.get("clip", 0):
                continue
            if lag == 0:
                out.append((None, prev, cur))
            else:
                prev2 = self.by_present.get(p - 2)
                if prev2 and prev2.get("clip", 0) == cur.get("clip", 0):
                    out.append((prev2, prev, cur))
        return out


def render_crop(m, fr):
    """MV image -> the render area (dynamic resolution: render_w/h of the depth record)."""
    d = fr.get("depth", {})
    rw, rh = int(d.get("render_w") or m.shape[1]), int(d.get("render_h") or m.shape[0])
    if (m.shape[1], m.shape[0]) == (int(d.get("w", 0)), int(d.get("h", 0))) and 0 < rw <= m.shape[1] and 0 < rh <= m.shape[0]:
        return m[:rh, :rw]
    return m


# ---------------------------------------------------------------- convention search

def probe_candidate(s, cid, k_down, n_pairs, log):
    """Search the convention of candidate `cid`. -> dict with best conv / lag / errors, or None."""
    results = {}
    zero_frac = []
    for lag in (0, 1):
        trip = [t for t in s.pairs(lag) if s.mv_of(t[2], cid)]
        if not trip:
            continue
        # probe on MOVING pairs: rank a sample by the zero-motion colour difference (static pairs say nothing)
        step = max(1, len(trip) // (8 * n_pairs))
        sample = trip[::step]
        moving = sorted(sample, key=lambda t: -float(np.abs(downsample(s.colour(t[2])[0].astype(np.float32), 8)
                                                         - downsample(s.colour(t[1])[0].astype(np.float32), 8)).mean()))
        for prev2, prev, cur in moving[:n_pairs]:
            mrec = s.mv_of(cur, cid)
            m, kind = decode_raw(s.file(mrec), mrec["w"], mrec["h"], mrec["format"])
            m = render_crop(m, cur)
            if lag == 1:  # MV of frame N describes N-1 -> N-2
                a, b = s.colour(prev)[0], s.colour(prev2)[0]
            else:
                a, b = s.colour(cur)[0], s.colour(prev)[0]
            a = downsample(a.astype(np.float32) / 255.0, k_down)
            b = downsample(b.astype(np.float32) / 255.0, k_down)
            h, w = a.shape[:2]
            mask = textured(a.mean(-1))
            if kind == "unorm" and m.shape[-1] >= 2:
                zero_frac.append(float(((m[..., 0] == 0) & (m[..., 1] == 0)).mean()))
            elif m.shape[-1] >= 2:
                zero_frac.append(float(((m[..., 0] == 0) & (m[..., 1] == 0)).mean()))
            rh, rw = m.shape[:2]
            for conv in conventions(kind):
                f = resize_flow(mv_to_flow(m, conv, rw, rh), w, h)
                if not np.isfinite(f).all():
                    f = np.nan_to_num(f, nan=1e6, posinf=1e6, neginf=-1e6)
                e, e0, n = photometric(a, b, f, mask)
                key = (conv_name(conv, lag), lag)
                r = results.setdefault(key, {"conv": conv, "lag": lag, "err": [], "err0": []})
                r["err"].append(e)
                r["err0"].append(e0)
    if not results:
        return None
    best = None
    for key, r in results.items():
        e = float(np.mean(r["err"]))
        e0 = float(np.mean(r["err0"]))
        r["mean_err"], r["mean_err0"] = e, e0
        if best is None or e < best["mean_err"]:
            best = r
    best["gain"] = 1.0 - best["mean_err"] / max(best["mean_err0"], 1e-9)
    best["name"] = conv_name(best["conv"], best["lag"])
    best["zero_frac"] = float(np.mean(zero_frac)) if zero_frac else 0.0
    ranked = sorted(results.values(), key=lambda r: r["mean_err"])[:3]
    log(f"    id {cid}: best {best['name']} err {best['mean_err']:.4f} vs zero {best['mean_err0']:.4f} "
        f"(gain {best['gain']:.2f}); next: " + ", ".join(f"{conv_name(r['conv'], r['lag'])} {r['mean_err']:.4f}" for r in ranked[1:]))
    return best


def hud_mask(s, frames, max_n=40):
    """Screen-static pixels over the session (HUD/UI) as bool HxW at colour res, or None."""
    if len(frames) < 20:
        return None
    step = max(1, len(frames) // max_n)
    acc = sq = None
    n = 0
    for fr in frames[::step][:max_n]:
        c = s.colour(fr)[0].astype(np.float32)
        if acc is None:
            acc, sq = np.zeros_like(c), np.zeros_like(c)
        if c.shape != acc.shape:
            continue
        acc += c
        sq += c * c
        n += 1
    std = np.sqrt(np.maximum(sq / n - (acc / n) ** 2, 0)).mean(-1)
    return std < 2.0


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--game", help="dataset name (default: session.json name)")
    ap.add_argument("--out", help="output dir (default ~/.cache/refrakt/datasets/<game>-flow)")
    ap.add_argument("--probe-pairs", type=int, default=8)
    ap.add_argument("--probe-down", type=int, default=2, help="downsample factor for the convention search")
    ap.add_argument("--min-gain", type=float, default=0.15, help="required relative gain over zero motion")
    ap.add_argument("--candidate", help="force a candidate rank (mv0, mv1, ...) instead of the best gain")
    ap.add_argument("--max-pairs", type=int, default=100000)
    ap.add_argument("--dry-run", action="store_true", help="only report conventions")
    a = ap.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731

    for sp in a.sessions:
        s = Session(sp)
        game = a.game or s.info.get("slug") or s.info.get("name") or "game"
        out = a.out or os.path.expanduser(f"~/.cache/refrakt/datasets/{game}-flow")
        pairs0 = s.pairs(0)
        log(f"{s.name}: {len(s.frames)} frames, {len(pairs0)} consecutive pairs, "
            f"dropped {max((int(f.get('dropped', 0)) for f in s.frames), default=0)}")
        cands = {}
        for fr in s.frames:
            for m in fr.get("mv", []):
                c = cands.setdefault(int(m["id"]), {"n": 0, "format": m["format"], "w": m["w"], "h": m["h"],
                                                   "ranks": set(), "reasons": m.get("reasons", "")})
                c["n"] += 1
                c["ranks"].add(int(m["index"]))
        if not cands:
            log("  no motion-vector candidates recorded (REFRAKT_RECORD_MV=1?)")
            continue
        log("  candidates:")
        for cid, c in sorted(cands.items(), key=lambda kv: -kv[1]["n"]):
            log(f"    id {cid}: {c['w']}x{c['h']} fmt {c['format']} in {c['n']} frames, ranks {sorted(c['ranks'])} ({c['reasons']})")
        log("  convention search:")
        found = {}
        for cid in cands:
            try:
                r = probe_candidate(s, cid, a.probe_down, a.probe_pairs, log)
            except (ValueError, OSError) as e:
                log(f"    id {cid}: {e}")
                continue
            if r is None:
                log(f"    id {cid}: no consecutive pairs")
                continue
            if r["gain"] < a.min_gain:
                log(f"    id {cid}: rejected (gain {r['gain']:.2f} < {a.min_gain})")
                continue
            if r["zero_frac"] > 0.2:
                log(f"    id {cid}: {r['zero_frac']:.0%} of pixels are exactly zero: zero-filled static regions "
                    "(object-only velocity, UE style); those pixels are marked invalid")
            found[cid] = r
        if a.candidate:
            rank = int(a.candidate.lstrip("mv"))
            pick = [cid for cid in found if rank in cands[cid]["ranks"]]
        else:
            pick = sorted(found, key=lambda c: -found[c]["gain"])
        if not pick:
            log("  no candidate beats zero motion: nothing written")
            continue
        cid = pick[0]
        best = found[cid]
        log(f"  using id {cid} ({best['name']}, gain {best['gain']:.2f})")
        if a.dry_run:
            continue
        os.makedirs(out, exist_ok=True)
        meta_path = os.path.join(out, "meta.jsonl")
        meta = open(meta_path, "a")
        hud = hud_mask(s, s.frames)
        rev = None
        jit = []
        kept = 0
        for prev2, prev, cur in s.pairs(best["lag"])[:a.max_pairs]:
            mrec = s.mv_of(cur, cid)
            if not mrec:
                continue
            m, kind = decode_raw(s.file(mrec), mrec["w"], mrec["h"], mrec["format"])
            m = render_crop(m, cur)
            rh, rw = m.shape[:2]
            fr_cur, fr_prev = (prev, prev2) if best["lag"] == 1 else (cur, prev)
            c8, enc = s.colour(fr_cur)
            p8, _ = s.colour(fr_prev)
            H, W = c8.shape[:2]
            flow_r = mv_to_flow(m, best["conv"], rw, rh)
            zero = (m[..., 0] == 0) & (m[..., 1] == 0)
            flow = resize_flow(flow_r, W, H)
            finite = np.isfinite(flow).all(-1)
            flow = np.nan_to_num(flow)
            _, inside = warp(c8[..., :1].astype(np.float32), flow)
            valid = finite & inside
            if hud is not None and hud.shape == valid.shape:
                valid &= ~hud
            if best["zero_frac"] > 0.2:
                zr = np.asarray(Image.fromarray(zero.astype(np.uint8)).resize((W, H), Image.NEAREST)).astype(bool)
                valid &= ~zr
            # jitter hint: median flow of the frame in render pixels (a camera at rest shows the jitter delta)
            jit.append([float(np.median(flow_r[..., 0])), float(np.median(flow_r[..., 1]))])
            e, e0, _ = photometric(c8.astype(np.float32) / 255.0, p8.astype(np.float32) / 255.0, flow,
                                   textured(c8.mean(-1).astype(np.float32) / 255.0) & valid)
            sid = f"{game}-{s.name}-{int(fr_cur.get('frame', kept)):06d}"  # same id as gbuf_ingest for the same frame
            Image.fromarray(c8).save(os.path.join(out, sid + ".png"), compress_level=6)
            Image.fromarray(p8).save(os.path.join(out, sid + "_prev.png"), compress_level=6)
            np.save(os.path.join(out, sid + "_flow.npy"), flow.astype(np.float16))
            Image.fromarray(valid.astype(np.uint8) * 255).save(os.path.join(out, sid + "_valid.png"))
            d = fr_cur.get("depth")
            if d and os.path.exists(s.file(d)):
                z = vk.decode_depth(s.file(d), d["w"], d["h"], d["format"])
                if rev is None:
                    lr = fr_cur.get("layer_reversed_z")
                    rev = bool(lr) if lr is not None else ing.vote_reversed_z(
                        vk.decode_depth(s.file(f["depth"]), f["depth"]["w"], f["depth"]["h"], f["depth"]["format"])
                        for f in s.frames[:40])[0]
                inv, dkind = ing.z_to_inv(z, rev, s.info.get("near"), s.info.get("far"))
                inv[~ing.valid_mask(z, rev)] = 0.0
                if inv.shape != (H, W):
                    inv = np.asarray(Image.fromarray(inv).resize((W, H), Image.NEAREST))
                np.save(os.path.join(out, sid + "_invdepth.npy"), inv.astype(np.float32))
            rec = {"id": sid, "game": game, "session": s.name, "src_frame": fr_cur.get("frame"),
                   "prev_frame": fr_prev.get("frame"), "present": fr_cur.get("present"),
                   "prev_present": fr_prev.get("present"), "clip": cur.get("clip", 0),
                   "mv_file": mrec["file"], "mv_id": cid, "mv_format": mrec["format"], "mv_w": rw, "mv_h": rh,
                   "upscaled": (rw, rh) != (W, H), "convention": best["name"], "lag": best["lag"],
                   "photometric_err": round(e, 5), "photometric_err_zero": round(e0, 5),
                   "zero_filled_static": best["zero_frac"] > 0.2, "w": W, "h": H, "color_encoding": enc,
                   "flow": "current->previous, colour pixels, prev_pos = p + flow(p)",
                   "valid_frac": round(float(valid.mean()), 4)}
            meta.write(json.dumps(rec) + "\n")
            kept += 1
        meta.close()
        if jit:
            j = np.array(jit)
            log(f"  jitter hint: per-frame median flow (render px) x {j[:, 0].mean():+.3f}±{j[:, 0].std():.3f}, "
                f"y {j[:, 1].mean():+.3f}±{j[:, 1].std():.3f}; sub-pixel frame-to-frame variation with a still camera "
                "means the MV includes the TAA jitter delta")
        log(f"  wrote {kept} pairs -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
