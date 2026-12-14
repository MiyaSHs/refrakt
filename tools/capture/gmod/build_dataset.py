# SPDX-License-Identifier: MIT-0
"""GMod recorder sessions -> refrakt dataset (via refrakt_ml.ingest) with a model/map test split.

    python3 build_dataset.py --rec REC_ROOT --split split.json --out ~/.cache/refrakt/datasets/gmod-anime \
        --work WORK_DIR --py ~/.cache/refrakt/capture-venv/bin/python [--ml ML_DIR]

For every finished session (gmod_session.json + shot_frames.jsonl + lua_shots.jsonl) the captures
that belong to a shot are split into a train part (game "gmod": train models on a train map) and a
test part (game "gmod-test": any held-out model in the shot, or a held-out map), written as
ingest-ready session dirs under WORK_DIR (symlinks to the raw dumps) and ingested with the Lua camera
near/far. Afterwards every meta.jsonl record gets: split, test_reason, shot type, models (mdl/item),
fov; the depth of each kept frame is checked against the Lua ray probes (view-space z of world hits),
summary in OUT/depth_check.json. Sessions already ingested (WORK_DIR/<name>/.ingested) are skipped.
"""
import argparse
import fcntl
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import depth_qc  # noqa: E402
import overlay_qc  # noqa: E402
import studio_qc  # noqa: E402
from PIL import Image

MIN_LUMA = 20
MIN_CHAR_LUMA = 30  # mean luma inside the characters' screen box (dark characters on a lit map)
OVERLAY = re.compile(r"blush|tear|lens|eye|shadow|nosepad|emoji|highlight|shine|cheek|brow|lash|glass|spec|hilight"
                     r"|face_?add|mouth|tooth|teeth|tongue|shade|sweat|kira|star|effect|fx|glow|light")


STUDIO_MAX_BAD = 0.02  # studio frame: at most 2 % of plate pixels (outside characters) off the analytic depth


def flat_white_models(png, models, lum=235, flat=2.0, frac=0.5):
    """Models whose in-frame bone pixels are mostly flat near-white (7x7 window min luma >= lum, std < flat)."""
    im = None
    out = []
    for m in models:
        bp = m.get("bp") or []
        if len(bp) < 6:
            continue
        if im is None:
            im = np.asarray(Image.open(png).convert("L"), dtype=np.float32)
        h, w = im.shape
        n = nw = 0
        for b in bp:
            x, y = int((b[0] + 1) / 2 * w), int((1 - b[1]) / 2 * h)
            if 3 <= x < w - 3 and 3 <= y < h - 3:
                p = im[y - 3:y + 4, x - 3:x + 4]
                n += 1
                nw += bool(p.min() >= lum and p.std() < flat)
        if n >= 6 and nw >= frac * n:
            out.append(m["mdl"])
    return out


def load_jsonl(p):
    if not os.path.isfile(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--py", default=os.path.expanduser("~/.cache/refrakt/capture-venv/bin/python"))
    ap.add_argument("--blocklist", default=os.path.expanduser("~/.cache/refrakt/train-gmod/depth_blocklist.json"),
                    help="models seen missing from depth (auto-built here); frames with them go to the bad list")
    ap.add_argument("--survey", default=os.path.expanduser("~/.cache/refrakt/train-gmod/depthqc/survey.jsonl"))
    ap.add_argument("--bad-dir", default=os.path.expanduser("~/.cache/refrakt/train-multi/bad_frames"))
    ap.add_argument("--ml", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "ml"))
    a = ap.parse_args()
    a.out, a.work, a.split = (os.path.abspath(os.path.expanduser(x)) for x in (a.out, a.work, a.split))
    recs_ = [os.path.abspath(os.path.expanduser(x)) for x in a.rec.split(",") if x]  # one root per capture instance

    os.makedirs(a.out, exist_ok=True)
    # parallel capture instances each trigger a build: at most one waits behind the running one (it will
    # see every session finished before it starts), the others leave
    q = open(os.path.join(a.out, ".build.queue"), "a")
    try:
        fcntl.flock(q, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("a build is already queued: leaving it to that one", flush=True)
        return 0
    lock = open(os.path.join(a.out, ".build.lock"), "a")
    fcntl.flock(lock, fcntl.LOCK_EX)  # one builder at a time
    q.close()
    split = json.load(open(a.split))
    test_maps = set(split["test_maps"])
    msplit = {m["mdl"]: m["split"] for m in split["models"]}
    try:  # hero source tag by workshop item (hero_models.py)
        hero_src = json.load(open(os.path.expanduser("~/.cache/refrakt/hero/hero_sources.json")))
    except (OSError, ValueError):
        hero_src = {}
    sty_items = set(split.get("stylized_items", []))
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    shotinfo = {}  # (work session name, src frame) -> shot record
    for gs in sorted(g_ for r_ in recs_ for g_ in glob.glob(os.path.join(r_, "*", "gmod_session.json"))):
        sess = os.path.dirname(gs)
        g = json.load(open(gs))
        if g.get("mode") == "clip":  # flow-GT clip sessions: tools/capture/flow/gmod_flow_gt.py
            continue
        shots ={s["k"]: s for s in load_jsonl(os.path.join(sess, "lua_shots.jsonl"))}
        pairs = load_jsonl(os.path.join(sess, "shot_frames.jsonl"))
        frames = {f["frame"]: f for f in load_jsonl(os.path.join(sess, "frames.jsonl"))}
        info = json.load(open(os.path.join(sess, "session.json")))
        parts = {"train": [], "test": []}
        for p in pairs:
            s, fr = shots.get(p["k"]), frames.get(p["frame"])
            if not s or not fr:  # (raw files are gone after ingest: shot info is still needed for meta/QC)
                continue
            tm = any(msplit.get(m["mdl"], m.get("split")) == "test" or (m.get("bone") or {}).get("test_preset")
                     for m in s["models"])
            tmap = g["map"] in test_maps
            reason = "both" if tm and tmap else "model" if tm else "map" if tmap else None
            parts["test" if reason else "train"].append((fr, s, reason))
        for part, lst in parts.items():
            if not lst:
                continue
            name = f"{g['map']}__r{g.get('round', 0)}__{os.path.basename(sess)[-6:]}__{part}"
            d = os.path.join(a.work, name)
            for fr, s, reason in lst:
                shotinfo[(name, fr["frame"])] = (s, part, reason)
            if os.path.exists(os.path.join(d, ".ingested")):
                continue
            os.makedirs(d, exist_ok=True)
            meta = dict(info, name="gmod" if part == "train" else "gmod-test", map=g["map"], near=g["znear"],
                        far=g["zfar"], reversed_z=False)
            json.dump(meta, open(os.path.join(d, "session.json"), "w"))
            with open(os.path.join(d, "frames.jsonl"), "w") as fo:
                for fr, s, reason in lst:
                    if not os.path.exists(os.path.join(sess, fr["depth"]["file"])):
                        continue
                    for kk in ("color", "depth"):
                        dst = os.path.join(d, fr[kk]["file"])
                        if not os.path.lexists(dst):
                            os.symlink(os.path.join(sess, fr[kk]["file"]), dst)
                    fo.write(json.dumps(fr) + "\n")
            r = subprocess.run([a.py, "-m", "refrakt_ml.ingest", d, "--out", a.out, "--map", g["map"]],
                               cwd=os.path.abspath(a.ml), capture_output=True, text=True)
            print(r.stdout.strip(), r.stderr.strip()[-500:], flush=True)
            if r.returncode == 0:
                open(os.path.join(d, ".ingested"), "w").write("ok\n")
                for fr, _, _ in lst:  # disk cap: the dataset copy is all we keep (symlink targets too)
                    for kk in ("color", "depth"):
                        try:
                            os.remove(os.path.join(sess, fr[kk]["file"]))
                        except OSError:
                            pass
    if os.path.exists(os.path.join(a.out, "hud.png")):
        os.remove(os.path.join(a.out, "hud.png"))  # no HUD in these captures (hidden by the Lua script)

    # enrich meta + depth check against the Lua probes
    mp = os.path.join(a.out, "meta.jsonl")
    recs = load_jsonl(mp)
    errs, n_probe, per_frame_bad = [], 0, 0
    out, dark = [], {}
    try:
        block = json.load(open(a.blocklist))
    except (OSError, ValueError):
        block = {}
    newbad, unbad = {}, set()
    nodepth = set()  # models with non-additive see-through materials (Lua survey of the engine's materials)
    if a.survey and os.path.exists(a.survey):
        for sv in load_jsonl(a.survey):
            # face overlays (blush, tears, lenses...) sit on an opaque face that writes depth: ignored
            if any(mi.get("nodepth") and not mi.get("err") and not OVERLAY.search(mi["name"].lower())
                   for mi in sv.get("mats") or []):
                nodepth.add(sv["mdl"])
    for r in recs:
        si = shotinfo.get((r["session"], r["src_frame"]))
        if si:
            s, part, reason = si
            if "geo_qc" not in r:  # enrich once (later builds see the shot again: keep depth_miss)
                r.update(split=part, test_reason=reason, shot=s["shot"], fov=s["fov"], hfov=s["hfov"],
                     models=[{"mdl": m["mdl"], "item": m["item"], "kind": m["kind"], "scale": m.get("scale", 1),
                              "bone_preset": (m.get("bone") or {}).get("preset"), "bone_scale": (m.get("bone") or {}).get("bones"),
                              "stylized_model": bool(m.get("stylized_model") or m["item"] in sty_items)}
                             for m in s["models"]],
                     cam=s["cam"], ang=s["ang"], framing=s.get("framing", "v1"),
                     n_chars=s.get("n_chars", len(s["models"])), angle_class=s.get("angle_class"),
                     cam_h=s.get("cam_h"), pitch=s.get("pitch"),
                     dist=[m.get("dist") for m in s["models"]],
                     vis_frac=s.get("vis_frac"), near_cover=s.get("near_cover"), light_at=s.get("light_at"),
                     scene=s.get("scene", "map"), group_h=s.get("group_h"), char_light=s.get("char_light"),
                     view=s.get("view"), lineup=s.get("lineup"))
                if s.get("studio"):
                    r["studio"] = {k: v for k, v in s["studio"].items() if k != "pts"}
            if "char_h" not in r:  # hero meta: source of the characters, frame-height share, hero-test eval set
                srcs = sorted({hero_src[m["item"]] for m in s["models"] if m["item"] in hero_src})
                r["source"] = srcs[0] if len(srcs) == 1 else ("+".join(srcs) if srcs else None)
                r["char_h"] = s.get("group_h")
                if s.get("hero"):
                    r["hero"] = True
                    if part == "test" and reason in ("model", "both"):
                        r["eval_set"] = "hero-test"
            r["bone_presets"] = sorted({m["bone_preset"] for m in r["models"] if m["bone_preset"]})
            r["stylized"] = bool(r["bone_presets"] or any(abs(m["scale"] - 1) > 0.05 or m["stylized_model"]
                                                            for m in r["models"]))
            # studio plates are client models: the Lua probe traces go through them to the map behind
            if "probe_err" not in r and not s.get("studio") and os.path.exists(os.path.join(a.out, r["id"] + "_invdepth.npy")):
                inv = np.load(os.path.join(a.out, r["id"] + "_invdepth.npy"), mmap_mode="r")
                h, w = inv.shape
                fe = []
                for pr in s["probes"]:
                    if not pr["hit"] or pr["sky"] or not pr["world"] or pr["z"] <= 0:
                        continue
                    x = int(round((pr["u"] + 1) / 2 * (w - 1)))
                    y = int(round((1 - pr["v"]) / 2 * (h - 1)))
                    v = float(inv[y, x])
                    if v <= 0:
                        continue
                    fe.append(abs(1.0 / v / pr["z"] - 1.0))
                if fe:
                    r["probe_err"] = round(float(np.median(fe)), 5)
                    errs += fe
                    n_probe += len(fe)
                    per_frame_bad += float(np.median(fe)) > 0.05
        if si and "depth_qc" not in r and os.path.exists(os.path.join(a.out, r["id"] + "_invdepth.npy")) and (s.get("grid") or any(m.get("bp") for m in s["models"])):
            inv = np.load(os.path.join(a.out, r["id"] + "_invdepth.npy"))
            q, mask = depth_qc.frame_qc(inv, s)
            for m, f in zip(r["models"], q["models"]):
                m["depth_miss"] = f
            r["depth_fix"] = s.get("depth_fix")
            r["glass_invalid_frac"] = q["glass_frac"]
            if mask is not None and mask.any():
                vp = os.path.join(a.out, r["id"] + "_valid.png")
                vm = np.asarray(Image.open(vp)).copy() if os.path.exists(vp) else (inv > 0).astype(np.uint8) * 255
                vm[mask] = 0
                Image.fromarray(vm).save(vp)
                r["valid_frac"] = round(float((vm > 0).mean()), 4)
            # ragdolls: bones were sampled before physics moved them (often out of frame) - not a depth error
            rag = {m["mdl"] for m in s["models"] if m.get("kind") == "ragdoll"}
            q["missing"] = [mdl for mdl in q["missing"] if mdl not in rag]
            for mdl in (q["missing"] if s.get("fixv", 0) >= 3 else []):  # full fix on and still missing
                e = block.setdefault(mdl, {"frames": 0, "first": r["id"]})
                e["frames"] += 1
            r["depth_qc"] = {"missing": q["missing"], "glass_frac": q["glass_frac"]}
            st_pts = (s.get("studio") or {}).get("pts") or []
            if s.get("studio") and not s["studio"].get("depthfix"):
                # before the depth fix, map grass/foliage/props stayed in the depth behind the RGB plates
                newbad[r["id"]] = "studio plates not in depth (pre-fix studio frame)"
            elif s.get("studio") and s["studio"].get("planes"):
                # two-sided per-pixel check against the analytic plate depth (outside the characters): map
                # geometry nearer than a plate in the depth (plate not written) fails as well as a missing plate
                bf, n_s, _ = studio_qc.check(inv, s)
                r["depth_qc"]["studio_err"] = round(bf, 4) if bf is not None else None
                if bf is None or n_s < 1000 or bf > STUDIO_MAX_BAD:
                    newbad[r["id"]] = "studio plate depth != analytic plate depth (%s of plate pixels off by > 3 %%)" % (
                        "n/a" if bf is None else "%.1f %%" % (100 * bf))
            elif st_pts:  # studio backdrop/floor plates: real model geometry, must be in the depth buffer
                n_s, miss_s = depth_qc.model_check(inv, st_pts, 1.0)
                r["depth_qc"]["studio_miss"] = round(miss_s / n_s, 3) if n_s else None
                if n_s >= 6 and miss_s / n_s > 0.3:
                    newbad[r["id"]] = "studio backdrop missing from depth"
            clipped = [m["mdl"] for m in s["models"] if (m.get("wall_clip") or 0) > 0]
            if clipped:
                r["depth_qc"]["wall_clip"] = clipped
            if q["missing"]:
                newbad[r["id"]] = "model missing from depth: " + ",".join(q["missing"])
            elif clipped:
                newbad[r["id"]] = "character clipped by world geometry: " + ",".join(clipped)
            elif (q["glass_frac"] or 0) > 0.25:
                newbad[r["id"]] = "glass/translucent map surfaces > 25 %% of frame (%.2f)" % q["glass_frac"]
        if si and "geo_qc" not in r:
            inv = np.load(os.path.join(a.out, r["id"] + "_invdepth.npy"), mmap_mode="r")
            n, nb = depth_qc.probe_check(inv, s.get("probes"))
            r["geo_qc"] = [n, nb]
            # pre-fix = captured before capture-pipeline version 3 (one scene view per frame, depth pass for
            # see-through materials, injector copy-extend): ~6 % of characters silently missing from depth, not
            # detectable afterwards -> every such frame goes to the bad list
            r["fixv"] = s.get("fixv", 0)
            r["prefix"] = r["fixv"] < 3
            r["flush"] = s.get("flush")
            if depth_qc.probes_bad(n, nb):
                newbad[r["id"]] = "geometry without depth (%d of %d probes)" % (nb, n)
            elif r["prefix"]:
                tm = [m["mdl"] for m in s["models"] if m["mdl"] in nodepth]
                if tm:  # captured before the depth-copy fix: see-through parts of these models had no depth
                    newbad[r["id"]] = "model with see-through materials, pre-fix: " + ",".join(tm)
        if si:  # every build: the pre-fix rule changed after frames were first checked
            r["fixv"] = s.get("fixv", 0)
            r["prefix"] = r["fixv"] < 3
        if "mean_luma" not in r:
            png = os.path.join(a.out, r["id"] + ".png")
            if os.path.exists(png):
                im = np.asarray(Image.open(png).convert("L").reduce(4), dtype=np.float32)
                r["mean_luma"] = round(float(im.mean()), 2)
                cl = None
                bps = [b for m in ((si[0]["models"] if si else []) or []) for b in (m.get("bp") or [])]
                if len(bps) >= 6:  # characters' screen box from the in-frame bone projections
                    hh, ww = im.shape
                    us = [(b[0] + 1) / 2 * ww for b in bps]
                    vs = [(1 - b[1]) / 2 * hh for b in bps]
                    x0, x1 = int(max(0, min(us))), int(min(ww, max(us) + 1))
                    y0, y1 = int(max(0, min(vs))), int(min(hh, max(vs) + 1))
                    if x1 - x0 >= 2 and y1 - y0 >= 2:
                        cl = round(float(im[y0:y1, x0:x1].mean()), 2)
                r["char_luma"] = cl
                wf = flat_white_models(png, (si[0]["models"] if si else []) or [])
                if wf:  # fullbright / failed material: the body renders as flat white, no texture or shading
                    newbad[r["id"]] = "character material failed (flat white body): " + ",".join(wf)
                elif not (si and si[0].get("studio")) and overlay_qc.has_panel(png):  # 2-D window over the view (no depth); white studio plates are not overlays
                    newbad[r["id"]] = "2-D screen overlay (white panel) over the view"
                if r["mean_luma"] < MIN_LUMA or (cl is not None and cl < MIN_CHAR_LUMA):  # near-black RGB / characters
                    for suf in (".png", "_invdepth.npy", "_valid.png"):
                        try:
                            os.remove(os.path.join(a.out, r["id"] + suf))
                        except OSError:
                            pass
                    dark[r["map"]] = dark.get(r["map"], 0) + 1
                    continue
        out.append(r)
    # pre-fix frames of maps whose probes caught wrong-view depth in >= 5 % of frames (monitor cameras, water
    # views): the probes only catch gross cases, so the rest of that map's pre-fix frames are not trusted either
    pm = {}
    for r in out:
        if r.get("prefix") and r.get("geo_qc"):
            t = pm.setdefault(r["map"], [0, 0])
            t[0] += 1
            t[1] += depth_qc.probes_bad(*r["geo_qc"])
    badmaps = {k for k, (n, b) in pm.items() if n and b / n >= 0.05}
    if badmaps:
        print("pre-fix frames flagged on maps with extra views:", sorted(badmaps), flush=True)
    # frames (old ones too) containing a blocklisted model (seen missing from depth twice with the fix on)
    for r in out:
        hit = [m["mdl"] for m in r.get("models") or [] if block.get(m["mdl"], {}).get("frames", 0) >= 2]
        if not hit and (r.get("depth_bad") or "").startswith("model in depth blocklist"):
            r.pop("depth_bad")  # model no longer blocked (blocklist reset); the bad-list entry goes below
            unbad.add(r["id"])
        if r.get("prefix") and r["id"] not in newbad and not (r.get("depth_bad") or "").startswith(("geometry", "model")):
            newbad[r["id"]] = "captured before the depth-capture fix (v3): characters may be missing from depth"
            unbad.discard(r["id"])
        if hit and r["id"] not in newbad:
            newbad[r["id"]] = "model in depth blocklist: " + ",".join(hit)
        if r["id"] in newbad:
            r["depth_bad"] = newbad[r["id"]]
    json.dump(block, open(a.blocklist + ".tmp", "w"), indent=1)
    os.replace(a.blocklist + ".tmp", a.blocklist)
    if newbad or unbad:
        os.makedirs(a.bad_dir, exist_ok=True)
        bp = os.path.join(a.bad_dir, os.path.basename(os.path.normpath(a.out)) + ".json")
        try:
            st = json.load(open(bp))
        except (OSError, ValueError):
            st = {"bad": {}, "checked": []}
        st.setdefault("bad", {}).update(newbad)
        for i in unbad:
            st["bad"].pop(i, None)
        json.dump(st, open(bp + ".tmp", "w"))
        os.replace(bp + ".tmp", bp)
        print("depth QC: %d frames flagged bad, blocklist %d models" % (len(newbad), len(block)), flush=True)
    if dark:
        print("dropped dark frames (mean luma < %d or character-box luma < %d):" % (MIN_LUMA, MIN_CHAR_LUMA), dark)
        dp = os.path.join(a.out, "dark_dropped.json")
        old = json.load(open(dp)) if os.path.exists(dp) else {}
        for k, v in dark.items():
            old[k] = old.get(k, 0) + v
        json.dump(old, open(dp, "w"), indent=1)
    with open(mp + ".tmp", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    os.replace(mp + ".tmp", mp)
    e = np.array(errs) if errs else np.zeros(1)
    chk = {"frames": len(out), "probes": n_probe, "median_rel_err": float(np.median(e)),
           "frac_within_1pct": float((e < 0.01).mean()), "frac_within_5pct": float((e < 0.05).mean()),
           "frames_median_err_over_5pct": int(per_frame_bad),
           "note": "probe = Lua ray through pixel (u,v), view-space z of the first world/static-prop hit; "
                   "models are client-side (not traced) so occluded probes count as errors"}
    json.dump(chk, open(os.path.join(a.out, "depth_check.json"), "w"), indent=1)
    sp = dict(split)
    sp["stylized_counts"] = {k: sum(1 for r in out if r.get("split") == k and r.get("stylized")) for k in ("train", "test")}
    sp["counts"] = {k: sum(1 for r in out if r.get("split") == k) for k in ("train", "test")}
    sp["test_reason_counts"] = {k: sum(1 for r in out if r.get("test_reason") == k) for k in ("model", "map", "both")}
    used = {m["mdl"] for r in out for m in r.get("models", [])}
    sp["distinct_models_in_frames"] = len(used)
    sp["distinct_test_models_in_frames"] = len({x for x in used if msplit.get(x) == "test"})
    json.dump(sp, open(os.path.join(a.out, "split.json"), "w"), indent=1)
    with open(os.path.join(a.out, "test_ids.txt"), "w") as f, \
            open(os.path.join(a.out, "test_stylized_ids.txt"), "w") as fs:
        for r in out:
            if r.get("split") == "test":
                f.write(r["id"] + "\n")
                if r.get("stylized"):
                    fs.write(r["id"] + "\n")
    print(json.dumps(chk), json.dumps(sp["counts"]), "models", len(used))
    return 0


if __name__ == "__main__":
    sys.exit(main())
