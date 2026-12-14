# SPDX-License-Identifier: MIT-0
"""Ingest finished Cyberpunk 2077 capture scenes into the dataset, then free the raw dumps.

    ingest_scenes.py [--out ~/.cache/refrakt/datasets/cp2077] [--keep-raw]

Reads $R/scenes.jsonl (drive.py mark SCENE start|end [k=v ...]; the start record's tags, e.g.
indoor=1 tod=night weather=rain shot=walk, become meta fields "cp_<k>"). Each finished window not yet ingested
becomes OUT_SPLIT/<scene>-NN/ (session.json with slug cp2077 and map = scene, frames.jsonl
lines of the window, symlinks to the raw dumps) and goes through `python -m refrakt_ml.ingest`
(reversed-Z, affine inverse depth: no near/far). Afterwards the raw dumps of the window, and of
the frames between windows (menus, loading, setup), are deleted unless --keep-raw.
OUT/split.json is rewritten after each scene: whole districts (Heywood, Pacifica) are the test split.

Before ingest, tools/capture/check_depth.py checks 8 evenly spaced frames of the window (depth/colour
edge alignment at offset 0, not flat, render size): a window with more than 2 failures is not ingested
(raw kept, logged to $R/qc.jsonl). Ingest options come from env INGEST_ARGS (e.g. "--depth-dtype float16
--min-dt 0.9 --dup-thresh 0.02").
"""
import argparse
import json
import os
import shlex
import subprocess
import time
import sys

R = os.environ.get("R", os.path.expanduser("~/.cache/refrakt/cp2077-run"))
ML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "ml")
PY = os.path.expanduser("~/.cache/refrakt/ml-venv/bin/python")


def windows(with_tags=False):
    starts, out = {}, []
    for line in open(os.path.join(R, "scenes.jsonl")):
        r = json.loads(line)
        if "start" in r:
            starts[r["map"]] = (r["start"], r.get("tags", {}))
        elif "end" in r and r["map"] in starts:
            s, tags = starts.pop(r["map"])
            if s[0] == r["end"][0]:
                out.append((r["map"], s[0], s[1], r["end"][1]) + ((tags,) if with_tags else ()))
    return out


def menu_frames(fpath, margin=2):
    """Line indices of fpath recorded while a menu (map) was open (drive.py menu_mark), +- margin."""
    out, start = set(), None
    for line in open(os.path.join(R, "scenes.jsonl")):
        r = json.loads(line)
        if "menu" not in r or r["at"][0] != fpath:
            continue
        if r["menu"] == "start":
            start = r["at"][1]
        elif start is not None:
            out.update(range(start - margin, r["at"][1] + margin + 1))
            start = None
    return out


def native(fr, size=(1920, 1080)):
    """Depth rendered at the swapchain size (no upscaler / dynamic resolution; the map view is 1280x720)."""
    d = fr["depth"]
    return (d.get("render_w", d["w"]), d.get("render_h", d["h"])) == size == (d["w"], d["h"])


def qc(d):
    """check_depth.py on 8 frames of the window -> (ok, summary dict)."""
    r = subprocess.run([PY, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "check_depth.py"),
                        d, "--sample", "8"], capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith("f")]
    fails = sum(l.endswith("FAIL") for l in lines)
    render = sorted({l.split(" render ")[1].split()[0] for l in lines if " render " in l})
    return fails <= 2 and len(lines) >= 4, {"checked": len(lines), "fail": fails, "render": render,
                                            "lines": lines[:8]}


TEST_DISTRICTS = ("heywood", "pacifica")  # held out whole districts


def write_split(out):
    maps = sorted({json.loads(l)["map"] for l in open(os.path.join(out, "meta.jsonl")) if l.strip()})
    test = [m for m in maps if m.split("-")[0] in TEST_DISTRICTS]
    split = {"test": test, "train": [m for m in maps if m not in test],
             "note": "held out whole districts: " + ", ".join(TEST_DISTRICTS)}
    tmp = os.path.join(out, "split.json.tmp")
    json.dump(split, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(out, "split.json"))


def rm_raw(sess, frames):
    for fr in frames:
        for k in ("color", "depth", "scene"):
            if k in fr:
                try:
                    os.remove(os.path.join(sess, fr[k]["file"]))
                except FileNotFoundError:
                    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/refrakt/datasets/cp2077"))
    ap.add_argument("--split", default=os.path.expanduser("~/.cache/refrakt/cp2077-split"))
    ap.add_argument("--keep-raw", action="store_true")
    a = ap.parse_args()
    done_p = os.path.join(R, "ingested.json")
    done = json.load(open(done_p)) if os.path.exists(done_p) else []
    extra = shlex.split(os.environ.get("INGEST_ARGS", ""))
    for scene, fpath, lo, hi, tags in windows(with_tags=True):
        key = f"{fpath}:{lo}:{hi}"
        if key in done:
            continue
        sess = os.path.dirname(fpath)
        lines = open(fpath).read().splitlines()
        n = len([x for x in os.listdir(a.split) if x.startswith(scene + "-")]) if os.path.isdir(a.split) else 0
        d = os.path.join(a.split, f"{scene}-{n:02d}")
        os.makedirs(d, exist_ok=True)
        info = json.load(open(os.path.join(sess, "session.json")))
        info.update(slug="cp2077", map=scene, reversed_z=True)
        json.dump(info, open(os.path.join(d, "session.json"), "w"))
        frames = [json.loads(l) for l in lines[lo:hi]]
        skip = menu_frames(fpath)
        keep = [fr for i, fr in enumerate(frames, lo) if i not in skip and native(fr)]
        if len(keep) < len(frames):
            print(f"  dropped {len(frames) - len(keep)} menu / non-native frames", flush=True)
        with open(os.path.join(d, "frames.jsonl"), "w") as fo:
            for fr in keep:
                for k in ("color", "depth", "scene"):
                    if k in fr:
                        dst = os.path.join(d, fr[k]["file"])
                        if not os.path.lexists(dst):
                            os.symlink(os.path.join(sess, fr[k]["file"]), dst)
                fo.write(json.dumps(fr) + "\n")
        print(f"{scene}: frames {lo}..{hi} -> {d}", flush=True)
        ok, q = qc(d)
        q.update(scene=scene, dir=d, ok=ok, time=time.time())
        with open(os.path.join(R, "qc.jsonl"), "a") as f:
            f.write(json.dumps(q) + "\n")
        print(f"  qc {'OK' if ok else 'FAIL'}: {q['checked'] - q['fail']}/{q['checked']} render {q['render']}", flush=True)
        if not ok:
            done.append(key)  # never ingest a window that failed QC; its raw stays for a look
            json.dump(done, open(done_p, "w"))
            continue
        rs = q["render"][0] if len(q["render"]) == 1 else "mixed"
        tag_args = [x for k, v in tags.items() for x in ("--tag", f"cp_{k}={v}")]
        tag_args += ["--tag", f"cp_render={rs}"]
        r = subprocess.run([PY, "-m", "refrakt_ml.ingest", d, "--out", a.out, "--map", scene,
                            "--reversed-z", "yes"] + extra + tag_args, cwd=ML)
        if r.returncode != 0:
            print("ingest failed", file=sys.stderr)
            sys.exit(1)
        subprocess.run([PY, os.path.join(os.path.dirname(os.path.abspath(__file__)), "overlay_mask.py"),
                        os.path.basename(d), "--data", a.out])
        subprocess.run([PY, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cap_close.py"),
                        os.path.basename(d), "--data", a.out], env=dict(os.environ, PRUNE_HAVE_LOCK="1"))
        done.append(key)
        json.dump(done, open(done_p, "w"))
        write_split(a.out)
        if not a.keep_raw:
            rm_raw(sess, frames)
            # frames before this window that belong to no window (menus, loading, setup)
            covered = set()
            for _, fp, l2, h2 in windows():
                if fp == fpath:
                    covered.update(range(l2, h2))
            rm_raw(sess, [json.loads(lines[i]) for i in range(lo) if i not in covered])


if __name__ == "__main__":
    main()
