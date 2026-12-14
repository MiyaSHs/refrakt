# SPDX-License-Identifier: MIT-0
"""Consecutive-frame pairs of an injector recorder session (refrakt inject --record DIR --record-every 0)
as a motion-eval dataset WITHOUT ground-truth flow (games with no camera poses, e.g. TF2): <id>.png,
<id>_prev.png and meta.jsonl (src_frame / src_frame_prev = recorder frame indices, as engine_reproject.py
and refrakt-motion-eval expect). Score with engine_reproject.py --stats-warp (photometric warp error).

    rec_pairs.py SESSION_DIR OUT_DIR [--stride 4] [--max 60]
"""
import argparse
import json
import os

import numpy as np
from PIL import Image


def color(sess, c):
    a = np.fromfile(os.path.join(sess, c["file"]), np.uint8).reshape(c["h"], c["w"], 4)
    if c.get("format") in (44, 50):  # B8G8R8A8 UNORM / SRGB
        a = a[..., [2, 1, 0]]
    return a[..., :3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("out")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--max", type=int, default=60)
    a = ap.parse_args()
    fr = [json.loads(l) for l in open(os.path.join(a.session, "frames.jsonl"))]
    os.makedirs(a.out, exist_ok=True)
    sname = os.path.basename(os.path.normpath(a.session))
    n = 0
    with open(os.path.join(a.out, "meta.jsonl"), "w") as meta:
        for i in range(1, len(fr), a.stride):
            c, p = fr[i], fr[i - 1]
            if c.get("present", 0) - p.get("present", -9) != 1 or "viewproj" not in c or "viewproj" not in p:
                continue
            if not (os.path.exists(os.path.join(a.session, c["color"]["file"]))
                    and os.path.exists(os.path.join(a.session, p["color"]["file"]))):
                continue
            pid = f"{sname[-6:]}-f{c['frame']:06d}"
            Image.fromarray(color(a.session, c["color"])).save(os.path.join(a.out, pid + ".png"))
            Image.fromarray(color(a.session, p["color"])).save(os.path.join(a.out, pid + "_prev.png"))
            meta.write(json.dumps({"id": pid, "session": sname, "clip": 0, "src_frame": c["frame"],
                                   "src_frame_prev": p["frame"], "w": c["color"]["w"], "h": c["color"]["h"]}) + "\n")
            n += 1
            if n >= a.max:
                break
    print(f"rec_pairs: {n} pairs -> {a.out}")


if __name__ == "__main__":
    main()
