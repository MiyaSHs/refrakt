# SPDX-License-Identifier: MIT-0
"""Is the engine camera stamped on each recorded depth the camera of THAT frame? (TF2 one-frame-off check.)

    python3 tools/motion-eval/cam_sync_check.py REC_SESSION_DIR [--tol 0.02] [--step 4] [--json OUT]

REC_SESSION_DIR: a recorder session (frames.jsonl with "viewproj", fNNNNNN.depth.raw f32), recorded every
frame (REFRAKT_RECORD_EVERY=0) during a camera pan. For each pair of consecutive presents (N-1, N) it reprojects
depth N with the stamped cameras (cam N, cam N-1) and counts the pixels whose predicted previous depth misses
depth N-1 by more than --tol (engine_motion.comp's test, engine_reproject.engine_flow). A pair is "off" when
that share is > 10 % while one of the shifted pairings (cam N-1 / cam N+1 for depth N, or cam N-2 / cam N for
depth N-1) explains it with < 3 %. Moving pairs only (camera changed by > 1e-4).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine_reproject import engine_flow  # noqa: E402


def load(sess):
    fr = [json.loads(l) for l in open(os.path.join(sess, "frames.jsonl")) if l.strip()]
    out = {}
    for r in fr:
        d = r.get("depth") or {}
        f = d.get("file") if isinstance(d, dict) else None
        if not f or "viewproj" not in r:
            continue
        out[int(r["present"])] = (os.path.join(sess, f), np.array(r["viewproj"], np.float64).reshape(4, 4),
                                  int(d.get("w", r.get("dw", 0))), int(d.get("h", r.get("dh", 0))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sess")
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--step", type=int, default=4, help="pixel subsampling")
    ap.add_argument("--json")
    a = ap.parse_args()
    fr = load(a.sess)
    keys = sorted(fr)
    zc = {}

    def z(p):
        if p not in zc:
            f, _, w, h = fr[p]
            zc[p] = np.fromfile(f, np.float32).reshape(h, w)[:: a.step, :: a.step]
        return zc[p]

    rows = []
    for p in keys:
        if p - 1 not in fr:
            continue
        cn, cp = fr[p][1], fr[p - 1][1]
        if np.abs(cn - cp).max() < 1e-4:
            continue  # camera still
        _, dyn = engine_flow(z(p), z(p - 1), cn, cp, a.tol)
        r = {"present": p, "dyn": float(dyn.mean())}
        alts = {}
        if p + 1 in fr:
            alts["depthN_camN+1"] = (fr[p + 1][1], cp)
        if p - 2 in fr:
            alts["depthN_camN-1"] = (cp, fr[p - 2][1])
            alts["prev_camN-2"] = (cn, fr[p - 2][1])
        for k, (c1, c0) in alts.items():
            _, d2 = engine_flow(z(p), z(p - 1), c1, c0, a.tol)
            r[k] = float(d2.mean())
        r["off"] = r["dyn"] > 0.10 and any(r[k] < 0.03 for k in alts)
        rows.append(r)
    if not rows:
        print("no moving consecutive pairs with cameras", file=sys.stderr)
        return 1
    off = sum(r["off"] for r in rows)
    dyn = np.array([r["dyn"] for r in rows])
    print(f"{a.sess}: {len(rows)} moving pairs, one-frame-off {off} ({100 * off / len(rows):.1f} %), "
          f"dynamic share median {100 * np.median(dyn):.2f} % p90 {100 * np.percentile(dyn, 90):.2f} % "
          f"(pairs > 10 %: {int((dyn > 0.1).sum())})")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
