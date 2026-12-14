# SPDX-License-Identifier: MIT-0
"""Re-run the analytic plate-depth QC (studio_qc.check) on every built studio / void frame that logged its
plates, and update the bad list and meta depth_qc.studio_err (after a QC change).

    python studio_requeue.py [--dry]
"""
import glob
import json
import os
import sys

import numpy as np

np.seterr(invalid="ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import studio_qc  # noqa: E402

H = os.path.expanduser("~")
D = H + "/.cache/refrakt/datasets/gmod-anime"
BP = H + "/.cache/refrakt/train-multi/bad_frames/gmod-anime.json"
MAXB = 0.02
TAG = "studio plate depth != analytic plate depth"


def main():
    dry = "--dry" in sys.argv
    import fcntl
    lock = open(D + "/.build.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX)  # not while a build rewrites meta.jsonl
    meta = [json.loads(l) for l in open(D + "/meta.jsonl")]
    by = {}
    for r in meta:
        if (r.get("studio") or {}).get("planes"):
            by.setdefault(r["session"].split("__")[2], {})[r["src_frame"]] = r
    st = json.load(open(BP))
    bad = st["bad"]
    nadd = nrem = n = 0
    errs = {}
    for lp in glob.glob(H + "/.cache/refrakt/train-gmod/rec*/gmod.exe-*/lua_shots.jsonl"):
        S = os.path.dirname(lp)
        tag = S.rsplit("-", 1)[1]
        if tag not in by or not os.path.exists(S + "/shot_frames.jsonl"):
            continue
        shots = {}
        for l in open(lp):
            try:
                s = json.loads(l); shots[s["k"]] = s
            except ValueError:
                pass
        for l in open(S + "/shot_frames.jsonl"):
            x = json.loads(l)
            r, s = by[tag].get(x["frame"]), shots.get(x["k"])
            p = D + "/" + r["id"] + "_invdepth.npy" if r else ""
            if not r or not s or not (s.get("studio") or {}).get("planes") or not os.path.exists(p):
                continue
            bf, ns, _ = studio_qc.check(np.load(p), s)
            n += 1
            errs[r["id"]] = None if bf is None else round(bf, 4)
            fail = bf is None or ns < 1000 or bf > MAXB
            cur = bad.get(r["id"], "")
            if fail and r["id"] not in bad:
                bad[r["id"]] = TAG + " (%s of plate pixels off by > 3 %%)" % ("n/a" if bf is None else "%.1f %%" % (100 * bf))
                nadd += 1
            elif not fail and cur.startswith(TAG):
                bad.pop(r["id"]); nrem += 1
    print("studio/void frames checked", n, "newly bad", nadd, "un-bad", nrem)
    if dry:
        return
    for r in meta:
        if r["id"] in errs:
            r.setdefault("depth_qc", {})["studio_err"] = errs[r["id"]]
            if (r.get("depth_bad") or "").startswith(TAG) and r["id"] not in bad:
                r.pop("depth_bad")  # passes the current QC
            elif r["id"] in bad and bad[r["id"]].startswith(TAG):
                r["depth_bad"] = bad[r["id"]]
    json.dump(st, open(BP + ".tmp", "w")); os.replace(BP + ".tmp", BP)
    with open(D + "/meta.jsonl.tmp", "w") as f:
        for r in meta:
            f.write(json.dumps(r) + "\n")
    os.replace(D + "/meta.jsonl.tmp", D + "/meta.jsonl")


if __name__ == "__main__":
    main()
