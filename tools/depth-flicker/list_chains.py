# SPDX-License-Identifier: MIT-0
"""List consecutive-frame chains ("prev" links) in a refrakt dataset meta.jsonl.

usage: python3 list_chains.py ~/.cache/refrakt/datasets/ggst [min_len]
"""
import json
import os
import sys


def chains(dataset_dir):
    rows = [json.loads(line) for line in open(os.path.join(dataset_dir, "meta.jsonl"))]
    out, cur = [], []
    for r in rows:
        if r.get("prev") and cur and cur[-1]["id"] == r["prev"]:
            cur.append(r)
        else:
            if cur:
                out.append(cur)
            cur = [r]
    if cur:
        out.append(cur)
    return out


if __name__ == "__main__":
    min_len = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    for c in chains(os.path.expanduser(sys.argv[1])):
        if len(c) >= min_len:
            print(c[0]["id"], len(c), round(c[-1]["t"] - c[0]["t"], 2), "s")
