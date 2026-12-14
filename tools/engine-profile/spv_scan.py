#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Offline SPIR-V scanner for engine profiles (mirrors layer/src/engine_profile.cpp analyseSpirv).

Reads modules dumped by the layer (REFRAKT_SHADER_DUMP=dir -> dir/<hash>.spv) and prints their
structural summary, or the ones a rule matches. Used to derive / verify the structural rules in
layer/src/engine_rules.cpp without committing any game shader code.

  spv_scan.py DIR [--stage fs|vs|cs] [--img3d N] [--storage3d N] [--consts a,b] [--reads lo-hi]
              [--hash HEX,...] [--top N] [--sort reads|words|img3d]
  spv_scan.py DIR --trace TRACE.txt     # per-shader draw counts / roles / targets from an engine trace
"""
import argparse
import collections
import glob
import os
import re
import struct
import sys

STAGE = {0: 0x1, 1: 0x2, 2: 0x4, 3: 0x8, 4: 0x10, 5: 0x20, 5267: 0x40, 5364: 0x40, 5268: 0x80, 5365: 0x80}
TEX_READ = set(range(87, 99)) | set(range(305, 316)) | {320}


def fnv64(data):
    h = 1469598103934665603
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def spv_string(words):
    out = bytearray()
    for w in words:
        for b in range(4):
            c = (w >> (8 * b)) & 0xFF
            if c == 0:
                return out.decode("utf-8", "replace")
            out.append(c)
    return out.decode("utf-8", "replace")


def analyse(data):
    n = len(data) // 4
    w = struct.unpack("<%dI" % n, data[: n * 4])
    info = dict(valid=False, hash=fnv64(data[: n * 4]), words=n, stages=0, entries=[], names=[], fconsts=set(),
                reads=0, writes=0, outputs=0, img3d=0, storage3d=0, kill=False, instrs=0)
    if n < 5 or w[0] != 0x07230203:
        return info
    f32 = set()
    i = 5
    while i < n:
        op, cnt = w[i] & 0xFFFF, w[i] >> 16
        if cnt == 0 or i + cnt > n:
            return info
        a = w[i + 1 : i + cnt]
        info["instrs"] += 1
        if op == 15 and len(a) >= 3:
            info["stages"] |= STAGE.get(a[0], 0)
            info["entries"].append(spv_string(a[2:]))
        elif op == 5 and len(a) >= 2:
            info["names"].append(spv_string(a[1:]))
        elif op == 6 and len(a) >= 3:
            info["names"].append(spv_string(a[2:]))
        elif op == 22 and len(a) >= 2 and a[1] == 32:
            f32.add(a[0])
        elif op in (43, 50) and len(a) == 3 and a[0] in f32:
            f = struct.unpack("<f", struct.pack("<I", a[2]))[0]
            if f == f and abs(f) != float("inf"):
                info["fconsts"].add(f)
        elif op == 25 and len(a) >= 7 and a[2] == 2:
            info["storage3d" if a[6] == 2 else "img3d"] += 1
        elif op == 59 and len(a) >= 3 and a[2] == 3:
            info["outputs"] += 1
        elif op in TEX_READ:
            info["reads"] += 1
        elif op == 99:
            info["writes"] += 1
        elif op in (252, 4416, 5380):
            info["kill"] = True
        i += cnt
    info["valid"] = True
    return info


def matches(info, args):
    if args.stage and not info["stages"] & {"vs": 1, "fs": 0x10, "cs": 0x20}[args.stage]:
        return False
    if args.hash and "%016x" % info["hash"] not in args.hash:
        return False
    if info["img3d"] < args.img3d or info["storage3d"] < args.storage3d:
        return False
    if args.reads:
        lo, _, hi = args.reads.partition("-")
        if not int(lo) <= info["reads"] <= int(hi or lo):
            return False
    for c in args.consts:
        tol = max(1e-4 * abs(c), 1e-7)
        if not any(abs(f - c) <= tol for f in info["fconsts"]):
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--stage", choices=["vs", "fs", "cs"])
    ap.add_argument("--img3d", type=int, default=0)
    ap.add_argument("--storage3d", type=int, default=0)
    ap.add_argument("--consts", type=lambda s: [float(x) for x in s.split(",") if x], default=[])
    ap.add_argument("--reads")
    ap.add_argument("--hash", type=lambda s: set(x.lower().rjust(16, "0") for x in s.split(",")), default=set())
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--sort", default="words", choices=["words", "reads", "img3d"])
    ap.add_argument("--show-consts", action="store_true")
    ap.add_argument("--trace", help="engine trace (REFRAKT_ENGINE_TRACE) to join: draws per fragment shader")
    args = ap.parse_args()

    infos = {}
    for p in glob.glob(os.path.join(args.dir, "*.spv")):
        with open(p, "rb") as f:
            info = analyse(f.read())
        infos["%016x" % info["hash"]] = info
    if args.trace:
        uses = collections.defaultdict(collections.Counter)
        rx = re.compile(r"col=(\S+) (\d+x\d+) f(-?\d+)(\(ui\))? .*cls=(\w+) bnd=(-?\d+).* n=(\d+).* fs=([0-9a-f]+) role=(\S+)")
        for line in open(args.trace, errors="replace"):
            m = rx.search(line)
            if m:
                uses[m.group(8)]["%s %s %s%s" % (m.group(2), "f" + m.group(3), m.group(5), " ui" if m.group(4) else "")] += 1
        for fs, c in sorted(uses.items(), key=lambda kv: -sum(kv[1].values()))[: args.top]:
            i = infos.get(fs)
            desc = "(not dumped)" if not i else "words=%d reads=%d img3d=%d consts=%d" % (
                i["words"], i["reads"], i["img3d"], len(i["fconsts"]))
            print(fs, sum(c.values()), desc, dict(c.most_common(4)))
        return
    sel = [i for i in infos.values() if i["valid"] and matches(i, args)]
    sel.sort(key=lambda i: -i[args.sort])
    print("%d modules, %d match" % (len(infos), len(sel)))
    for i in sel[: args.top]:
        st = "".join(n for b, n in ((1, "v"), (0x10, "f"), (0x20, "c")) if i["stages"] & b)
        print("%016x %s words=%d reads=%d writes=%d img3d=%d st3d=%d out=%d consts=%d entry=%s names=%s" % (
            i["hash"], st, i["words"], i["reads"], i["writes"], i["img3d"], i["storage3d"], i["outputs"],
            len(i["fconsts"]), ",".join(i["entries"]), ",".join(i["names"][:4])))
        if args.show_consts:
            print("   ", " ".join("%.6g" % f for f in sorted(i["fconsts"])))


if __name__ == "__main__":
    sys.exit(main())
