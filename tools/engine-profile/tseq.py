#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
"""Per-pass summary of a REFRAKT_ENGINE_TRACE file: for each pass (B line) the draw classes and the
boundary index range, per present.  tseq.py trace.txt [presents]"""
import sys, re, collections
lines = open(sys.argv[1]).read().splitlines()
stop = int(sys.argv[2]) if len(sys.argv) > 2 else 2
pres = 0
cur = None
for l in lines:
    if l.startswith('PRESENT'):
        pres += 1
        print(l)
        if pres > stop:
            break
        continue
    if l.startswith('B ') or l.startswith('S '):
        if cur:
            print('   ', cur[0], dict(cur[1]), 'bnd', cur[2], '..', cur[3])
            cur = None
        print(l[:120])
        if l.startswith('B '):
            cur = [l.split()[2], collections.Counter(), None, None]
        continue
    if l.startswith('D') and cur:
        f = dict(kv.split('=', 1) for kv in l.split() if '=' in kv)
        cur[1][f.get('cls', '?') + '/dt' + f.get('dt', '?')] += 1
        if cur[2] is None:
            cur[2] = f.get('bnd') + ' p' + f.get('posts', '?')
        cur[3] = f.get('bnd') + ' p' + f.get('posts', '?')
if cur:
    print('   ', cur[0], dict(cur[1]), 'bnd', cur[2], '..', cur[3])
