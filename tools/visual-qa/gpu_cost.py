# SPDX-License-Identifier: MIT-0
# Per-pass GPU cost from a static.sh run with QA_STATS_POLL (OUTDIR/stats.jsonl):
#   gpu_cost.py OUTDIR [--json]
# Each stats.json snapshot holds one frame's GPU timestamps. On a shared GPU a
# single frame is noisy (other processes' work lands between timestamps), so
# this prints the median and the 10th percentile per pass over all distinct
# snapshots, and "chain" = sum of the effect medians (providers listed apart).
import json, sys, os
import statistics


def load(out_dir):
    rows, seen = [], set()
    path = os.path.join(out_dir, 'stats.jsonl')
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue  # a snapshot caught mid-write
        key = j.get('presents')
        if key in seen or 'gpu_ms' not in j:
            continue
        seen.add(key)
        rows.append(j['gpu_ms'])
    return rows


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]


def summarise(rows):
    passes = {}
    for r in rows:
        for k, v in r.get('passes', {}).items():
            passes.setdefault(k, []).append(v)
    res = {'samples': len(rows), 'passes': {}}
    for k, v in passes.items():
        res['passes'][k] = {'median': statistics.median(v), 'p10': pct(v, 0.1), 'min': min(v)}
    eff = {k: v for k, v in res['passes'].items() if not k.startswith('provider:')}
    res['chain_median'] = sum(v['median'] for v in eff.values())
    res['chain_p10'] = sum(v['p10'] for v in eff.values())
    res['chain_min'] = sum(v['min'] for v in eff.values())
    prov = {k: v for k, v in res['passes'].items() if k.startswith('provider:')}
    res['providers_median'] = sum(v['median'] for v in prov.values())
    return res


if __name__ == '__main__':
    res = summarise(load(sys.argv[1]))
    if '--json' in sys.argv:
        print(json.dumps(res))
    else:
        print('%d samples' % res['samples'])
        for k, v in res['passes'].items():
            print('  %-40s median %6.3f ms  p10 %6.3f ms  min %6.3f ms' % (k, v['median'], v['p10'], v['min']))
        print('  effects: median sum %.3f ms, p10 sum %.3f ms, min sum %.3f ms; providers %.3f ms' %
              (res['chain_median'], res['chain_p10'], res['chain_min'], res['providers_median']))
