# SPDX-License-Identifier: MIT-0
# Does v6's raw output carry scene scale? Per frame: real far/near ratio (p98/p2 of
# real inverse depth, valid pixels) vs raw-model statistics; and the affine shift b
# of raw = a*real + b relative to the raw range.
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, sys.argv[1])
import pipeline as pl  # noqa: E402
import flicker as fl  # noqa: E402

D = os.path.join(os.environ.get('XDG_CACHE_HOME') or os.path.expanduser('~/.cache'), 'refrakt', 'datasets', '')
sets = {'tf2': 12, 'gmod-anime': 10, 'cp2077': 10, 'palworld': 6, 'ggst': 4}
dm = pl.Daemon(fl.MODEL_NAMES['v6'])
rows = []
rng = np.random.default_rng(0)
for s, n in sets.items():
    fs = sorted(glob.glob(D + s + '/*_invdepth.npy'))
    if not fs:
        continue
    for f in rng.choice(fs, min(n, len(fs)), replace=False):
        base = f[:-len('_invdepth.npy')]
        if not os.path.exists(base + '.png'):
            continue
        c = cv2.imread(base + '.png')[..., ::-1].astype(np.float32) / 255
        H, W = c.shape[:2]
        mw, mh = pl.model_size_for(W, H)
        raw = dm.raw((pl.downscale(c, mw, mh) * 255 + 0.5).astype(np.uint8)).astype(np.float64)
        real = np.load(f).astype(np.float64)
        real = cv2.resize(real, (mw, mh), interpolation=cv2.INTER_NEAREST)
        ok = np.isfinite(real) & (real > 0)
        vp = base + '_valid.png'
        if os.path.exists(vp):
            v = cv2.resize(cv2.imread(vp, 0), (mw, mh), interpolation=cv2.INTER_NEAREST) > 127
            ok &= v
        if ok.mean() < 0.3:
            continue
        r2, r98 = np.percentile(real[ok], [2, 98])
        sky = (~ok).mean()  # invalid = sky/no depth usually
        a, b = np.linalg.lstsq(np.stack([real[ok], np.ones(ok.sum())], 1), raw[ok], rcond=None)[0]
        q2, q50, q98 = np.percentile(raw, [2, 50, 98])
        rows.append((os.path.basename(base)[:38], r98 / r2, q98 / max(q2, 1e-6), b / (q98 - q2), q2 / (q98 - q2), sky))
print('%-38s %9s %9s %8s %8s %5s' % ('frame', 'realFar/N', 'rawHi/Lo', 'shift', 'lo/rng', 'sky'))
for r in rows:
    print('%-38s %9.1f %9.1f %+8.2f %8.3f %5.2f' % r)
R = np.array([[r[1], r[2], r[4]] for r in rows])
print('corr log(real ratio) vs log(raw hi/lo): %.2f' % np.corrcoef(np.log(R[:, 0]), np.log(np.maximum(R[:, 1], 1.01)))[0, 1])
print('corr log(real ratio) vs raw lo/range: %.2f' % np.corrcoef(np.log(R[:, 0]), R[:, 2])[0, 1])
