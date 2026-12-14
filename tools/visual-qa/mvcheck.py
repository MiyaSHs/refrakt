# SPDX-License-Identifier: MIT-0
# Motion-vector sign/accuracy check on a refrakt dump: warp prev by +mv / -mv / 0, compare to source.
import sys, json, numpy as np
from PIL import Image
d = sys.argv[1]
src = np.asarray(Image.open(d + '/source.png').convert('L'), np.float32) / 255
prev = np.asarray(Image.open(d + '/prev.png').convert('L'), np.float32) / 255
mv = np.load(d + '/motion.npy').astype(np.float32)[..., :2]
conf = np.load(d + '/motion.2.npy').astype(np.float32)[..., 0] if len(sys.argv) < 3 else None
H, W = src.shape
if mv.shape[:2] != (H, W):
    sy, sx = H / mv.shape[0], W / mv.shape[1]
    ys = (np.arange(H) / sy).astype(int); xs = (np.arange(W) / sx).astype(int)
    mv = mv[ys][:, xs]
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
def warp(s):
    x = np.clip(xx + s * mv[..., 0], 0, W - 1); y = np.clip(yy + s * mv[..., 1], 0, H - 1)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); x1 = np.minimum(x0 + 1, W - 1); y1 = np.minimum(y0 + 1, H - 1)
    fx = x - x0; fy = y - y0
    return (prev[y0, x0] * (1 - fx) * (1 - fy) + prev[y0, x1] * fx * (1 - fy) + prev[y1, x0] * (1 - fx) * fy + prev[y1, x1] * fx * fy)
gy, gx = np.gradient(src)
tex = np.hypot(gx, gy) > 0.02
moving = np.abs(src - prev) > 0.02
m = tex & moving
print(f"{d}: textured+changed px {m.sum()}, |mv| mean there {np.hypot(*mv[m].T).mean() if m.any() else 0:.2f}")
for s in (1, 0, -1):
    e = np.abs(warp(s) - src)
    print(f"  scale {s:+d}: err changed {e[m].mean():.4f}  err all {e.mean():.4f}")
if (src - prev).std() < 1e-4: print("  WARNING: source == prev")
