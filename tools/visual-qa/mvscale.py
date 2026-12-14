# SPDX-License-Identifier: MIT-0
# Panning dumps: compare the motion provider's median vector with the best global shift prev->source.
import sys, numpy as np
from PIL import Image
for d in sys.argv[1:]:
    s = np.asarray(Image.open(d + '/source.png').convert('L'), np.float32) / 255
    p = np.asarray(Image.open(d + '/prev.png').convert('L'), np.float32) / 255
    mv = np.load(d + '/motion.npy').astype(np.float32)
    H, W = s.shape
    y0, y1, x0, x1 = H // 5, H * 4 // 5, W // 6, W * 5 // 6
    best = min((np.abs(p[y0 + dy:y1 + dy, x0 + dx:x1 + dx] - s[y0:y1, x0:x1]).mean(), dx, dy)
               for dx in range(-30, 31) for dy in range(-4, 5))
    sy, sx = mv.shape[0] / H, mv.shape[1] / W
    reg = mv[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)]
    print(f"{d.split('/')[-1]}: best shift dx={best[1]} dy={best[2]} (err {best[0]:.4f}); "
          f"median mv ({np.median(reg[..., 0]):.2f}, {np.median(reg[..., 1]):.2f})")
