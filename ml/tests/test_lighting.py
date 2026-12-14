# SPDX-License-Identifier: MIT-0
"""Studio lighting styles (refrakt_ml.synth.lighting) and post looks (refrakt_ml.synth.looks): pure logic."""
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402

try:
    import cv2  # noqa: F401
    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False

LEGACY = {"shading": 1, "L": (0, 1, 0), "light_col": (1, 1, 1), "amb_col": (.3, .3, .3), "shadow_col": (.5, .5, .5),
          "toon_edge": 0.0, "toon_soft": 0.02, "rim": 0.0}


def pts():
    g = np.random.default_rng(0)
    return np.concatenate([g.uniform((-0.3, 0, -0.2), (0.3, 1.7, 0.2), (500, 3)),
                           g.uniform((0.5, 0, -0.2), (1.1, 1.6, 0.2), (500, 3))])


class Styles(unittest.TestCase):
    def test_every_style(self):
        from refrakt_ml.synth.lighting import STYLE_W, style_light
        p = pts()
        for i, sty in enumerate(STYLE_W):
            for k in range(5):
                light, summ = style_light(random.Random(i * 10 + k), (0.5, 1.5, 3.0), (0.4, 1.0, 0.0), p, LEGACY,
                                          style=sty)
                self.assertEqual(summ["style"], sty)
                if sty == "classic":
                    self.assertEqual(light["mode"], 0)
                    continue
                self.assertEqual(light["mode"], 1)
                self.assertTrue(1 <= len(light["lights"]) <= 4)
                for l in light["lights"]:
                    if l["type"] == "dir":
                        self.assertAlmostEqual(float(np.linalg.norm(l["dir"])), 1.0, places=5)
                    self.assertTrue(np.all(np.asarray(l["col"]) >= 0))
                sh = light.get("shadow")
                if sh:  # every caster point lands inside the shadow map, in front of the light
                    h = np.concatenate([p, np.ones((len(p), 1))], 1) @ np.asarray(sh["SVP"]).T
                    self.assertTrue((h[:, 3] > 0).all())
                    ndc = h[:, :3] / h[:, 3:]
                    self.assertTrue((np.abs(ndc[:, :2]) <= 1.0001).all(), sty)
                    self.assertTrue(((ndc[:, 2] > -1) & (ndc[:, 2] < 1)).all(), sty)

    def test_distribution_and_own_stream(self):
        from refrakt_ml.synth.lighting import STYLE_W, style_light
        r = random.Random(1)
        n = 1500
        p = pts()
        got = {}
        for _ in range(n):
            s = style_light(r, (0, 1.5, 3), (0, 1, 0), p, LEGACY)[1]["style"]
            got[s] = got.get(s, 0) + 1
        self.assertEqual(set(got), set(STYLE_W))
        for s, w in STYLE_W.items():  # within 4 sigma of the configured share
            self.assertLess(abs(got[s] / n - w), 4 * (w * (1 - w) / n) ** 0.5 + 1e-3, s)


@unittest.skipUnless(HAVE_CV2, "opencv missing")
class Looks(unittest.TestCase):
    def test_deterministic_mild(self):
        from refrakt_ml.synth.looks import apply_looks, look_params
        g = np.random.default_rng(0)
        img = (g.random((72, 128, 3)) * 255).astype(np.uint8)
        img[20:50, 30:90] = (200, 120, 60)
        r = random.Random(3)
        for _ in range(40):
            p = look_params(r)
            a, b = apply_looks(p, img), apply_looks(p, img)
            self.assertEqual(a.shape, img.shape)
            self.assertEqual(a.dtype, np.uint8)
            self.assertTrue(np.array_equal(a, b))
            # mild: the flat block keeps its colour within a broad margin (no channel swaps / inversions)
            d = np.abs(a[30:40, 50:70].astype(int).mean((0, 1)) - (200, 120, 60))
            self.assertLess(d.max(), 90, p)

    def test_every_look(self):
        from refrakt_ml.synth.looks import apply_looks
        img = np.full((40, 64, 3), 128, np.uint8)
        img[:, 32:] = 240
        full = {"grade": {"exposure": 0.1, "temp": 0.3, "tint": -0.2, "contrast": 1.1, "sat": 1.2, "vib": 0.2,
                          "lift": 0.02, "gain": 1.0, "gamma": 1.05},
                "tone": {"shadow_hue": 0.6, "high_hue": 0.1, "amount": 0.08, "balance": 0.0},
                "bloom": {"thr": 0.7, "k": 0.4, "sigma": 0.01}, "ca": {"px": 2.0, "power": 1.5},
                "sharpen": {"amount": 0.5, "halo": 0.1},
                "vignette": {"strength": 0.4, "start": 0.5, "soft": 0.4, "aspect": 0.5},
                "grain": {"amount": 0.3, "size": 1.5, "colour": 0.3, "mid": 0.5}, "jpeg": 50, "seed": 7}
        out = apply_looks(full, img)
        self.assertEqual(out.shape, img.shape)
        self.assertTrue(np.array_equal(apply_looks({}, img), img))
        self.assertLess(out[0, 0].mean(), out[20, 32 + 10].mean() + 1)  # vignette corner darker than centre


@unittest.skipUnless(HAVE_CV2, "opencv missing")
class PairWriter(unittest.TestCase):
    def test_pair_shares_labels(self):
        from refrakt_ml.synth.studio import write_frame
        with tempfile.TemporaryDirectory() as d:
            lit, flat = os.path.join(d, "lit"), os.path.join(d, "flat")
            os.makedirs(lit)
            os.makedirs(flat)
            rgb = np.zeros((16, 32, 3), np.uint8)
            z = np.full((16, 32), 2.0, np.float32)
            iid = np.zeros((16, 32), np.uint8)
            iid[4:10, 4:10] = 1
            write_frame((lit, "f0", rgb + 50, z, iid, None, {"seed": 1}, "compact", {"jpeg": 50, "seed": 2},
                         (flat, rgb + 100)))
            for suf in ("_invdepth.npz", "_valid.png", "_mask.png"):
                self.assertTrue(os.path.samefile(os.path.join(lit, "f0" + suf), os.path.join(flat, "f0" + suf)))
            self.assertTrue(os.path.exists(os.path.join(flat, "f0.jpg")))
            a = cv2.imread(os.path.join(lit, "f0.jpg"))
            b = cv2.imread(os.path.join(flat, "f0.jpg"))
            self.assertGreater(abs(int(b.mean()) - int(a.mean())), 30)


if __name__ == "__main__":
    unittest.main()
