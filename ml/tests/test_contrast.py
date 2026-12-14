# SPDX-License-Identifier: MIT-0
"""Silhouette-contrast QC (refrakt_ml.synth.contrast): invisible characters flagged, visible ones kept."""
import json
import os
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


def scene(char, bg, head=None, h=144, w=256):
    """A body ellipse (colour char) on a flat backdrop; optional head of another colour."""
    rgb = np.empty((h, w, 3), np.uint8)
    rgb[:] = bg
    yy, xx = np.mgrid[0:h, 0:w]
    body = ((yy - 90) / 40.0) ** 2 + ((xx - 128) / 22.0) ** 2 < 1
    mask = body.astype(np.uint8)
    rgb[body] = char
    if head is not None:
        hd = ((yy - 40) / 14.0) ** 2 + ((xx - 128) / 12.0) ** 2 < 1
        rgb[hd] = head
        mask[hd] = 1
    return rgb, mask


@unittest.skipUnless(HAVE_CV2, "opencv missing")
class Contrast(unittest.TestCase):
    def test_white_on_white_rejected(self):
        from refrakt_ml.synth.contrast import frame_ok
        ok, low = frame_ok(*scene((250, 250, 250), (245, 245, 245), head=(60, 40, 30)))
        self.assertFalse(ok)
        self.assertGreater(low, 0.6)

    def test_visible_kept(self):
        from refrakt_ml.synth.contrast import frame_ok
        self.assertTrue(frame_ok(*scene((250, 250, 250), (40, 60, 90)))[0])
        # dim but distinct (dark scene): kept
        self.assertTrue(frame_ok(*scene((28, 24, 20), (8, 8, 10)))[0])

    def test_frame_edge_is_not_a_silhouette(self):
        from refrakt_ml.synth.contrast import char_contrast
        rgb = np.full((64, 64, 3), 200, np.uint8)
        mask = np.zeros((64, 64), np.uint8)
        mask[:, 32:] = 1  # character fills the right half: only the vertical edge counts
        rgb[:, 32:] = 30
        s = char_contrast(rgb, mask)[1]
        self.assertLessEqual(s["nb"], 64)
        self.assertEqual(s["low"], 0.0)

    def test_plate_avoids_character_colour(self):
        import random
        from refrakt_ml.synth.assets import plate_image
        from refrakt_ml.synth.contrast import rgb_lab
        avoid = np.array([rgb_lab([0.97, 0.97, 0.97])])
        rng = random.Random(0)
        for _ in range(30):
            img, kind = plate_image(rng, 32, avoid=avoid)
            if kind == "solid":
                self.assertGreater(float(np.linalg.norm(rgb_lab(img[0, 0] / 255.0) - avoid[0])), 20)

    def test_reject_ids_opt_out(self):
        from refrakt_ml.synth import contrast
        with tempfile.TemporaryDirectory() as d:
            old = contrast.CDIR
            contrast.CDIR = d
            try:
                with open(os.path.join(d, "x.reject.json"), "w") as f:
                    json.dump({"reject": {"a": 0.9}}, f)
                self.assertEqual(contrast.reject_ids("x"), {"a"})
                self.assertEqual(contrast.reject_ids("missing"), set())
                os.environ["REFRAKT_CONTRAST_REJECT"] = "0"
                self.assertEqual(contrast.reject_ids("x"), set())
            finally:
                os.environ.pop("REFRAKT_CONTRAST_REJECT", None)
                contrast.CDIR = old


if __name__ == "__main__":
    unittest.main()
