# SPDX-License-Identifier: MIT-0
"""Temporal-consistency regulariser (losses.flow_consistency_loss) and the clip pair loader (refrakt_ml.clips)."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from refrakt_ml.losses import flow_consistency_loss, warp_prev  # noqa: E402


def scene(H=48, W=64):
    """Smooth inverse depth with a box in front (a step edge)."""
    y, x = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij")
    d = 0.3 + 0.2 * x + 0.1 * y
    d[12:30, 20:40] = 1.0
    return d


class FlowConsistency(unittest.TestCase):
    def setUp(self):
        H, W, self.dx = 48, 64, 3
        cur = scene(H, W)
        prev = torch.zeros_like(cur)  # camera panned: prev(x + dx) = cur(x)  <=>  flow cur -> prev = +dx
        prev[:, self.dx:] = cur[:, : W - self.dx]
        self.cur, self.prev = cur[None], prev[None]
        self.flow = torch.zeros(1, 2, H, W)
        self.flow[:, 0] = self.dx
        self.mask = torch.ones(1, H, W)

    def test_warp_exact(self):
        wp, inb = warp_prev(self.prev, self.flow)
        self.assertTrue(torch.allclose(wp[inb], self.cur[inb], atol=1e-5))
        self.assertFalse(bool(inb[0, :, -1].any()))  # p + flow leaves the frame on the right edge

    def test_consistent_is_zero(self):
        self.assertLess(float(flow_consistency_loss(self.cur, self.prev, self.flow, self.mask)), 1e-4)

    def test_scale_shift_invariant(self):  # a global affine change between frames is not wobble
        l = flow_consistency_loss(self.cur, 2.5 * self.prev + 0.7, self.flow, self.mask)
        self.assertLess(float(l), 1e-4)

    def test_wobble_penalised_and_grows(self):
        g = torch.Generator().manual_seed(0)
        n = torch.randn(self.prev.shape, generator=g)
        small = flow_consistency_loss(self.cur, self.prev + 0.01 * n, self.flow, self.mask)
        big = flow_consistency_loss(self.cur, self.prev + 0.05 * n, self.flow, self.mask)
        self.assertGreater(float(small), 1e-3)
        self.assertGreater(float(big), 2 * float(small))

    def test_wrong_motion_penalised(self):  # zero motion on a panning camera: edges disagree
        l = flow_consistency_loss(self.cur, self.prev, torch.zeros_like(self.flow), self.mask)
        self.assertGreater(float(l), 0.05)

    def test_masked_pixels_ignored(self):
        bad = self.prev.clone()
        bad[:, :, :10] = 5.0  # garbage where the mask (occlusion) says ignore; flow maps cur x<7 there
        m = self.mask.clone()
        m[:, :, :10] = 0
        self.assertLess(float(flow_consistency_loss(self.cur, bad, self.flow, m)), 1e-4)

    def test_gradient_both_frames(self):
        c = self.cur.clone().requires_grad_(True)
        p = (self.prev + 0.02 * torch.randn(self.prev.shape, generator=torch.Generator().manual_seed(1))).requires_grad_(True)
        flow_consistency_loss(c, p, self.flow, self.mask).backward()
        self.assertGreater(float(c.grad.abs().sum()), 0)
        self.assertGreater(float(p.grad.abs().sum()), 0)

    def test_too_few_pixels_is_zero(self):
        self.assertEqual(float(flow_consistency_loss(self.cur, self.prev, self.flow, torch.zeros_like(self.mask))), 0.0)


class ClipRecords(unittest.TestCase):
    def test_filters_and_flow_rescale(self):
        from PIL import Image
        from refrakt_ml import clips
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "clipset"))
            root = os.path.join(d, "clipset")
            rows = [{"id": "a-f1", "game": "gmod", "map": "m1", "split": "train"},
                    {"id": "a-f2", "game": "gmod", "map": "m1", "split": "test"},
                    {"id": "a-f3", "game": "gmod", "map": "m1", "split": "train", "suspect": True},
                    {"id": "a-f4", "game": "gmod", "map": "wob", "split": "train"}]
            open(os.path.join(root, "meta.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in rows))
            for r in rows:
                st = os.path.join(root, r["id"])
                Image.fromarray(np.zeros((20, 40, 3), np.uint8)).save(st + ".png")
                Image.fromarray(np.zeros((20, 40, 3), np.uint8)).save(st + "_prev.png")
                Image.fromarray(np.full((20, 40), 255, np.uint8)).save(st + "_valid.png")
                np.save(st + "_flow.npy", np.full((20, 40, 2), 4.0, np.float32))
            old = clips.wobble_scenes
            clips.wobble_scenes = lambda datasets: {("gmod", "wob")}
            try:
                recs, notes = clips.clip_records(d, ["clipset"])
            finally:
                clips.wobble_scenes = old
            self.assertEqual([r["id"] for r in recs], ["a-f1"])
            self.assertIn("test 1, suspect 1, wobble-metric scene 1", notes[0])
            cur, prev, fl, m = clips.load_pair(recs[0], 10, 20)  # half resolution: motion halves too
            self.assertEqual(tuple(cur.shape), (3, 10, 20))
            self.assertTrue(torch.allclose(fl, torch.full_like(fl, 2.0)))
            self.assertEqual(float(m.min()), 1.0)

    def test_screen_fixed_overlay_detected(self):  # a HUD box stays put while the scene pans under it
        from refrakt_ml.clips import screen_fixed
        g = torch.Generator().manual_seed(0)
        H, W, dx = 64, 96, 4
        world = torch.rand(3, H, W + dx, generator=g)
        cur, prev = world[:, :, :W].clone(), world[:, :, dx:].clone()  # prev(x - dx) = cur(x): flow = -dx
        hud = torch.rand(3, 16, 24, generator=g)
        cur[:, 40:56, 8:32] = hud
        prev[:, 40:56, 8:32] = hud
        flow = torch.zeros(2, H, W)
        flow[0] = -dx
        m = screen_fixed(cur, prev, flow)
        self.assertTrue(bool(m[44:52, 12:28].all()))  # the HUD box (inner part) is masked
        self.assertFalse(bool(m[:28].any()) or bool(m[:, 48:].any()))  # the moving scene away from it is not

    def test_fixed_hud_mask_applied(self):  # palworld-flow frames take the palworld HUD mask
        from PIL import Image
        from refrakt_ml import clips
        with tempfile.TemporaryDirectory() as d:
            root = os.path.join(d, "palworld-flow")
            os.makedirs(root)
            st = os.path.join(root, "p-1")
            Image.fromarray(np.zeros((20, 40, 3), np.uint8)).save(st + ".png")
            Image.fromarray(np.zeros((20, 40, 3), np.uint8)).save(st + "_prev.png")
            Image.fromarray(np.full((20, 40), 255, np.uint8)).save(st + "_valid.png")
            np.save(st + "_flow.npy", np.zeros((20, 40, 2), np.float32))
            hud = np.zeros((20, 40), bool)
            hud[:5, :10] = True
            seen = []
            old = clips.fixed_hud
            clips.fixed_hud = lambda root_, H, W: seen.append(os.path.basename(root_)) or hud
            try:
                _, _, _, m = clips.load_pair({"id": "p-1", "_root": root}, 20, 40)
            finally:
                clips.fixed_hud = old
            self.assertEqual(seen, ["palworld-flow"])
            self.assertEqual(float(m[:5, :10].max()), 0.0)
            self.assertEqual(float(m[5:, 10:].min()), 1.0)
        self.assertIsNone(clips.fixed_hud("/nowhere/gmod-clips", 10, 10))

    def test_wobble_scenes_cover_metric_frames(self):  # real data: the gmod wobble frame's map is excluded
        from refrakt_ml.clips import wobble_scenes
        base = os.path.expanduser("~/.cache/refrakt/datasets")
        if not os.path.exists(os.path.join(base, "gmod-anime")):
            self.skipTest("no datasets")
        self.assertIn(("gmod", "gm_atomic"), wobble_scenes(base))


if __name__ == "__main__":
    unittest.main()
