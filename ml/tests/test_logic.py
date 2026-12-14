# SPDX-License-Identifier: MIT-0
"""Unit tests of the pure logic (CPU, no model weights). Run: python -m unittest discover -s ml/tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import torch
import torch.nn.functional as F

from refrakt_ml import ingest, vkformats  # noqa: E402
from refrakt_ml.align import apply_affine, fit_affine, fit_affine_robust  # noqa: E402
from refrakt_ml.arbitrate import SRC_DA3, SRC_MOGE, SRC_SKY, arbitrate, thin_structures  # noqa: E402
from refrakt_ml.evaluate import metrics, prepare_gt  # noqa: E402
from refrakt_ml.losses import gradient_loss, shift_consistency_loss, ssi_loss  # noqa: E402


def persp_z(h=120, w=160, near=1.0, far=100.0, reversed_z=False, sky=True):
    yy = np.linspace(0, 1, h)[:, None] * np.ones((1, w))
    xx = np.ones((h, 1)) * np.linspace(0, 1, w)[None, :]
    d = 2.0 + 40.0 * yy + 3.0 * xx  # depth 2..45, varies in x and y (enough unique values for is_flat)
    inv = 1.0 / d
    z = (1 / near - inv) / (1 / near - 1 / far)  # standard: near->0, far->1
    if reversed_z:
        z = 1.0 - z
    if sky:
        z[:10] = 0.0 if reversed_z else 1.0
    return z.astype(np.float32), inv.astype(np.float32)


class Ingest(unittest.TestCase):
    def test_reversed_vote_with_sky(self):
        z, _ = persp_z(reversed_z=True)
        self.assertTrue(ingest.vote_reversed_z([z])[0])
        z, _ = persp_z(reversed_z=False)
        self.assertFalse(ingest.vote_reversed_z([z])[0])

    def test_reversed_median_fallback_indoor(self):
        z, _ = persp_z(reversed_z=False, sky=False)  # no far region: old default (True) was wrong
        rev, info = ingest.vote_reversed_z([z])
        self.assertFalse(rev)
        self.assertEqual(info["votes"], 0)
        z, _ = persp_z(reversed_z=True, sky=False)
        self.assertTrue(ingest.vote_reversed_z([z])[0])

    def test_flat_excluded(self):
        self.assertTrue(ingest.is_flat(np.zeros((64, 64), np.float32)))
        z, _ = persp_z()
        self.assertFalse(ingest.is_flat(1 - z))  # standard-Z disparity is narrow but not flat

    def test_z_to_inv(self):
        for rev in (False, True):
            z, inv = persp_z(reversed_z=rev, sky=False)
            got, kind = ingest.z_to_inv(z, rev, near=1.0, far=100.0)
            self.assertEqual(kind, "inv")
            np.testing.assert_allclose(got, inv, rtol=1e-3)
            aff, kind = ingest.z_to_inv(z, rev)
            self.assertEqual(kind, "affine_inv")
            c = np.corrcoef(aff.ravel(), inv.ravel())[0, 1]
            self.assertGreater(c, 0.9999)

    def test_min_draws(self):
        old = [{"depth": {"draws": 1}}, {"depth": {"draws": 2}}]
        self.assertEqual(ingest.effective_min_draws(old, 30)[0], 0)
        new = [{"depth": {"draws": 300}}, {"depth": {"draws": 5}}]
        self.assertEqual(ingest.effective_min_draws(new, 30), (30, None))

    def test_pick_colour(self):
        fr = {"depth": {"w": 4, "h": 4}, "color": {"w": 8, "h": 8, "format": 44},
              "scene": {"w": 4, "h": 4, "format": vkformats.B8G8R8A8_UNORM}}
        self.assertEqual(ingest.pick_colour(fr, "auto")[1], "scene")
        self.assertEqual(ingest.pick_colour(fr, "present")[1], "present")
        fr["scene"]["format"] = vkformats.R16G16B16A16_SFLOAT
        self.assertEqual(ingest.pick_colour(fr, "auto")[1], "present")
        self.assertIsNone(ingest.pick_colour(fr, "scene")[0])

    def test_valid_mask(self):
        z, _ = persp_z()
        v = ingest.valid_mask(z, False)
        self.assertFalse(v[:10].any())
        self.assertTrue(v[20:].all())


class Align(unittest.TestCase):
    def test_affine_exact_and_robust(self):
        p = torch.rand(2, 32, 32)
        t = 3.0 * p + 0.5
        s, b = fit_affine(p, t, torch.ones_like(p))
        torch.testing.assert_close(s, torch.full((2,), 3.0), atol=1e-4, rtol=0)
        t2 = t.clone()
        t2[:, :3] = 100.0  # outliers
        s, b = fit_affine_robust(p, t2, torch.ones_like(p))
        torch.testing.assert_close(apply_affine(p, s, b)[:, 5:], t[:, 5:], atol=1e-3, rtol=0)


class Losses(unittest.TestCase):
    def test_ssi_invariance(self):
        t = torch.rand(2, 28, 28) + 0.1
        w = torch.ones_like(t)
        l, res, ok = ssi_loss(5 * t - 2, t, w)
        self.assertLess(l.item(), 1e-4)
        self.assertLess(gradient_loss(res, w).item(), 1e-3)
        l2, _, _ = ssi_loss(torch.rand(2, 28, 28), t, w)
        self.assertGreater(l2.item(), 0.1)

    def test_shift_consistency(self):
        a = torch.rand(1, 40, 40)
        b = torch.zeros_like(a)
        b[0, :37, :35] = a[0, 3:, 5:]
        l = shift_consistency_loss(a, 2 * b + 1, torch.tensor([5]), torch.tensor([3]))
        self.assertLess(l.item(), 1e-4)


class Arbitration(unittest.TestCase):
    def test_fence_goes_to_da3(self):
        H, W = 96, 96
        rgb = torch.full((3, H, W), 0.5)
        moge = torch.full((H, W), 0.1)  # far wall, smooth
        da3 = moge.clone()
        for x in range(10, 90, 8):  # thin near posts (2 px wide) only DA3 sees
            da3[:, x:x + 2] = 0.5
            rgb[:, :, x:x + 2] = 0.1
        self.assertTrue(thin_structures(da3)[:, 11].all())
        label, w, src = arbitrate(rgb, moge, torch.ones(H, W, dtype=torch.bool), da3)
        self.assertEqual(int(src[48, 11]), SRC_DA3)
        self.assertAlmostEqual(float(label[48, 11]), 0.5, places=4)

    def test_agree_is_moge_and_sky(self):
        H, W = 64, 64
        rgb = torch.rand(3, H, W)
        moge = torch.linspace(0.1, 1.0, H)[:, None].repeat(1, W)
        mask = torch.ones(H, W, dtype=torch.bool)
        mask[:8] = False
        da3 = moge * 1.02
        da3[:8] = 0.0
        label, w, src = arbitrate(rgb, moge, mask, da3)
        self.assertEqual(int(src[40, 30]), SRC_MOGE)
        self.assertEqual(float(w[40, 30]), 1.0)
        self.assertEqual(int(src[2, 30]), SRC_SKY)
        self.assertEqual(float(label[2, 30]), 0.0)


class Eval(unittest.TestCase):
    def test_perfect_prediction(self):
        inv = torch.rand(54, 96) * 0.01 + 0.002
        valid = torch.ones_like(inv, dtype=torch.bool)
        m = metrics(inv * 7 + 0.0, prepare_gt(inv, valid))
        self.assertLess(m["absrel"], 1e-4)
        self.assertGreater(m["d1"], 0.999)


class Lora(unittest.TestCase):
    def test_zero_init_and_merge(self):
        from refrakt_ml.moge_lora import LoRALinear, merge_lora, si_log_loss
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Linear(8, 6))
        x = torch.randn(4, 8)
        y0 = net(x)
        net[0] = LoRALinear(net[0], r=4, alpha=8.0)
        self.assertTrue(torch.allclose(net(x), y0))  # B = 0: starts as the base model
        with torch.no_grad():
            net[0].B.normal_()
        y1 = net(x)
        self.assertFalse(torch.allclose(y1, y0))
        merge_lora(net)
        self.assertIsInstance(net[0], torch.nn.Linear)
        self.assertTrue(torch.allclose(net(x), y1, atol=1e-5))
        inv = torch.rand(1, 16, 16) * 0.5 + 0.1
        self.assertLess(float(si_log_loss(3.0 / inv, inv, torch.ones_like(inv))), 1e-5)  # scale-invariant


class TestPostEffectRule(unittest.TestCase):
    def test_shares_never_negative(self):
        from refrakt_ml.multidata import resolve_shares
        c = {"cp2077": 5000, "ggst": 3000, "gmod-anime": 15400, "gmod-anime/hero": 3745, "palworld": 4000, "tf2": 6000}
        t = {"gmod": "ramp", "cp2077": "0.3", "palworld": "0.4", "tf2": "0.3", "ggst": "0.2!", "hero": "0.3!", "void": "0.1!"}
        r = resolve_shares(t, c)
        self.assertTrue(all(v >= 0 for v in r.values()))
        self.assertAlmostEqual(sum(r.values()), 1.0, places=6)
        self.assertNotIn("void", r)  # fixed share of a group without frames takes nothing

    def test_separation_glued_vs_clean(self):
        H, W = 120, 160
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        wall = 0.05 + 0.9 * (yy / H) ** 3 + 0.0002 * xx
        fg = ((yy - 60) ** 2 / 35 ** 2 + (xx - 80) ** 2 / 25 ** 2) < 1
        inv = torch.where(fg, torch.tensor(0.5), wall)
        g = prepare_gt(inv, torch.ones(H, W, dtype=torch.bool))
        clean = metrics(inv, g)
        glued = metrics(torch.where(fg, wall + 0.3 * (0.5 - wall), inv), prepare_gt(inv, torch.ones(H, W, dtype=torch.bool)))
        self.assertGreater(clean["sep"], 0.95)
        noisy = metrics(torch.where(fg, inv + 0.01 * torch.randn(H, W, generator=torch.Generator().manual_seed(0)), inv),
                        prepare_gt(inv, torch.ones(H, W, dtype=torch.bool)))
        self.assertGreater(noisy["inoise"], 5 * clean["inoise"])
        self.assertLess(glued["sep_global"], 0.2)  # the global fit keeps the glued case at ~0; the local fit gives
        self.assertLess(glued["sep"], 0.6)         # it partial credit (it re-scales a weak step of the right sign)

    def test_share_key_split_across_groups(self):
        from refrakt_ml.multidata import balanced_weights
        recs = ([{"_grp": "synth-studio/void", "id": str(i)} for i in range(1000)]
                + [{"_grp": "synth-maps/void", "id": str(i)} for i in range(3000)]
                + [{"_grp": "cp2077", "id": str(i)} for i in range(2000)])
        _, s = balanced_weights(recs, game_key="_grp", targets={"void": 0.25, "cp2077": 0.75}, full_at=300)
        self.assertAlmostEqual(s["synth-studio/void"] + s["synth-maps/void"], 0.25, places=2)
        self.assertAlmostEqual(s["cp2077"], 0.75, places=2)

    def test_halo_loss(self):
        """Anti-AO-halo loss: 0 for a perfect prediction, > 0 for the AO agent's dip case, scale/shift-invariant."""
        from scipy.ndimage import distance_transform_edt
        from refrakt_ml.losses import halo_band, halo_loss
        H, W = 200, 260
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        fg = ((yy - 100) ** 2 / 50 ** 2 + (xx - 130) ** 2 / 30 ** 2) < 1
        tgt = torch.where(fg, torch.tensor(0.87), 0.228 + 0.0002 * xx)[None]  # character before a wall
        d = torch.from_numpy(distance_transform_edt(~fg.numpy())).float()
        dip = torch.where(fg, tgt[0], tgt[0] - 0.063 * torch.clamp(1 - (d - 3) / 27, 0, 1))[None]
        w = torch.ones_like(tgt)
        band = halo_band(tgt, w)
        self.assertGreater(band.sum().item(), 1000)
        self.assertEqual(band[0][fg].sum().item(), 0)  # background side only
        _, r0, _ = ssi_loss(tgt, tgt, w)
        self.assertLess(halo_loss(r0, tgt, w).item(), 1e-6)
        for p in (dip, 3 * dip + 1):
            _, r1, _ = ssi_loss(p, tgt, w)
            self.assertGreater(halo_loss(r1, tgt, w).item(), 0.01)

    def test_cache_pack_roundtrip(self):
        import io
        from refrakt_ml.multidata import cache_pack, cache_unpack
        g = torch.Generator().manual_seed(0)
        c = {"rgb": torch.randint(0, 255, (3, 9, 13), generator=g).byte(), "target": torch.rand(9, 13, generator=g),
             "weight": (torch.rand(9, 13, generator=g) > 0.3).half(), "teacher": torch.zeros(9, 13).half(),
             "dmask": torch.zeros(9, 13).byte(), "gt16": torch.tensor(1, dtype=torch.uint8)}
        for w in (c["weight"], torch.rand(9, 13, generator=g).half()):  # 0/1 weight bit-packed, fractional kept
            c["weight"] = w
            buf = io.BytesIO()
            np.savez(buf, **cache_pack(c))
            buf.seek(0)
            d = cache_unpack(np.load(buf))
            for k in c:
                self.assertTrue(torch.equal(c[k], d[k]), k)

    def test_edge_dip(self):
        """AO halo: background sinking right outside a silhouette is caught, affine-invariant; clean scores 0."""
        from scipy.ndimage import distance_transform_edt
        H, W = 200, 260
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        fg = ((yy - 100) ** 2 / 50 ** 2 + (xx - 130) ** 2 / 30 ** 2) < 1
        inv = torch.where(fg, torch.tensor(0.87), torch.tensor(0.228))  # the AO-halo frame's levels
        d = torch.from_numpy(distance_transform_edt(~fg.numpy())).float()
        halo = torch.where(fg, inv, 0.228 - 0.063 * torch.clamp(1 - (d - 3) / 27, 0, 1))
        V = torch.ones(H, W, dtype=torch.bool)
        self.assertEqual(metrics(inv, prepare_gt(inv, V))["edge_dip"], 0.0)
        a, b = metrics(halo, prepare_gt(inv, V))["edge_dip"], metrics(3 * halo + 1, prepare_gt(inv, V))["edge_dip"]
        self.assertGreater(a, 0.03)
        self.assertAlmostEqual(a, b, places=4)

    def test_separation_local_fit(self):
        """Local fit: a far-range offset (raised far floor) no longer hides correct steps; blur still fails both."""
        H, W = 120, 160
        yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        inv = torch.where(yy > 80, 0.1 + 0.4 * (yy - 80) / 40.0, torch.tensor(0.002))  # near floor, far wall
        inv = torch.where((xx > 60) & (xx < 90) & (yy <= 80), torch.tensor(0.03), inv)  # pillar before the wall
        V = torch.ones(H, W, dtype=torch.bool)
        floor = metrics(torch.where(inv < 0.01, torch.tensor(0.02), inv), prepare_gt(inv, V))
        self.assertGreater(floor["sep"], 0.9)
        self.assertGreater(floor["sep"], floor["sep_global"] + 0.05)
        blur = metrics(F.avg_pool2d(inv[None, None], 15, 1, 7)[0, 0], prepare_gt(inv, V))  # no offset: same verdict
        self.assertAlmostEqual(blur["sep"], blur["sep_global"], delta=0.05)
        self.assertGreater(blur["bleed"], 0.2)

    def test_compare_and_guard(self):
        from refrakt_ml.postscore import compare

        def res(acc, d1):
            s = {"absrel": {"median": 1 - acc}, "d1": {"median": d1}}
            return {"sets": {"cp2077": s}}
        ref = res(0.80, 0.80)
        better = compare(res(0.79, 0.80), {"sep": 0.6, "inoise": 0.05}, ref, {"sep": 0.5, "inoise": 0.08})
        self.assertTrue(better["ok"])
        worse_acc = compare(res(0.75, 0.80), {"sep": 0.6, "inoise": 0.05}, ref, {"sep": 0.5, "inoise": 0.08})
        self.assertFalse(worse_acc["guard_ok"])  # accuracy guard: > 2 points drop
        regress = compare(res(0.80, 0.80), {"sep": 0.9, "inoise": 0.09}, ref, {"sep": 0.5, "inoise": 0.08})
        self.assertFalse(regress["primary_ok"])  # inoise 12 % worse: no regression allowed even when the sum wins
        glued = compare(res(0.80, 0.80), {"sep": 0.6, "inoise": 0.05, "sep_global": 0.40}, ref,
                        {"sep": 0.5, "inoise": 0.08, "sep_global": 0.45})
        self.assertFalse(glued["guard_ok"])  # local sep better, global sep 11 % worse: hard guard
        self.assertFalse(glued["ok"])


if __name__ == "__main__":
    unittest.main()
