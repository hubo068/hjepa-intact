"""Offline checks for the PushT pilot. No upstream weights or data required."""
import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import pushfit90 as pf


class TestPushFit(unittest.TestCase):
    def test_split_and_fixed_draw(self):
        episodes = np.repeat([11, 18, 26], [15, 10, 3])
        ids = np.arange(len(episodes))
        draw, picks = pf.schedule(ids[:15], ids[15:], episodes)
        self.assertEqual(draw.shape, (128, 8))
        np.testing.assert_array_equal(np.sort(draw.ravel()[:15]), ids[:15])
        np.testing.assert_array_equal(pf.schedule(ids[:15], ids[15:], episodes)[0], draw)
        self.assertEqual(len(picks), 11)
        np.testing.assert_array_equal(picks[[0, 7, 8, -1]], [15, 24, 25, 27])
        with self.assertRaisesRegex(ValueError, "overlapping trajectories"):
            pf.schedule(ids[:14], ids[14:], episodes)
        with self.assertRaisesRegex(ValueError, "duplicated"):
            pf.schedule([1, 1], ids[15:], episodes)

    def test_trajectory_weighting(self):
        ep = np.array([11, 11, 11, 28])
        bad = pf.other_goal(ep)
        self.assertTrue((ep[bad] != ep).all())
        self.assertIsNone(pf.other_goal(ep[:-1]))
        y = np.zeros((4, 5, 10))
        r = dict(episode=ep, start=np.arange(len(ep)), target=y, normal=y.copy(),
                 copy=y.copy(), other_goal=y+1.)
        r["normal"][:3, 1:] = 1.
        r["copy"][-1, 1:] = 2.
        s = pf.score(r)
        self.assertAlmostEqual(s["methods"]["normal"]["mae"], .4)
        self.assertAlmostEqual(s["methods"]["copy"]["mae"], .8)
        self.assertAlmostEqual(s["delta_blocks_2_5"], -.5)
        self.assertEqual(s["per_trajectory_delta"], [1., -2.])
        self.assertEqual((s["better"], s["worse"], s["tied"]), (1, 1, 0))
        self.assertEqual(s, pf.score(r))
        r["normal"][0, 0] = 1.
        with self.assertRaisesRegex(ValueError, "first block"):
            pf.score(r)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pf.score(dict(r, start=np.zeros(len(ep))))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch for tensor probe")
    def test_only_given_goal_and_past_actions_enter_direct(self):
        import torch
        ep = np.array([1, 2])
        x = np.zeros((2, 8, 3, 8, 8), np.uint8)
        x[1, 5] = 255
        a = np.zeros((2, 7, 5, 2), np.float32)
        prev = a.copy()
        def batch(d, ids):
            return dict(episode=ep[ids], step=ids, images=x[ids], actions=a[ids], prev=prev[ids])
        def encode(info):
            img = info["pixels"]
            self.assertEqual(img.shape[-3:], (3, 224, 224))
            self.assertIn(img.shape[1], (1, 2))
            return {"emb":img.mean((-1, -2, -3)).unsqueeze(-1).expand(-1, -1, 192)}
        def direct(model, z, goal, old, mode):
            cmd = old+goal[:, :10]-z[:, :10]
            return cmd[:, None].expand(-1, 5, -1), torch.zeros(len(cmd), 5, 192)
        m = SimpleNamespace(eval=lambda:None, encode=encode)
        with patch.dict(sys.modules, {"pusht90": SimpleNamespace(batch=batch),
                                      "original90": SimpleNamespace(direct90=direct)}):
            def replay():
                return pf.predict(m, {"episode":ep}, np.arange(2), "cpu")
            base = replay()
            x[:, [1, 2, 3, 4, 6, 7]] = 120
            a[:] = 10
            prev[:, 1:] = 10
            changed = replay()
            self.assertFalse(np.array_equal(base["target"], changed["target"]))
            self.assertFalse(np.array_equal(base["normal"], base["other_goal"]))
            for mode in ("normal", "copy", "other_goal"):
                np.testing.assert_array_equal(base[mode], changed[mode])
            prev[:, 0] = 1
            np.testing.assert_allclose(replay()["normal"], base["normal"]+1., atol=1.e-6)
