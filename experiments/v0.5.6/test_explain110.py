"""Diagnostics contracts. No weights or simulator required."""
import importlib.util
import unittest

import explain110 as ex


class Rollup(unittest.TestCase):
    def test_counts_and_rms(self):
        def row(i, n, v):
            a = dict(n=n, mm=v, latent_rms=v)
            z = dict(n=0, mm=None, latent_rms=None)
            return dict(root=i, action=dict(all=a, same=z, cross=z, tail=a), relation=None)
        rows = [row(0, 1, 3.), row(1, 3, 1.)]
        out = ex.aggregate(rows)
        self.assertEqual(out["action"]["all"]["mm"], 1.5)
        self.assertAlmostEqual(out["action"]["all"]["latent_rms"], 3.**.5)
        self.assertIsNone(out["action"]["cross"]["mm"])
        with self.assertRaises(ValueError):
            ex.aggregate(rows+rows)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch CPU required")
class Timing(unittest.TestCase):
    def test_change_on_other_arm_and_exact_endpoint(self):
        import torch
        ids = torch.zeros(1, 8, 2, dtype=torch.long)
        ids[0, :, 1] = torch.arange(1, 9)
        ids[0, 3, 0] = 55
        p = ex.partition(ids, (ids > 0).long())
        # Packet 3 is the endpoint of t=0, not part of its three commands.
        self.assertEqual(p["same"].nonzero()[:, 1].tolist(), [0, 4])
        self.assertEqual(p["cross"].nonzero()[:, 1].tolist(), [1, 2, 3])
        self.assertEqual(p["tail"].nonzero()[:, 1].tolist(), [5, 6, 7])

    def test_shifted_five_step_labels_and_missing_teach(self):
        import torch
        d = dict(ids=torch.ones(1, 8, 2), teach=torch.ones(1, 8, 2),
                 object_valid=torch.ones(1, 8, 2, 2),
                 object_hold=torch.zeros(1, 8, 2, 2),
                 object_future=torch.zeros(1, 8, 2, 2, 6))
        d["object_future"][0, :, 1, 0, 0] = torch.arange(8)
        d["object_hold"][0, 2, 1, 0] = 1.
        d["teach"][0, 2, 0] = 0.
        d["object_valid"][0, 2, 0, 0] = 0.
        xyz, hold, masks = ex._labels(d, torch.ones(1, 8, dtype=torch.bool))
        self.assertEqual(xyz[0, :, 1, 0].tolist(), [2, 3, 4, 5, 6])
        self.assertTrue(hold[0, 0, 1])
        self.assertEqual(int(masks["all"].sum()), 9)
        self.assertEqual(int(masks["taught"].sum()), 4)
        self.assertEqual(int(masks["other"].sum()), 5)

    def test_joint_idle_at_end_is_scored_once(self):
        import torch
        ids=torch.ones(1,114,2,dtype=torch.long)
        ids[:,110:]=0
        q=ex.partition(ids,ids)
        self.assertEqual([int(q[k].sum()) for k in ("all","same","cross","idle","tail")],
                         [114,108,2,1,3])

    def test_endpoint_and_confusion_denominators(self):
        import torch
        a = torch.zeros(2, 5, 2)
        a[0, -1, 0] = 10.
        measured = ex._actions(torch.tensor([True, False]), a, 2*a,
                               a[:, -1], torch.ones(2, 192))
        self.assertEqual(measured["n"], 1)
        self.assertEqual(measured["delta_mm"], 1.)
        self.assertEqual(measured["move_mm"], 5.)
        d = ex._relations(torch.ones(4, dtype=torch.bool), torch.ones(4, 2),
                          torch.tensor([True, False, True, False]),
                          torch.tensor([True, True, False, False]))
        self.assertEqual([d[k] for k in ("n", "tp", "fp", "fn", "tn")], [4, 1, 1, 1, 1])
