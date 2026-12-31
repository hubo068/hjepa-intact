"""Input isolation and single-slot tests for the non-neural revisions."""
from unittest.mock import patch
import unittest
import numpy as np
import hl_b
import hl_c
import hl_policy


class RowCheck(unittest.TestCase):
    def test_crop(self):
        image = np.ones((100,200,3),np.uint8)
        original = np.zeros((3,2,3))
        original[0,1], original[2,1] = [.72,.37,.9], [.5,.37,.91]
        second = original.copy()
        second[1,1] = [.28,.38,.88]
        with patch.object(hl_b,"detect",side_effect=[original.copy(),second]) as detect:
            np.testing.assert_equal(hl_b.row_evidence(image),second)
            self.assertFalse(detect.call_args.args[0][50:].any())
            self.assertTrue(image.all())
        second[1,1] = [.51,.37,.9]
        with patch.object(hl_b,"detect",side_effect=[original.copy(),second]):
            np.testing.assert_equal(hl_b.row_evidence(image),original)

    def test_no_invented_target(self):
        a = hl_b.Rule(np.zeros(14))
        for q in range(5):
            cmd, row = a.step(q,np.zeros((100,200,3),np.uint8),np.zeros(14),np.zeros(14))
        self.assertFalse(cmd.any() or any(row["targets"]))


class Recheck(unittest.TestCase):
    def test_avoid_adjacent_block(self):
        rule = hl_c.Rule(np.zeros(14))
        pick = np.array([.13, -.33])
        paper = np.array([.24, .03])
        rule.initial[1] = (pick, paper)
        with patch.object(hl_c, "locate", side_effect=[None, pick+[.01,-.04]]):
            self.assertEqual(rule.tune(0,pick,paper)[2:4], (55,-90))
        with patch.object(hl_c, "locate", side_effect=[None, pick+[.01,-.18]]):
            self.assertEqual(rule.tune(0,pick,paper)[2:4], hl_policy.angles(pick,0))

    def test_retreat_only_with_active_neighbor(self):
        r = hl_c.Rule(np.zeros(14))
        def change(c, u):
            return r.adjust(c, u, None, None, np.zeros((5,7)))
        self.assertFalse(change(0, 44).any())
        r.plans[1] = np.ones(1)
        for c,u in ((0,38), (0,49), (1,44), (2,44)):
            self.assertFalse(change(c,u).any())
        retreat = np.concatenate([change(0,u) for u in range(39,49)])
        self.assertAlmostEqual(retreat[:,2].max(), .115)
        self.assertFalse(retreat[-1].any())
        self.assertFalse(np.delete(retreat,2,axis=1).any())

    def test_agreement_and_bounds(self):
        start = np.array([.1, -.3])
        target = np.array([.1, -.35])
        for a, b in ((start, start), (None, target), (target, None),
                     (start, target), (target-.1, target-.1)):
            self.assertIsNone(hl_c.displaced(start, a, b))
        np.testing.assert_allclose(hl_c.displaced(start, target, target+.002), target+.001)

    def test_correct_one_arm_without_delaying(self):
        home = np.array([-.1, -.1, .07, 0., .8, 0., 4.5]*2)
        prev = home.copy()
        r = hl_c.Rule(home)
        old = np.array([.10, -.40])
        new = np.array([.10, -.32])
        paper = np.array([.24, -.25])
        def initial(frames, c, k):
            return paper if k else old
        rechecks = []
        with patch.object(hl_policy, "locate", side_effect=initial), patch.object(
                hl_c, "locate", return_value=new):
            for q in range(118):
                cmd, row = r.step(q, np.zeros((72,128,3),np.uint8), prev, prev)
                if "recheck" in row:
                    i = row["recheck"]["color"]
                    self.assertEqual(q, hl_policy.START[i]+3)
                    rechecks.append(i)
                    arm = hl_policy.ARM[i]
                    part = slice(7*arm,7*arm+7)
                    desired = r.plan(arm, new, paper, prev[part], home[part])
                    np.testing.assert_allclose(r.plans[i][6,-1], desired[6,-1], atol=1e-7)
                    np.testing.assert_allclose(cmd[:,part], r.plans[i][3])
                prev = cmd[-1]
        self.assertEqual(rechecks, [0, 1, 2])
        np.testing.assert_allclose(prev, home, atol=1e-7)
