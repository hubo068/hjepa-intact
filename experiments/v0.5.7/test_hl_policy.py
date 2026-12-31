import unittest
from unittest.mock import patch
import numpy as np
import hl_policy as h


class Rules(unittest.TestCase):
    def test_covered_clock(self):
        self.assertEqual(h.START[-1]+h.SPAN, 114)
        self.assertLessEqual(h.START[0]+h.SPAN, h.START[-1])
        home = np.array([-.1, -.1, .07, 0., .8, 0., 4.5]*2)
        rule = h.Rule(home)
        prev = home.copy()
        with patch.object(h, "detect", return_value=np.zeros((3, 2, 3))), patch.object(
                h, "locate", side_effect=lambda hist,c,k: np.array([.225 if k else .09, -.22])):
            for q in range(118):
                seq, row = rule.step(q, None, prev, prev)
                self.assertEqual(row["targets"], [q >= t for t in h.START])
                self.assertEqual(seq.shape, (5,14))
                self.assertTrue(np.isfinite(seq).all())
                prev = seq[-1]
            np.testing.assert_allclose(prev, home, atol=1e-7)

    def test_missing_rgb(self):
        rule = h.Rule(np.zeros(14))
        for q in range(5):
            packet, log = rule.step(q, np.zeros((72,128,3),np.uint8), np.zeros(14), np.zeros(14))
        self.assertFalse(any(log["targets"]))
        self.assertFalse(packet.any())
        with self.assertRaises(AssertionError):
            rule.step(7,None,None,None)

    def test_workspace(self):
        self.assertIsNone(h.locate([np.ones((3,2,3))]*3,0,0))
        self.assertIsNone(h.locate([np.zeros((3,2,3))]*3,1,1))
