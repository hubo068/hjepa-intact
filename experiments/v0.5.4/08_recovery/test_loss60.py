"""CPU regression tests for the causal Loss60 replay and image path."""
import json
import unittest

import numpy as np

from loss60 import EMPTY_JAW, Loss60


def tick(model, jaw, height=63., score=.9, gap=8., nearest=3., offset=0.,
         pad=.9, edge=.9, valid=True):
    return model._update(model._last+1, height, jaw, score, gap, nearest, offset,
                         pad, edge, valid)


def grasp(c=1, loaded=True):
    m = Loss60(int(c != 1), c)
    jaw = (EMPTY_JAW[c] or 1.92) + (.0014 if loaded else 0.)
    for u in range(22):
        tick(m, 4.5 if u < 14 else jaw, 9. if u in (14, 15) else 63.)
    return m, jaw


class TestLoss60(unittest.TestCase):
    def test_closed_slip_over_paper(self):
        for c in (1, 2):
            m, _ = grasp(c)
            empty = EMPTY_JAW[c]
            self.assertFalse(tick(m, empty+.0004)["recover"])
            r = tick(m, empty+.0001, score=0., gap=150., offset=45.)
            self.assertEqual(r["label"], "slip")
            self.assertTrue(r["recover"])
            self.assertEqual(r["evidence"]["reason"], "unloaded_after_grip")
            self.assertEqual(r["evidence"]["base_label"], "held")
            json.dumps(r, allow_nan=False)

    def test_empty_is_not_prior_grip(self):
        m, jaw = grasp(2, loaded=False)
        out = tick(m, jaw)
        self.assertEqual(out["label"], "empty")
        self.assertFalse(out["evidence"]["measured_load"])

    def test_lowering_unloads_jaw(self):
        m, _ = grasp()
        for _ in range(3):
            out = tick(m, EMPTY_JAW[1], height=19.)
            self.assertEqual(out["label"], "dip")
            self.assertFalse(out["recover"])
            self.assertIsNone(out["evidence"]["loss_cue"])

    def test_invalid_wrist_and_single_spike(self):
        m, jaw = grasp()
        for value, valid in ((1.9, True), (jaw, True), (1.9, False), (1.9, True)):
            self.assertFalse(tick(m, value, valid=valid)["recover"])

    def test_red_conjunction(self):
        for visible, drift, contraction in ((True, True, True), (True, False, True),
                                             (True, True, False), (False, True, True)):
            m, jaw = grasp(0)
            tick(m, jaw, score=.8 if visible else 0., gap=60., nearest=23.,
                 offset=26. if drift else 0.)
            out = tick(m, jaw-.001 if contraction else jaw, offset=42.)
            self.assertEqual(out["recover"], visible and drift and contraction)
            if out["recover"]:
                self.assertEqual(out["label"], "slip")

    def test_preserve_open_alarm(self):
        m, _ = grasp()
        tick(m, 4.5)
        out = tick(m, 4.5)
        self.assertTrue(out["recover"])
        self.assertEqual(out["label"], out["evidence"]["base_label"])
        self.assertEqual(out["evidence"]["reason"], "open_above_table")

    def test_reset_clock_and_step(self):
        m, _ = grasp()
        with self.assertRaises(ValueError):
            m.step(0, np.zeros(14), [np.zeros((16, 16, 3), np.uint8)]*3)
        fresh = Loss60(0, 1)
        out = fresh.step(0, np.zeros(14), [np.zeros((16, 16, 3), np.uint8)]*3)
        self.assertEqual(out["label"], "unknown")
        self.assertFalse(out["evidence"]["measured_load"])


if __name__ == "__main__":
    unittest.main()
