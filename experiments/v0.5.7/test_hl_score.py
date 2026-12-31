"""Synthetic records only. No simulator, weights, demonstrations or evaluation roots."""
import importlib.util
import json
import unittest

import numpy as np

import hl_score as h


def episode():
    """Three physical transfers with the red move outside the old pickup window."""
    names = [c+"_brick" for c in h.COLORS]+[c+"_paper" for c in h.PAPERS]
    obj = np.zeros((590, 6, 10))
    obj[..., 6] = 1
    arm = np.zeros((590, 14))
    arm[:, [2, 9]] = .3
    arm[:, [6, 13]] = 4.5
    for c, t in enumerate((165, 250, 400)):
        i = 0 if c == 1 else 7
        obj[:, [c, c+3], 1] = .2*c
        obj[:, c+3, 0] = .2
        obj[t:t+40, c, 0] = np.linspace(0., .2, 40)
        obj[t+40:, c, 0] = .2
        obj[t:t+40, c, 2] = .04
        arm[t:t+40, i:i+3] = obj[t:t+40, c, :3] + [-.154, 0, .02]
        arm[t:t+40, i+6] = 2.
    return arm, obj, names, arm[0].copy()


class VerifyHL(unittest.TestCase):
    def test_timing_and_release(self):
        arm, obj, names, home = episode()
        result = h._physical(arm, obj, names, home)
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["event"])
        self.assertEqual(result["intervals"]["red"], [166, 205])
        self.assertEqual(result["movement"]["green"]["close_step"], 401)
        # A single opening breaks the held interval even when the block arrives.
        arm[185, 13] = 4.5
        result = h._physical(arm, obj, names, home)
        self.assertTrue(result["passed"] and result["picked"]["red"])
        self.assertFalse(result["event"])
        arm[-25, 6] = 4.
        self.assertFalse(h._physical(arm, obj, names, home)["passed"])

    def test_withdrawal_and_distinct_transfers(self):
        arm, obj, names, home = episode()
        arm[-10, 0] = .051
        self.assertFalse(h._physical(arm, obj, names, home)["home"])
        arm[-10, 0] = 0
        obj[:, 2] = obj[:, 0]
        obj[:, 5] = obj[:, 3]
        result = h._physical(arm, obj, names, home)
        self.assertEqual(result["overlap_steps"], 40)
        self.assertTrue(result["passed"])
        self.assertFalse(result["event"])

    def test_center_quaternion_and_duration(self):
        block = np.zeros((1, 10))
        block[0, 4] = block[0, 6] = .5
        np.testing.assert_allclose(h._center(block), [[.02, 0., 0.]], atol=1.e-10)
        held = np.zeros(590, bool)
        held[560:] = True
        relative = np.zeros((590, 3))
        gap = np.zeros(590)
        distance = np.linspace(50., 30., 30)
        d = np.r_[np.zeros(560), distance]
        self.assertEqual(h._transfer(held, gap, relative, d)[0], [561, 590])
        held[560] = False
        self.assertIsNone(h._transfer(held, gap, relative, d)[0])

    def test_count_actions_by_step_including_fifth(self):
        req = np.zeros((570, 14))
        sent = req.copy()
        sent[4, [0, 12]] = .01
        sent[11, 6] = .2
        counts = h._coverage(req, sent, sent)
        self.assertEqual((counts["edits"], counts["edit_steps"]), (3, 2))
        self.assertEqual((counts["edit_fifth"], counts["edit_fifth_steps"]), (2, 1))
        self.assertEqual(counts["total"], 7980)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "requires Isaac scoring dependencies")
    def test_native_warmup(self):
        base = np.zeros((20, 10, 3))
        base[..., 2] = .12
        command = np.zeros((20, 10, 14))
        action = np.zeros((20, 10, 16))
        action[:, :, [6, 14]] = 1.
        action[:, :, [2, 10]] = -.12
        np.testing.assert_array_equal(h._native(action, command, base), 0)
        action[19, 9, 15] = .01
        with self.assertRaises(ValueError):
            h._native(action, command, base)

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("scipy", "cv2", "torch")),
                         "requires Isaac scoring dependencies")
    def test_legacy_crosscheck(self):
        from score65 import score

        arm, obj, names, home = episode()
        hits = np.all(np.abs(obj[:, :3, :3]-obj[:, 3:, :3]) < [.08, .12, .04], axis=(1, 2))
        for jaw in (2., 4.5):
            arm[185, 13] = jaw
            legacy = score(arm, obj, hits, names, home, [True]*3)
            actual = h._physical(arm, obj, names, home)
            h._check(actual, legacy)
            with self.assertRaises(ValueError):
                h._check(actual, dict(legacy, event=not legacy["event"]))


if __name__ == "__main__":
    unittest.main()
