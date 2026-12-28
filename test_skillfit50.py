"""Synthetic tests for causal real-demonstration condition construction."""
import importlib.util
import unittest

import numpy as np

from skillfit50 import (LEVELS, WIDTHS, windows, condition, masked, coverage,
                        head, predict, prepare)


class SkillWindows(unittest.TestCase):
    def sample(self, unknown=False, edit=False):
        n = 9
        signals = np.zeros((n, 40))
        signals[:, :18] = np.arange(18)/18
        if not unknown:
            signals[:4, 25] = 1  # grasp
            signals[4:, 26] = 1  # lift
            signals[:, 31] = 1  # red
            signals[:, 35] = 1  # right
        states = np.arange(n*14, dtype=np.float32).reshape(n, 14)
        grip = np.tile([.10, .9], (n, 1))
        if edit:
            signals[5:] = 0
            states[5:] += 1000
            grip[5:] = 0
        return windows(52, np.arange(n)*5, signals, states, grip)

    def test_causal_and_age(self):
        w = self.sample()
        self.assertEqual(w["age"].tolist(), [0,1,2,3,0,1,2,3,4])
        self.assertEqual(w["phase_history"][4].tolist(), [1,1,1,1])
        self.assertEqual(w["phase_history"][5].tolist(), [1,1,1,2])
        self.assertTrue((w["arm"] == 1).all())
        self.assertTrue((w["grip_status"] == 1).all())
        self.assertTrue((w["grip_request"] == 1).all())
        np.testing.assert_array_equal(condition(w)[:5], condition(self.sample(edit=True))[:5])

    def test_episode_boundary_and_timebase(self):
        w = self.sample()
        self.assertFalse(w["history_valid"][0].any())
        self.assertFalse(w["state_delta"][0].any())
        self.assertEqual(w["phase_history"][1].tolist(), [-1,-1,-1,1])
        np.testing.assert_array_equal(w["state_delta"][1, 3], np.full(14, -14.))
        with self.assertRaises(ValueError):
            windows(3, np.array([0,10]), np.zeros((2,40)), np.zeros((2,14)), np.zeros((2,2)))

    def test_unknown_never_selects_a_target(self):
        w = self.sample(unknown=True)
        self.assertFalse(w["paper"].any())
        self.assertFalse(w["block"].any())
        self.assertFalse(w["active_grip"].any())
        self.assertTrue((w["grip_request"] == -1).all())
        self.assertEqual(coverage(w)["stages"]["unknown"], 9)
        np.testing.assert_array_equal(condition(w), condition(w, shift=1))

    def test_swap_changes_both_bindings_and_no_other_group(self):
        w = self.sample()
        x = condition(w)
        y = condition(w, shift=1)
        begin = WIDTHS["scene"]+WIDTHS["motion"]+WIDTHS["history"]
        np.testing.assert_array_equal(x[:, :begin], y[:, :begin])
        np.testing.assert_array_equal(x[:, begin+WIDTHS["task"]:], y[:, begin+WIDTHS["task"]:])
        np.testing.assert_array_equal(y[4, begin:begin+3], [0,1,0])
        np.testing.assert_allclose(x[4, begin+9:begin+15], w["scene"][4, :6])
        np.testing.assert_allclose(y[4, begin+9:begin+15], w["scene"][4, 6:12])

    def test_masks(self):
        x = condition(self.sample())
        width = 0
        for level, amount in zip(LEVELS, WIDTHS.values()):
            width += amount
            out = masked(x, level)
            np.testing.assert_array_equal(out[:, :width], x[:, :width])
            self.assertFalse(out[:, width:].any())
        self.assertTrue(x[:, -WIDTHS["skill"]:].any())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch needed for decoder tests")
    def test_same_input_shape_no_actor_on_bc(self):
        import torch
        from types import SimpleNamespace
        z = torch.zeros(9, 384)
        anchor = torch.ones(9, 14)
        prev = anchor[:, None].expand(-1, 5, -1)
        x = torch.from_numpy(condition(self.sample()))
        b = predict(head("bc"), "bc", None, z, anchor, prev, x)
        self.assertEqual(b.shape, (9,5,14))
        ctrl = SimpleNamespace(direct=lambda z,goal,prev: prev+goal[:, :70].reshape(-1,5,14))
        h = head("intact")
        a = predict(h, "intact", ctrl, z, anchor, prev, x)
        self.assertEqual(a.shape, b.shape)
        a.mean().backward()
        self.assertTrue(torch.isfinite(h[0].weight.grad).all())
        with self.assertRaises(ValueError):
            prepare(None, None, "test")


if __name__ == "__main__":
    unittest.main()
