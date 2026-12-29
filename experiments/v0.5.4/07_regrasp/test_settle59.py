"""Regression checks for the diagnostic that retimes late transport."""
import unittest

import numpy as np

from retryplus59 import windows
from settle59 import MODES, trajectory


class TestTiming(unittest.TestCase):
    def test_deadlines(self):
        for u in range(20, 33):
            p, c, b = windows(u)
            motion = np.zeros((sum(windows(u))//5, 5, 7))
            motion[:, :, 4] = .8
            motion[:, :, 6] = 1.9
            home = np.array([0., 0., .12, 0., .9, 0., 4.5])
            for mode in MODES:
                with self.subTest(u=u, mode=mode):
                    cmd, w = trajectory(motion, np.array([.2, -.3]), home, u, mode)
                    self.assertEqual(cmd.shape, motion.shape)
                    self.assertEqual(sum(w), p+c+b)
                    if c != 25:
                        self.assertEqual(w, windows(u))
                        np.testing.assert_array_equal(cmd, motion)
                        continue
                    self.assertEqual(w, (p, 15, b+10))
                    flat = cmd.reshape(-1, 7)
                    np.testing.assert_array_equal(flat[:p-10], motion.reshape(-1, 7)[:p-10])
                    np.testing.assert_allclose(flat[:p+18, 6], 1.9)
                    np.testing.assert_allclose(flat[p+23:, 6], 4.5)
                    np.testing.assert_allclose(flat[-1], home)
                    self.assertTrue(np.isfinite(cmd).all())

    def test_nonstationary_lift_must_not_be_retimed(self):
        motion = np.zeros((25, 5, 7))
        motion[12, 1, 2] = .01
        with self.assertRaises(AssertionError):
            trajectory(motion, np.zeros(2), np.zeros(7), 27, "early")


if __name__ == "__main__":
    unittest.main()
