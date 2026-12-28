"""Boundary, time ordering and leakage checks for the offline phase probe."""
import unittest

import numpy as np

from stage50 import WIDTH, causal, episode, metrics, paired, read


class StageHistory(unittest.TestCase):
    def test_future_does_not_change_prefix(self):
        a = np.arange(9*WIDTH, dtype=np.float32).reshape(9, WIDTH)
        b = a.copy()
        b[4:] -= 150
        np.testing.assert_array_equal(causal(a, 5)[:4], causal(b, 5)[:4])
        window = causal(a, 5)
        for lag in range(1, 5):
            offset = WIDTH+(lag-1)*(WIDTH+1)
            np.testing.assert_array_equal(window[6, offset:offset+WIDTH], a[6]-a[6-lag])
            self.assertEqual(window[6, offset+WIDTH], 1.)

    def test_episode_boundary_and_identical_current_frame(self):
        a = np.ones((7, WIDTH), dtype=np.float32)
        b = np.zeros((2, WIDTH), dtype=np.float32)
        history = np.concatenate([causal(s, 5) for s in (a, b)])
        self.assertFalse(history[7].any())
        self.assertEqual(history[8, 2*WIDTH], 1.)
        self.assertFalse(history[8, 2*WIDTH+1:].any())
        for n in (1, 2, 5):
            x = causal(a, n)
            self.assertEqual(x.shape, (7, WIDTH+4*(WIDTH+1)))
            np.testing.assert_array_equal(x[:, :WIDTH], a)
            self.assertFalse(x[:, WIDTH+(n-1)*(WIDTH+1):].any())

    def test_phase_channels_never_enter_input(self):
        poses = np.zeros((3, 14))
        poses[1, 6] = 1.0
        signals = np.zeros((3, 40))
        signals[1, 25] = 1  # grasp
        signals[2, 29] = 1  # release
        norm = {"mean": np.zeros(14), "std": np.ones(14)}
        x, y, reset = episode(poses, signals, norm, True)
        np.testing.assert_array_equal(y, [7, 1, 5])
        np.testing.assert_array_equal(reset, [7, 7, 7])
        signals[:, 31:] = 1
        x2, _, _ = episode(poses, signals, norm, False)
        np.testing.assert_array_equal(x, x2)
        signals[1, 25] = 0
        with self.assertRaises(ValueError):
            episode(poses, signals, norm, False)

    def test_metrics_do_not_count_boundary_as_transition(self):
        target = np.array([0, 1, 2, 2, 7])
        result, scores = metrics(target, np.array([0, 1, 0, 2, 7]), [2, 3])
        self.assertEqual(result["transition_n"], 2)
        self.assertEqual(result["transition_acc"], 1)
        self.assertEqual(result["known_acc"], .75)
        np.testing.assert_allclose(scores, [1, 2/3])
        self.assertEqual(result["confusion"][2][0], 1)

    def test_paired_bootstrap_counts_trajectories(self):
        scores = paired([[.5, .7], [.7, .9]], [[.4, .6], [.6, .8]])
        self.assertEqual(scores["wins"], 2)
        self.assertAlmostEqual(scores["delta"], .1)
        np.testing.assert_allclose(scores["paired95"], [.1, .1])

    def test_reject_sealed_split(self):
        with self.assertRaises(ValueError):
            read("test", None, [], None, None)


if __name__ == "__main__":
    unittest.main()
