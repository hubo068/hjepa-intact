"""Analytic camera fixtures for the independent V0.5 placement verifier."""
import json
import unittest
import numpy as np

from verifier50 import verify


def project(xy, z):
    # Inverse of the calibrated H-camera ray-plane intersection.
    s, c = .57357379, .8191539
    x, y = np.asarray(xy) + [.23765, .25918]
    depth = .287 - z
    b = (s * depth - c * x) / (s * x + c * depth)
    a = -y * (c + s * b) / depth
    return [.5 + a * 686.209386 / 1280, .5 + b * 686.209386 / 720, .91]


def frame(color=0, delta=(-.033, 0.), paper=None):
    if paper is None:
        paper = [.24, (-.52, .02, -.25)[color]]
    values = np.zeros((3, 2, 3), dtype=np.float32)
    values[color, 0] = project(np.array(paper) + delta, -.220)
    values[color, 1] = project(paper, -.233)
    return values


class VerifyPlacement(unittest.TestCase):
    goal = [.207, -.52]

    def test_offsets_and_actual_paper_relation(self):
        for color, y, dy in [(0, -.52, 0.), (1, .02, 0.), (2, -.25, .052), (2, -.25, -.052)]:
            # On the sheet even when the release point and final position differ.
            history = [frame(color, (.025, -dy)) for _ in range(3)]
            result = verify(history, color, [.207, y + dy])
            self.assertEqual(result['status'], 'confirmed')
            np.testing.assert_allclose(result['delta_mm'], [25., -1000*dy], atol=.001)
            json.dumps(result, allow_nan=False)
        self.assertEqual(verify([frame()]*3, 0, [.24, -.52])['status'], 'confirmed')

    def test_no_stale_vote_on_occlusion(self):
        v = frame()
        for kind in (0, 1):
            for value in (.2, np.nan):
                weak = v.copy()
                weak[0, kind, 2] = value
                result = verify([v, v, v, weak, v], 0, self.goal)
                self.assertEqual(result['status'], 'unknown')
                json.dumps(result, allow_nan=False)
        self.assertEqual(verify([v, v], 0, self.goal)['status'], 'unknown')
        self.assertEqual(verify([v]*3, 1, self.goal)['status'], 'unknown')

    def test_rejection_requires_stable_miss(self):
        off = frame(delta=(-.15, .03))
        self.assertEqual(verify([off]*3, 0, self.goal)['status'], 'rejected')
        self.assertEqual(verify([frame(), off, off], 0, self.goal)['status'], 'unknown')
        self.assertEqual(verify([frame(), off, off, off], 0, self.goal)['status'], 'rejected')
        self.assertEqual(verify([frame(delta=(-.079, 0.))]*3, 0, self.goal)['reason'], 'near_boundary')
        self.assertEqual(verify([frame(delta=(0., .145))]*3, 0, self.goal)['status'], 'rejected')

    def test_unreliable_sheet(self):
        wrong = frame(paper=[.24, -.25])
        self.assertEqual(verify([wrong]*3, 0, self.goal)['reason'], 'paper_target_conflict')
        unstable = frame()
        unstable[0, 1, 0] += .02
        self.assertEqual(verify([frame(), frame(), unstable], 0, self.goal)['reason'], 'paper_unstable')

    def test_invalid_inputs(self):
        for c, dest in [(-1, self.goal), (3, self.goal), (0, [np.nan, 0.]), (0, [1.])]:
            with self.assertRaises(ValueError):
                verify([frame()]*3, c, dest)
        with self.assertRaises(ValueError):
            verify([np.zeros((3, 2))]*3, 0, self.goal)


if __name__ == '__main__':
    unittest.main()
