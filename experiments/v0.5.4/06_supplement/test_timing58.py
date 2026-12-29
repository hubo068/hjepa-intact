"""CPU-only contract tests for the V0.5.4 supplementary controller."""
import unittest
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.transform import Rotation

from timing58 import attitude, line, stabilize, starts, tcp


def tip(pose):
    """Independent forward model. The tool extends 154 mm along local X."""
    pose = np.asarray(pose)
    pitch, yaw = pose[..., 4], pose[..., 5]
    axis = np.stack([np.cos(pitch) * np.cos(yaw),
                     np.cos(pitch) * np.sin(yaw), -np.sin(pitch)], axis=-1)
    return pose[..., :3] + .154 * axis


class Schedule(unittest.TestCase):
    def test_modes_and_signed_boundary(self):
        self.assertEqual(starts('base', [0., .4]), [0, 28, 56])
        self.assertEqual(starts('even', [None, np.nan]), [0, 30, 60])
        near = np.nextafter(.105, 0.)
        for dy, want in [
            ([near, -.105], [0, 42, 60]),
            ([-near, .105], [0, 42, 60]),
            ([-.105, near], [0, 18, 60]),
            ([.105, -near], [0, 18, 60]),
            ([.105, -.105], [0, 28, 56]),
            ([0., 0.], [0, 28, 56]),
            ([-.15, .19], [0, 28, 56]),
        ]:
            with self.subTest(dy=dy):
                self.assertEqual(starts('risk', dy), want)
        with self.assertRaises(ValueError):
            starts('unknown', [.2, .2])

    def test_missing_either_observation_falls_back(self):
        for missing in (None, np.nan, np.inf, -np.inf):
            for dy in ([missing, .01], [.01, missing]):
                with self.subTest(dy=dy):
                    self.assertEqual(starts('risk', dy), [0, 28, 56])

    def test_action_windows_and_budget(self):
        # Local p=0:4 observes. p=4:27 picks, then 9 packets of transport,
        # 9 of placement, 8 of retreat and 5 of final waiting.
        for mode, dy in [('base', []), ('even', []), ('risk', [.02, .30]),
                         ('risk', [.30, .02]), ('risk', [.02, .02])]:
            with self.subTest(mode=mode, dy=dy):
                anchors = starts(mode, dy)
                self.assertEqual(anchors[0], 0)
                busy = [set(), set()]
                for a, arm in zip(anchors, (1, 0, 1)):
                    active = set(range(a + 4, a + 58))
                    self.assertTrue(busy[arm].isdisjoint(active))
                    busy[arm].update(active)
                    self.assertLessEqual(a + 58, 118)
                    self.assertEqual(len(active & set(range(a + 4, a + 27))), 23)
                    self.assertEqual(len(active & set(range(a + 27, a + 36))), 9)
                self.assertEqual([len(x) for x in busy], [54, 108])
                self.assertLess(5 * (max(busy[1]) + 1), 600)
                # Last 25 steps must remain after completion of green retreat.
                self.assertGreaterEqual((118 - anchors[-1] - 53) * 5, 25)

    def test_previous_retreat_vs_next_grasp(self):
        # Check both sides of the trade-off. A short gap shifts the overlap
        # into transport, a long gap into approach, away from closure and lift.
        for dy, expected in [([.01, .30], [(3, 11), (27, 35)]),
                             ([.30, .01], [(27, 35), (3, 11)]),
                             ([.30, .30], [(17, 25), (17, 25)])]:
            anchors = starts('risk', dy)
            windows = [(a + 45 - b, a + 53 - b)
                       for a, b in zip(anchors, anchors[1:])]
            self.assertEqual(windows, expected)
            for left, right in windows:
                if expected[0] != (17, 25):
                    self.assertTrue(right <= 11 or left >= 27)


class Pose(unittest.TestCase):
    def setUp(self):
        self.cmd = np.array([
            [.01, -.30, -.05,  .4,  .5, -.3, 1.75],
            [.02, -.29, -.06, -.1, 1.1,  .5, 1.85],
            [.03, -.28, -.04,   0, 1.2,  .4, 1.95],
            [.04, -.27, -.03,  .1,  .2, 1.7, 2.05],
            [.05, -.26, -.02,  .5,  .7, 1.9, 2.15],
        ])
        self.angles = np.array([-.24, 1.37, -.51])

    def test_scalar_and_packet_tcp(self):
        self.assertEqual(tcp(self.cmd[1]).shape, (3,))
        assert_allclose(tcp(self.cmd[1]), tip(self.cmd[1]), atol=1e-12)
        assert_allclose(tcp(self.cmd), tip(self.cmd), atol=1e-12)
        for pitch, yaw, offset in [(0., 0., [.154, 0, 0]),
                                   (0., np.pi / 2, [0, .154, 0]),
                                   (np.pi / 2, 0., [0, 0, -.154])]:
            assert_allclose(tcp([0, 0, 0, 1., pitch, yaw, 4.5]), offset, atol=1e-12)

    def test_attitude_preserves_tip_and_jaw(self):
        before = self.cmd.copy()
        out = attitude(self.cmd, self.angles)
        assert_array_equal(self.cmd, before)
        assert_array_equal(out[:, 3:6], np.tile(self.angles, (5, 1)))
        assert_array_equal(out[:, 6], before[:, 6])
        assert_allclose(tip(out), tip(before), atol=1e-12)

    def test_linear_tip_and_constant_angular_speed(self):
        src, dst = self.cmd[[0, -1]].copy()
        result = line(src, dst)
        self.assertEqual(result.shape, (5, 7))
        assert_array_equal(result[-1], self.cmd[-1])
        assert_array_equal([src, dst], self.cmd[[0, -1]])
        assert_allclose(tip(result), np.linspace(tip(src), tip(dst), 6)[1:], atol=1e-12)
        assert_allclose(result[:, 6], np.linspace(src[6], dst[6], 6)[1:], atol=1e-12)
        r = Rotation.from_euler('xyz', np.vstack([src, result])[:, 3:6])
        step = (r[1:] * r[:-1].inv()).as_rotvec()
        expected = (r[-1] * r[0].inv()).as_rotvec() / 5
        assert_allclose(step, np.tile(expected, (5, 1)), atol=1e-12)

    def test_yaw_shortest_path_and_singular_pitch(self):
        start, end = self.cmd[[0, -1]].copy()
        start[3:6] = [0, 0, np.deg2rad(179)]
        end[3:6] = [0, 0, np.deg2rad(-179)]
        path = np.vstack([start, line(start, end)])
        assert_allclose(np.diff(np.unwrap(path[:, 5])), np.deg2rad(.4), atol=1e-12)
        start[4] = end[4] = np.pi / 2
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            packet = line(start, end)
        self.assertTrue(np.isfinite(packet).all())
        assert_array_equal(packet[-1], end)
        assert_allclose(tip(packet), np.linspace(tip(start), tip(end), 6)[1:], atol=1e-12)

    def test_lock_timing_and_inactive_modes(self):
        for mode in ('free', 'height', 'rot', 'both'):
            assert_array_equal(stabilize(self.cmd, 13, {}, mode), self.cmd)
        assert_array_equal(stabilize(self.cmd, 22, {}, 'free'), self.cmd)
        for u in (14, 17):
            assert_array_equal(stabilize(self.cmd, u, {}, 'height'), self.cmd)
            for mode in ('rot', 'both'):
                out = stabilize(self.cmd, u, {'angles': self.angles}, mode)
                assert_allclose(tip(out), tip(self.cmd), atol=1e-12)
                assert_array_equal(out[:, 3:6], np.tile(self.angles, (5, 1)))
        with self.assertRaises(ValueError):
            stabilize(self.cmd, 18, {}, 'invalid')

    def test_height_is_a_tcp_floor_and_is_idempotent(self):
        floor = -.166
        original = self.cmd.copy()
        z = floor + np.array([-.03, -.001, 0, .001, .03])
        original[:, 2] += z - tip(original)[:, 2]
        lock = {'angles': self.angles, 'z': floor}
        for mode in ('height', 'rot', 'both'):
            for u in (18, 22):
                with self.subTest(mode=mode, u=u):
                    packet = original.copy()
                    out = stabilize(packet, u, lock, mode)
                    expected = tip(original)
                    if mode != 'rot':
                        expected[:, 2] = np.maximum(z, floor)
                    assert_allclose(tip(out), expected, atol=1e-12)
                    angles = original[:, 3:6] if mode == 'height' else np.tile(self.angles, (5, 1))
                    assert_array_equal(out[:, 3:6], angles)
                    assert_array_equal(out[:, 6], original[:, 6])
                    assert_array_equal(packet, original)
                    assert_allclose(stabilize(out, u, lock, mode), out, atol=1e-12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
