import json
import unittest
from unittest.mock import patch

import numpy as np

from actor43 import (ACCEL, CORRIDOR, DIMS, H_OPEN, JAW, RPY, SPEED, TAU, XYZ,
                     Transformer, _model_input, _world_dims, shape_block)


class TestLayoutActor(unittest.TestCase):
    def setUp(self):
        self.home = np.array([-.203, .007, -.047, 0, 0, 0, 0,
                              -.203, -.525, -.047, 0, 0, 0, 0], dtype=float)
        self.ref = np.tile(self.home, (5, 1))
        self.ref[:, [0, 7]] += TAU**2 * np.array([.043, -.037])
        self.ref[:, JAW] = TAU**2 * np.array([2., 1.4])
        self.ref[:, RPY] = TAU**2 * np.array([0, .9, .4, .2, .5, .1])

    def test_pose_and_grip_conversion(self):
        values = self.ref[-1].copy()
        values[JAW] = (0., H_OPEN)
        rel = _model_input(values, self.home)
        np.testing.assert_allclose(rel[XYZ], values[XYZ]-self.home[XYZ])
        np.testing.assert_allclose(rel[JAW], [4.5, 0.])
        np.testing.assert_allclose(_world_dims(rel[None], self.home)[0], values[DIMS], atol=1e-7)
        np.testing.assert_allclose(_model_input(values, values)[RPY], 0., atol=1e-6)

    def test_geometry_endpoint_and_reset(self):
        x, g = Transformer('geometry').step(None, self.home, self.ref)
        np.testing.assert_array_equal(x, self.ref)
        self.assertEqual(g['vs_geometry_mm'], 0.)
        t = Transformer('endpoint')
        line, info = t.step(None, self.home, self.ref)
        np.testing.assert_array_equal(line[:, RPY], self.ref[:, RPY])
        np.testing.assert_array_equal(line[-1], self.ref[-1])
        np.testing.assert_allclose(line[:, DIMS], np.linspace(self.home, self.ref[-1], 6)[1:, DIMS])
        self.assertEqual(info['vs_endpoint_mm'], 0.)
        hold, _ = t.step(None, self.home, self.ref)
        np.testing.assert_array_equal(hold[:, DIMS], np.tile(self.ref[-1, DIMS], (5, 1)))
        t.reset()
        np.testing.assert_array_equal(t.step(None, self.home, self.ref)[0], line)

    def test_model_path_and_counterfactual(self):
        # Exercise the projection without allocating a production GPU for unit tests.
        t = Transformer('endpoint')
        t.method = 'intact'
        start = self.home[DIMS]
        line = start + TAU*(self.ref[-1, DIMS]-start)
        line[-1] = self.ref[-1, DIMS]
        with patch('actor43._predict', return_value=(line, {})):
            straight, _ = t.step(None, self.home, self.ref)
        np.testing.assert_array_equal(straight[:, DIMS], line)
        t.reset()
        predicted = line.copy()
        predicted[:4] += .09
        with patch('actor43._predict', return_value=(predicted, {})):
            curved, info = t.step(None, self.home, self.ref)
        json.dumps(info, allow_nan=False)
        self.assertGreater(info['vs_endpoint_mm'], .1)
        self.assertLessEqual(info['vs_endpoint_axis_mm'], 2.+1e-8)
        self.assertLessEqual(info['vs_endpoint_grip'], .08+1e-8)
        np.testing.assert_array_equal(curved[:, RPY], self.ref[:, RPY])
        np.testing.assert_array_equal(curved[-1], self.ref[-1])
        np.testing.assert_array_equal(curved[:, [1, 2, 8, 9]], straight[:, [1, 2, 8, 9]])

    def test_reversals_and_overspeed_geometry(self):
        rng = np.random.default_rng(43)
        start = self.home[DIMS]
        velocity = np.zeros(8)
        for _ in range(250):
            delta = 5. * SPEED * rng.uniform(-1.1, 1.1, size=8)
            line = start + TAU*delta
            actor = line + rng.normal(size=(5, 8))
            sent = shape_block(start, velocity, line, actor)
            v = np.diff(sent, axis=0, prepend=start[None])
            a = np.diff(v, axis=0, prepend=velocity[None])
            baseline_v = np.diff(line, axis=0, prepend=start[None])
            baseline_a = np.diff(baseline_v, axis=0, prepend=velocity[None])
            self.assertTrue(np.all(abs(sent-line) <= CORRIDOR+1e-9))
            self.assertTrue(np.all(abs(v) <= np.maximum(SPEED, abs(baseline_v))+1e-9))
            self.assertTrue(np.all(abs(a) <= np.maximum(ACCEL, abs(baseline_a))+1e-9))
            self.assertTrue(np.all(v*delta >= -1e-10))
            np.testing.assert_array_equal(sent[-1], line[-1])
            velocity = v[-1]
            start = sent[-1]

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Transformer('untrained')
        for bad in (self.ref[:-1], self.ref*np.nan, self.ref+10):
            with self.assertRaises(ValueError):
                Transformer('endpoint').step(None, self.home, bad)
