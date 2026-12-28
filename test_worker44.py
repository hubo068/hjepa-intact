import base64
import json
import unittest

import cv2
import numpy as np

from worker44 import readout, suggest, soft


class RecoverySignals(unittest.TestCase):
    def setUp(self):
        self.state = np.array([.08, -.41, -.04, 2.])
        self.pred = np.tile(self.state, (5, 1))
        self.goal = self.state[:3] + [.1, 0., 0.]

    def test_zero_ablation_and_half_scale(self):
        for kind in ('carry', 'recovery'):
            result = readout(kind, self.state, self.pred, self.goal)
            for key, neutral in result['stats']['zero_signal'].items():
                self.assertEqual(result[key], neutral)
        self.assertEqual(soft(.006, .006), .5)
        self.assertEqual(soft(-.030, .030), -.5)

    def test_vertical_trend_and_bounds(self):
        self.pred[:, 2] += np.arange(1, 6)*.002
        info = readout('carry', self.state, self.pred, self.goal)
        self.assertAlmostEqual(info['dz'], .012*(.65*.5+.35*.010/.035))
        self.assertEqual(info['retry_dx'], 0.)
        for sign in [-1., 1.]:
            x = self.pred + sign*np.arange(1, 6)[:, None]*1e4
            self.assertTrue(.011 < sign*readout('carry', self.state, x, self.goal)['dz'] <= .012)
            self.assertTrue(.0039 < sign*readout('recovery', self.state, x, self.goal)['retry_dx'] <= .004)

    def test_recovery_choices_depend_on_actor(self):
        x = self.pred.copy()
        x[:, 0] += np.linspace(0, .020, 5)
        toward = readout('recovery', self.state, x, self.goal)
        self.assertEqual(toward['decision'], 'retry')
        self.assertGreater(toward['retry_dx'], 0.)
        x[:, 3] += np.linspace(0., 2., 5)
        opening = readout('recovery', self.state, x, self.goal)
        self.assertEqual(opening['decision'], 'wait')
        self.assertEqual(opening['dz'], 0.)
        self.assertGreater(opening['stats']['wait_score'], .05)
        self.assertEqual(opening['stats']['zero_signal']['decision'], 'retry')

    def test_inference_contract(self):
        import torch
        class MockLive:
            am = torch.arange(14, dtype=torch.float32)
            std = torch.full((14,), 2.)
            def reset(self):
                self.prev = None
            def step(self, images, rel):
                self.frames = images
                x = np.tile(rel, (5, 1))
                x[:, 2] -= np.linspace(0., .02, 5)
                x[:, 9] += np.linspace(0., .02, 5)
                return x
        live = MockLive()
        encoded = cv2.imencode('.jpg', np.full((16, 16, 3), [10, 30, 200], np.uint8))[1]
        home = [-.203, .007, -.047, 0., 0., 0., 0., -.203, -.525, -.047, 0., 0., 0., 0.]
        req = dict(rgb=[base64.b64encode(encoded).decode()]*3, kind='carry',
                   home=home, state=home, start=home[:7], target=home[:7])
        for arm in [0, 1]:
            result = suggest(live, dict(req, arm=arm))
            self.assertGreater((2*arm-1)*result['dz'], 0.)
            self.assertEqual(np.shape(result['stats']['actor_raw']), (5, 14))
            self.assertEqual(live.frames[0].shape, (16, 16, 3))
            self.assertGreater(live.frames[0][0, 0, 0], 190)
            model_input = torch.tensor(result['stats']['model_input'])
            torch.testing.assert_close(live.prev[0], (model_input-live.am)/live.std)
            check = readout('carry', result['stats']['current_xyz_jaw'],
                            result['stats']['active_world_xyz_jaw'], req['target'][:3])
            self.assertEqual(check['dz'], result['dz'])
            json.dumps(result, allow_nan=False)

    def test_reject_invalid(self):
        for bad in (self.pred[:-1], self.pred*np.nan):
            with self.assertRaises(ValueError):
                readout('carry', self.state, bad, self.goal)
        with self.assertRaises(ValueError):
            readout('forced', self.state, self.pred, self.goal)
