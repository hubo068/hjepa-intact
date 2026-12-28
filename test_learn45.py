import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from learn45 import counts, evaluate, fit, heldout, label, samples
from worker45 import ACTOR, SENSORS, physical, predict


class Recovery45(unittest.TestCase):
    def example(self):
        # Local +X points down, pad centre is at (0.1, 0, -0.158).
        state = [.1, 0., -.004, 0., np.pi/2, 0., 2.32]*2
        pose = [.1, 0., -.24, 0., 0., 0., 1.]
        return dict(arm=0, obs=state, objects={k+'_brick': pose.copy()
                                              for k in ('red', 'yellow', 'green')})

    def test_wrong_color_weak_and_fallen(self):
        row = self.example()
        self.assertEqual(label(row)[0], 1)
        row['objects']['green_brick'][2] = -.198
        self.assertEqual(label(row)[0], 0)
        row['objects']['green_brick'][0] = .18
        self.assertEqual(label(row)[0], 1)
        row['objects']['green_brick'][0] = .10
        row['objects']['green_brick'][2] = -.233
        self.assertEqual(label(row)[0], 1)

    def test_feedback_alignment_and_missing_images(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'v044_unit'
            root.mkdir()
            (root/'config.json').write_text(json.dumps(dict(seeds=[43], cases=['weak'])))
            with (root/'trace.jsonl').open('w') as f:
                for i, stage in enumerate(['check', 'carry', 'carry', 'lower', 'open']):
                    row = dict(**self.example(), i=0, q=i, sent=[[2.319]*14],
                               wrist=[[0., 1., 0.]]*2, stage=stage,
                               events=[dict(kind='grasp')] if i==1 else [])
                    print(json.dumps(row), file=f)
                    for j in range(3):
                        if (i,j) != (2,1):
                            (root/f'0_{i:03}_{j}.jpg').touch()
            missing = dict(carry=0, grasp=0)
            rows = list(samples(root, missing))
            self.assertEqual([(r['q'],r['phase']) for r,_,_ in rows], [(1,'grasp'),(3,'carry')])
            self.assertAlmostEqual(rows[0][0]['gap'], .001)
            self.assertEqual(missing['carry'], 1)
            with self.assertRaises(ValueError):
                list(samples(Path(temp)/'v045_future', missing))

    def test_groupwise_fit_isolation(self):
        seeds = np.repeat([11, 21, 31], 6)
        y = np.tile([0, 1, 0, 1, 0, 1], 3)
        x = np.c_[y, np.ones(len(y))]
        pred = heldout(x, y, seeds, [[11], [21], [31]])
        self.assertEqual(counts(y, pred)['tp'], 9)
        alt = y.copy()
        alt[:6] = 1-alt[:6]
        np.testing.assert_array_equal(pred[:6], heldout(x, alt, seeds, [[11]])[:6])
        with self.assertRaises(ValueError):
            fit(x, np.zeros_like(y), seeds)

    def test_features_and_serialization(self):
        state = np.asarray(self.example()['obs'])
        obs = np.zeros((120, 160, 3), np.uint8)
        feat = physical([obs]*3, state, 0, .0001, 'grasp', [1., 0., 0.])
        self.assertEqual(len(feat), len(SENSORS))
        self.assertGreater(feat[-2], .9)
        rows = [dict(seed=s, case='clean', phase='grasp', recover=t,
                     features=np.r_[feat+t, np.zeros(len(ACTOR))].tolist())
                for s in [1, 2, 58570] for t in [0, 1]]
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            report = evaluate(rows, out)
            json.dumps(report, allow_nan=False)
            with np.load(out/'head.npz', allow_pickle=False) as f:
                reply = predict(dict(f), np.asarray(rows[1]['features']))
            self.assertTrue(reply['recover'])
            json.dumps(reply, allow_nan=False)
