"""First-frame intervention fixtures, no GPU, Isaac or trained weights."""
import importlib.util
import json
from types import SimpleNamespace
import unittest

import numpy as np

import contrast105 as c


class Contrast(unittest.TestCase):
    def test_current_only(self):
        files = c.inputs()
        self.assertEqual(len(set(files)), 42)
        self.assertEqual({p.split("_")[-2] for p in files if p.endswith(".jpg")},
                         {"001", "002", "003", "004"})
        observer = SimpleNamespace(detect=None)

        class Vision:
            def step(self, q, frame):
                if q:
                    seen = observer.detect(frame)
                    if q == 4:
                        self.targets = [bool(seen[0, 0, 2])]
                        token = np.array([0, int(self.targets[0])])
                        return token, token, np.stack((np.zeros(4), seen[0, :, :2].flatten()))
                return None, None, None

        observer.Vision = Vision
        frames = {q: np.ones((3, 2, 3))*q for q in range(1, 5)}
        frames[4][2] = 7
        red, green = c._locate(frames, observer)
        np.testing.assert_array_equal(red, np.full(4, 4))
        np.testing.assert_array_equal(green, np.full(4, 7))
        frames[4][2] = 0
        self.assertIsNone(c._locate(frames, observer)[1])
        with self.assertRaises(AssertionError):
            c._locate({**frames, 5: frames[4]}, observer)
        self.assertIsNone(observer.detect)

    def test_token_and_direction(self):
        red = np.array([.16, .01, .2, -.1])
        green = np.array([.12, -.2, .2, -.3])
        self.assertEqual(c._condition("green", red, green)[:2], (109, 1))
        np.testing.assert_equal(c._condition("color", red, None)[2], red)
        self.assertIsNone(c._condition("green", red, None))
        np.testing.assert_allclose(c._condition("shift", red, None)[2], [.13, .01, .2, -.1])
        self.assertEqual(red[0], .16)
        self.assertIsNone(c._summary([])["cells"]["NN"]["xy_mm"])
        d = np.zeros((5, 14))
        d[-1, 7:9] = [.003, -.004]
        row = c._delta(d, np.array([0., 1.]))
        self.assertAlmostEqual(row["xy_mm"], 1.)
        self.assertAlmostEqual(row["fifth_mm"], 5.)
        self.assertAlmostEqual(row["fifth_along_mm"], -4.)
        self.assertIsNone(c._delta(d, None)["along_mm"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch required for fixture")
    def test_crosses_and_denominators(self):
        import torch

        class Fake:
            training = False
            norm_std, norm_mean = torch.ones(14), torch.ones(14)*.004

            def state(self, x):
                return x["views"][:, 0, :192]

            def target(self, z, x):
                return z + x["goals"][:, 1, :1]

            def predict_packet(self, x):
                mu = torch.zeros((10, 5, 14))
                mu[:, :, 7] = x["goals"][:, 1, :1]*.1
                ref = -2*mu
                return ref + (mu + self.norm_mean), ref, mu.flatten(1)

        red = np.array([.1, .01, .2, -.1], np.float32)
        green = np.array([.12, -.2, .2, -.3], np.float32)
        prepared = [dict(red=red if i else None, green=green if i != 1 else None, root=i)
                    for i in range(10)]
        shapes = dict(ids=(2,), skills=(2,), robot=(5, 28), prev=(5, 14), goals=(2, 4), views=(3, 384))
        dev = {k: torch.zeros(10, 114, *s) for k, s in shapes.items()}
        for k in ("ids", "skills"):
            dev[k] = dev[k].long()
            dev[k][1:, 0, 1] = 1
        dev["goals"][1:, 0, 1] = torch.from_numpy(red)
        out = c.measure(Fake(), dev, prepared)
        json.dumps(out, allow_nan=False)
        self.assertEqual((out["red"], out["green"], out["paired"]), (9, 9, 8))
        cells = out["groups"]["shift"]["cells"]
        for k, mm in zip(c.CELLS, [0, 3, -6, -3]):
            self.assertAlmostEqual(cells[k]["along_mm"], mm, places=4)
        self.assertEqual(cells["NR"]["toward"], 9)
        self.assertEqual(cells["NN"]["toward"], 0)
        self.assertEqual(out["groups"]["wait"]["cells"]["NN"]["directions"], 0)
        for value in dev.values():
            value[:, 1:] = 999
        self.assertEqual(c.measure(Fake(), dev, prepared), out)
        dev["ids"][2, 0, 1] = 109
        with self.assertRaises(AssertionError):
            c.measure(Fake(), dev, prepared)
