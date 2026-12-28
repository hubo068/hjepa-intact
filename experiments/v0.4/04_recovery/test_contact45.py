"""Synthetic boundary tests and rounded V0.44 wrist/actuator regressions."""
import unittest
import numpy as np
from contact45 import verdict, tip_status


class ContactTests(unittest.TestCase):
    def test_weak_and_empty(self):
        red = [1., 0., 0.]
        self.assertEqual(verdict("grasp", .000265, [0., 0., 0.], 0, []), "empty")
        self.assertEqual(verdict("grasp", .000262, red, 0, []), "loaded")
        history = [(.000262, red), (.000089, red)]
        self.assertEqual(verdict("carry", .000062, red, 0, history), "loaded")
        dark = [0., 0., 0.]
        self.assertEqual(verdict("carry", .00003, dark, 0, history), "loaded")
        history.append((.00003, dark))
        self.assertEqual(verdict("carry", 0., dark, 0, history), "lost_contact")

    def test_natural_slip(self):
        history = [(.002382, [0.,0.,.80]), (.002140, [0.,0.,.81])]
        v = [0.,0.,.25]
        self.assertEqual(verdict("carry", .001263, v, 2, history), "loaded")
        history.append((.001263, v))
        self.assertEqual(verdict("carry", .000285, [0.,0.,.44], 2, history), "lost_contact")
        history.append((.000285, [0.,0.,.44]))
        self.assertEqual(verdict("carry", .000058, [0.,0.,1.], 2, history), "lost_contact")

    def test_color_and_occlusion(self):
        green = [0.,0.,1.]
        self.assertEqual(verdict("grasp", .001, green, 0, []), "wrong_color")
        self.assertEqual(verdict("carry", .001, green, 0, [(.001, [1.,0.,0.])]), "loaded")
        self.assertEqual(verdict("carry", .001, green, 0, [(.001, green)]), "wrong_color")
        self.assertEqual(verdict("carry", .00069, [0.,.01,.3], 1, [(.001, [0.,0.,0.])]), "loaded")
        self.assertEqual(verdict("grasp", float("nan"), green, 2, []), "uncertain")

    def test_reacquisition_only(self):
        def sample(x):
            det = np.zeros((3, 2, 3))
            det[1, 0] = x, .5, .9
            return det
        before = [sample(.5)]*3
        self.assertEqual(tip_status(before, 1), "stable")
        self.assertEqual(tip_status(before + [sample(.6)], 1), "unstable")
        self.assertEqual(tip_status(before + [sample(.6)]*3, 1), "moved")
        self.assertEqual(tip_status(before, 0), "unknown")


if __name__ == "__main__":
    unittest.main()
