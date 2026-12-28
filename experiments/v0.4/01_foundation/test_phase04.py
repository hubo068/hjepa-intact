"""Deterministic mechanical fixtures. These do not measure grasp accuracy."""
import json
import unittest

import numpy as np

from phase04 import PhaseTracker, STAGES, PHASE_DIM


class TestPhase(unittest.TestCase):
    def setUp(self):
        self.tracker = PhaseTracker()
        self.state = np.zeros((2,7))
        self.state[:,6] = .12
        self.scene = np.zeros((3,2,3))
        self.scene[0,:,2] = .8
        self.wrists = np.zeros((2,3))

    def read(self):
        x = self.tracker.step(self.state.ravel(), self.scene, self.wrists)
        self.assertEqual(x.shape, (PHASE_DIM,))
        self.assertEqual(x.dtype,np.float32)
        self.assertTrue(np.isfinite(x).all())
        json.dumps([self.tracker.last,self.tracker.events],allow_nan=False)
        return x

    def test_red_sequence(self):
        self.assertFalse(self.read().any())
        self.wrists[1,0] = .85
        for name,x,z,g in [
                ("approach", .030,.035,.12),
                ("grasp", .040,.010,2.8),
                ("lift", .043,.051,1.03),
                ("transport",.090,.072,1.04),
                ("place",.120,.025,1.00),
                ("release",.120,.024,.16),
                ("retract",.090,.051,.12)]:
            self.state[1,[0,2,6]] = x,z,g
            v = self.read()
            self.assertEqual(v[STAGES.index(name)],1.)
            self.assertEqual(v[11],1.)
            if name not in ("approach","retract"):
                self.assertEqual(v[7],1.)
        self.assertEqual([e["event"] for e in self.tracker.events],
                         ["grasp","lift","transport","follow","place","release"])
        self.assertTrue(self.tracker.events[-1]["follow"])
        self.assertEqual(self.tracker.events[-1]["frame"],30)
        self.tracker.reset()
        self.assertFalse(self.read().any())
        self.assertFalse(self.tracker.events)

    def test_color_lock_and_no_false_follow(self):
        self.read()
        self.wrists[0,1] = .7
        self.state[0,6] = 2.4
        self.read()
        self.wrists[0] = [0.,0.,.98]
        self.state[0,2] = .031
        for _ in range(6):
            self.assertEqual(self.read()[8],1.)
            self.assertFalse(self.tracker.last["follow"])
        self.assertEqual(self.tracker.last["color"],"yellow")

    def test_simultaneous_and_unknown(self):
        self.read()
        self.wrists[:,:2] = .9
        self.state[:,6] = 1.
        v = self.read()
        self.assertEqual(v[15],1.)
        self.assertFalse(v[:15].any())
        self.assertEqual(len(self.tracker.events),2)
        self.assertTrue(all(e["color"] is None for e in self.tracker.events))

    def test_no_lift_and_no_initial_event(self):
        self.state[0,6] = 1.1
        self.read()
        self.assertFalse(self.tracker.events)
        for g in (.12, .65, .95, .54, .34, .7, .22):
            self.state[0,6] = g
            self.read()
        self.assertEqual([e["event"] for e in self.tracker.events],["grasp","release"])
        self.assertFalse(self.tracker.events[-1]["lifted"])

    def test_nonfinite_does_not_advance(self):
        self.wrists[1,0] = np.nan
        with self.assertRaises(ValueError):
            self.read()
        self.assertEqual(self.tracker.tick,0)


if __name__ == "__main__":
    unittest.main()
