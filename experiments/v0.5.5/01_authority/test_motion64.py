"""Physics scorer and historical-motion control, no actual simulation needed."""
import unittest
import numpy as np

from kinematic64 import extrapolate
from motion64 import bridge, delta, length


class MotionCheck(unittest.TestCase):
    def test_nonconsecutive_samples_do_not_add_up(self):
        self.assertEqual(length([True]*10+[False]+[True]*9),10)
        self.assertEqual(length([False]*5),0)
        self.assertEqual(length([True]*24),24)

    def test_bridge_on_both_sides(self):
        row = dict(seed=33, strict=True)
        piece = dict(end_pickup_step=415, intervals=[[401,415],[417,460]])
        record = dict(seed=33, pieces=dict(green=piece))
        self.assertEqual(bridge([row],[record],15)["n"], 0)
        piece["intervals"] = [[401,430]]
        self.assertEqual(bridge([row],[record],15)["n"], 1)
        row["strict"] = False
        self.assertEqual(bridge([row],[record],15)["n"], 0)

    def test_rotated_offset_and_translation_cancel(self):
        a, b = np.zeros((1,7)), np.zeros((1,7))
        b[0,5] = np.pi/2
        b[0,:2] = [.154,-.154]
        d = delta(a,b)[0]
        np.testing.assert_allclose(d, [154*np.sqrt(2),90,0,0],atol=1.e-8)

    def test_historical_velocities_without_jaw_motion(self):
        states = np.arange(6)[:,None]*np.arange(1,15)[None,:]*.001
        for lag in [1,5]:
            got = extrapolate(states[-1:],states[None,:5],lag)
            for k in [0,1,2,7,8,9]:
                np.testing.assert_allclose(got[0,:,k],np.arange(6,11)*(k+1)*.001)
            for k in [3,4,5,6,10,11,12,13]:
                np.testing.assert_allclose(got[0,:,k],states[-1,k])


if __name__ == "__main__":
    unittest.main()
