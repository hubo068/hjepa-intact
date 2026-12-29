import numpy as np
import unittest
import adapter66 as A


class Transfer(unittest.TestCase):
    def test_direction_and_round_trip(self):
        x=np.linspace(-.3,5.3,201)
        y=A.map_grip(x)
        self.assertTrue((np.diff(y)>0).all())
        np.testing.assert_allclose(A.map_grip(y,True),x,atol=1.e-8)
        np.testing.assert_allclose(A.map_grip(A.REAL),A.SIM)

    def test_bad_frame_rejected(self):
        start=np.zeros(14)
        goal=np.tile(start,(5,1))
        goal[:,A.C.JAWS]=1.52
        ok=A.convert_plan(goal,start,start)
        np.testing.assert_allclose(ok[:,A.C.JAWS],1.9)
        goal[4,9]=2.
        with self.assertRaises(ValueError):
            A.convert_plan(goal,start,start)
        goal[4,9]=0.
        goal[2,6]=5.5
        with self.assertRaises(ValueError):
            A.convert_plan(goal,start,start)
