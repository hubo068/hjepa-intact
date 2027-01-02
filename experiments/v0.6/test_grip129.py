import unittest
import numpy as np
import grip129 as audit
import calibrate65 as c


class GripperRegression(unittest.TestCase):
    def test_retarget_both_ways(self):
        p=np.zeros((6,14))
        p[:,6]=[-.21,-.2,.1,1.52,2.8,5.01]
        p[:,13]=p[::-1,6]
        origin=np.zeros(14)
        y,bad=audit.convert(p,origin,origin,"real")
        self.assertTrue(bad[[0,5]].all())
        self.assertFalse(bad[1:-1].any())
        self.assertGreater(y[2,6],0)
        self.assertLess(y[0,6],0)
        self.assertGreater(y[-1,6],5.717175)
        x,outside=audit.convert(y,origin,origin,"sim")
        np.testing.assert_allclose(p,x,atol=1e-8)
        np.testing.assert_array_equal(outside,bad)
        with self.assertRaises(ValueError):
            audit.convert(p,origin,origin,"unknown")

    def test_old_outside_new_inside(self):
        x=np.zeros((114,10,5,14))
        now=np.zeros((114,10,14))
        x[...,c.JAWS]=.1
        old=c.transfer(x,now,now)
        y=c.resample_plan(now,old,20,30,5)
        result=audit.compare(x,now,y)
        self.assertEqual(result["below"],11400)
        self.assertEqual(result["after"],0)
        y[0,0,0,6]+=1.
        with self.assertRaises(AssertionError):
            audit.compare(x,now,y)


if __name__=="__main__":
    unittest.main()
