import unittest
import numpy as np
from neighbor80 import motion


class TestMotion(unittest.TestCase):
    def test_future_and_arm(self):
        x=np.zeros((1,114,5,28))
        p=np.zeros((1,114,5,14))
        y=p.copy()
        before=motion(x,p,y)
        x[:,7:]=.7
        p[:,7:]=.3
        y[:,7:]=.01
        y[:,6,4,13]=.35
        after=motion(x,p,y)
        np.testing.assert_array_equal(before[:,:6],after[:,:6])
        np.testing.assert_array_equal(before[:,6,0],after[:,6,0])
        self.assertGreater(np.abs(before[:,6,1]-after[:,6,1]).sum(),0)
