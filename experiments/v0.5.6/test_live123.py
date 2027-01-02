import unittest
import numpy as np
from live123 import match
from probe123 import panels,indices

class Prefix(unittest.TestCase):
    def test_reject_small_history_difference(self):
        a=np.zeros((10,161,3))
        b=a.copy()
        b[3,70,2]=1.01e-6
        b[6,120,0]=1.e-6
        m=match({"R12":{"arm":a},"Repeat":{"arm":b}})
        self.assertEqual(m["n"],9)
        self.assertFalse(m["common"][3])
        self.assertTrue(m["common"][6])
    def test_shards(self):
        for name,(n,gpus) in panels().items():
            self.assertLessEqual(gpus,3)
            self.assertEqual(sorted(sum(indices(name),[])),list(range(n)))
