import unittest
from response119 import shift, EPS


class Response(unittest.TestCase):
    def test_axes(self):
        import torch
        from sensor65 import SCALE,DELTA
        x=dict(robot=torch.zeros(2,5,28),prev=torch.ones(2,5,14),ids=torch.ones(2,2))
        for a in range(2):
            for k in range(3):
                for s in (1,-1):
                    y=shift(x,a,k,s)
                    j=7*a+k
                    self.assertEqual(int(y["robot"].count_nonzero()),4)
                    self.assertAlmostEqual(float(y["robot"][0,-1,j])*SCALE[k],EPS*s)
                    self.assertAlmostEqual(float(y["robot"][0,-1,j+14])*DELTA[k],EPS*s)
                    self.assertIs(x["prev"],y["prev"])
                    self.assertIs(x["ids"],y["ids"])
        self.assertEqual(int(x["robot"].count_nonzero()),0)
