import unittest
import numpy as np
from trajectory04 import Project,DIMS,SCALE,ACC,HI,LO,XYZ,G,EDGE

class TestWholeBlock(unittest.TestCase):
    def test_reversal_and_bounds(self):
        project=Project()
        rng=np.random.default_rng(451)
        sent=[np.zeros((2,8))]
        for k in range(90):
            x=rng.uniform(-.25,.25,(5,14))
            if k%3:
                x[-1,DIMS]=HI if k%3==1 else LO
            y,_=project(x)
            steps=y[:,DIMS].astype(float)
            self.assertTrue((steps>=LO).all() and (steps<=HI).all())
            v=np.diff(np.vstack([sent[-1][-1],steps]),axis=0)
            self.assertTrue((abs(v[[0,-1]])<=EDGE+1e-6).all())
            self.assertTrue(((v.min(0)>=-1e-6)|(v.max(0)<=1e-6)).all())
            sent.append(steps)
        seq=np.vstack(sent)
        self.assertTrue((np.abs(np.diff(seq,axis=0))<=SCALE+1e-6).all())
        self.assertTrue((np.abs(np.diff(seq,n=2,axis=0))<=ACC+1e-6).all())

    def test_actor_interior_matters(self):
        slow,fast=np.zeros((2,5,14))
        fast[:,0]=.048
        slow[-1,0]=.048
        a=Project()(slow)[0]
        b=Project()(fast)[0]
        np.testing.assert_array_equal(a[-1],b[-1])
        self.assertGreater(abs(a-b).max(),.0002)

    def test_invalid(self):
        for inp in (np.zeros((4,14)),np.full((5,14),np.nan)):
            with self.assertRaises(ValueError):
                Project()(inp)

    def test_normalized_isaac_bounds(self):
        low=np.array([-.25,-.25,-.20,0.]*2)
        high=np.array([.25,.25,.20,3.]*2)
        start=np.zeros(8)
        start[G]=[2.8,.2]
        p=Project(low,high,start)
        for _ in range(6):
            cmd,_=p(np.full((5,14),4.))
            self.assertTrue((cmd[:,DIMS]<=high+1e-6).all())
        np.testing.assert_allclose(cmd[-1,DIMS],high,atol=1e-6)
        with self.assertRaises(ValueError):
            Project(low,high,start+1)
