import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from space53 import features,tools,action_label,decode,guard,FEATURES
from features53 import acquire

class TestSpace(unittest.TestCase):
    def test_both_representations(self):
        rng=np.random.default_rng(0)
        t=rng.uniform(-.3,.1,(20,3))
        y=rng.uniform(-1,1,(20,5,14))
        y[0,:,11]=np.pi/2
        for absolute in [True,False]:
            r=action_label(y,t,absolute)
            z=decode(r,t,absolute)
            np.testing.assert_allclose(tools(y[...,7:]),tools(z),rtol=0.,atol=3e-7)
    def test_target_equivariance(self):
        t=np.array([[.1,-.2,-.22]])
        out=np.zeros((1,5,7))
        diff=np.array([[0,.1,0]])
        a=tools(decode(out,t))
        b=tools(decode(out,t+diff))
        np.testing.assert_allclose((b-a)[0,:,1],.10)
        np.testing.assert_allclose(decode(out,t,True),decode(out,t+diff,True))
    def test_clock_and_colour(self):
        state=np.zeros((24,14))
        t=np.tile([.1,-.2,-.22],(24,1))
        x=features(np.arange(4,28),np.zeros(24),t,state)
        assert x.shape==(24,FEATURES)
        np.testing.assert_array_equal(x[:,:24],np.eye(24)*4.)
        np.testing.assert_array_equal(x[:,24:31].argmax(1),np.repeat(np.arange(7),[8,3,1,2,1,4,5]))
        with self.assertRaises(ValueError):features([3],[2],t[:1],state[:1])
    def test_median_visibility(self):
        h=np.zeros((4,3,2,3))
        self.assertIsNone(acquire(h,2))
        h[:3,2,0]=[.4,.7,.65]
        r=acquire(h,2)
        h[0,2,0,:2]=1.
        np.testing.assert_allclose(acquire(h,2),r)
        self.assertIsNone(acquire(h,0))
    def test_guard(self):
        obs=np.zeros(14)
        obs[-1]=1.92
        a=np.ones((5,14))
        blocked,l,_,n=guard(a,obs,np.zeros(3),False)
        assert n==5 and not l and np.all(blocked[:,13]==4.5)
        _,l,_,_=guard(a,obs,np.array([.154,0.,0.]),False)
        assert l
        held,l,_,_=guard(blocked,obs,np.zeros(3),l)
        np.testing.assert_allclose(held[:,13],2.05)
        np.testing.assert_allclose(held[:,:13],a[:,:13])
if __name__=='__main__':unittest.main()
