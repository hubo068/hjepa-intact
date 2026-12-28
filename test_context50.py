import unittest
import numpy as np
from context50 import Memory,vector,names,MODES
from plan50 import plan
from protocol50 import SEEDS


def observe(m,q,grip,z=0.,c=0):
    s=np.array([[.1,0.,z,0.,0.,0.,grip]]*2)
    s[1,2],s[1,6]=0.,4.5
    det=np.zeros((3,2,3))
    det[:,1]=[.7,.6,.8]
    w=np.zeros((2,3));w[0,c]=.8
    return m.observe(q,s,det,w,s)

class ContextTest(unittest.TestCase):
    def test_causal(self):
        one,two=Memory(),Memory()
        observe(one,0,4.5)
        observe(two,0,1.9)
        observe(one,1,1.9)
        observe(two,1,1.9)
        self.assertTrue(one.phase[1])
        self.assertFalse(two.phase[1])
        observe(one,2,1.9,.04)
        self.assertTrue(one.phase[2])
        ctx=one.context(0,1,'grasp')
        self.assertEqual(ctx['prev'][2],0)
        self.assertEqual(ctx['signal'][2][31:36],[0.,1.,0.,1.,0.])
        self.assertEqual(ctx['signal'][0][24:],[0.]*16)
        self.assertEqual(ctx['signal'][1][31:34],[1.,0.,0.])
        observe(one,3,4.5)
        self.assertTrue(one.phase[5])
        self.assertEqual(ctx['state'][2],.04)
        with self.assertRaises(ValueError):observe(one,5,4.5)

    def test_matched(self):
        act=np.arange(15).reshape(3,5)
        base=np.arange(36)
        for k in MODES:self.assertEqual(len(names(k)),len(vector(k,base,act)))
        np.testing.assert_equal(vector('noactor',base),vector('task',base,act)[:-5])
        self.assertEqual(len(set(SEEDS)),8)

    def test_plan(self):
        goals=np.zeros((3,2,2))
        goals[:,0]=[[.105,-.246],[.094,-.308],[.093,-.449]]
        self.assertEqual(plan(goals,False)[0].leg,'handoff')
        self.assertEqual(plan(goals,True)[0].leg,'red')
