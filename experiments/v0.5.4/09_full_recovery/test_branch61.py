import unittest
import json
import numpy as np
from unittest.mock import patch
from types import SimpleNamespace
from live61 import Live61
from moves43 import pose
from study61 import FRESH, DEV
from actions60 import side
from refine61 import Refine61
from adaptive61 import Adaptive61
from test_retry61 import image
from outcomes61 import endpoint
from queue61 import REPLACE


class BranchTests(unittest.TestCase):
    def test_two_overlapping_targets(self):
        # Red u=28 can coincide with yellow u=0. The pending red risk must
        # not truncate any sensor history, even if yellow just started.
        for c in (0,1):
            a=object.__new__(Live61)
            a.checks=[[[],[],[]]]
            a.bases=[{}];a.moves=[{}]
            a.parts=[[SimpleNamespace(goal={0:[.21,-.1]}) for i in range(3)]]
            a.latest=np.asarray([[26,-1,82]])
            a.codes=np.zeros((1,3,1024))
            a.j=dict(op="finish")
            a.checks[0][c]=[{}]*28
            def row(k):
                return dict(checks=[dict(c=c,u=28+k,label='empty',trigger=False,recover=True),
                                    dict(c=c+1,u=k,label='held',trigger=False,recover=False)])
            with patch('live61.features',return_value=[0.]*32):
                e=a.choose(0,32+28*c,np.zeros(14),np.zeros(14),row(0))
                self.assertEqual(e['c'],c)
                self.assertEqual(len(a.checks[0][c+1]),1)
                a.moves[0][c]=object()
                self.assertIsNone(a.choose(0,33+28*c,np.zeros(14),np.zeros(14),row(1)))
                self.assertEqual(len(a.checks[0][c+1]),2)

    def test_design(self):
        self.assertEqual(len(set(FRESH+DEV)),160)
        self.assertEqual(len(FRESH),100)
        self.assertFalse(set(REPLACE).intersection(REPLACE.values()))
        self.assertEqual(len(set(REPLACE.values())),5)

    def test_profiles(self):
        home=np.r_[pose([-.07,.01],-.07,4.5,62.,0),pose([-.07,-.52],-.07,4.5,62.,0)]
        for c in range(3):
            for u in range(23,33):
                for ch in (3,4,5):
                    q=4+u+c*28
                    r=Refine61(ch,c,q,home,home,[.215,-.25],home[side(c)],'empty',dict(isolated=True))
                    cmd=np.tile(home,(5,1))
                    for k in range(5):
                        cmd,n,m=r.step(q+k,[image(c)],cmd[-1],cmd,home)
                    json.dumps([n,m],allow_nan=False)
                    self.assertTrue(np.isfinite(r.motion).all())
                    self.assertEqual(sum(r.lengths)*.2,len(r.motion))
                    self.assertTrue(r.target)
                    self.assertLessEqual(r.cost,((60 if c==0 else 118)-q)*5)

    def test_deployed_profiles(self):
        home=np.r_[pose([-.07,.01],-.07,4.5,62.,0),pose([-.07,-.52],-.07,4.5,62.,0)]
        rgb=np.zeros((720,1280,3),np.uint8)
        for c in range(3):
            for u in range(23,33):
                for ch in (3,4,5):
                    q=4+28*c+u
                    r=Adaptive61(ch,c,q,home,home,[.215,-.25],home[side(c)],'empty',{})
                    cmd=np.tile(home,(5,1))
                    for k in range(5):
                        r.observe(rgb)
                        cmd,n,m=r.step(q+k,[image(c)],cmd[-1],cmd,home)
                        if k and c==1 and ch>=4:self.assertIsNone(r.front)
                    self.assertTrue(r.target)
                    self.assertTrue(np.isfinite(r.motion).all())
                    self.assertEqual(sum(r.lengths)*.2,len(r.motion))
                    self.assertEqual(r.switched,c==2 and ch==5)
                    self.assertLessEqual(r.cost,((60 if c==0 else 118)-q)*5)
                    json.dumps([n,m],allow_nan=False)

    def test_isolated_landing(self):
        from landing61 import Landing61
        with patch(__name__+'.Refine61',Landing61):
            self.test_profiles()

    def test_endpoint(self):
        arm=np.zeros((25,14));arm[:,[6,13]]=4.5
        arm[:,7]=.5
        obj=np.zeros((25,6,13));obj[:,:,3]=1
        obj[:,:,0]=.25
        names=['red_brick','yellow_brick','green_brick','pink_paper','yellow_paper','green_paper']
        score=lambda:endpoint(arm,obj,names,arm[0],[1,0,1])
        self.assertTrue(score()['passed'])
        arm[-1,1]=.09
        self.assertEqual(score()['count'],3)
        self.assertFalse(score()['home'])
        self.assertFalse(score()['passed'])
        arm[-1,1]=0
        obj[-1,1,0]+=.007
        self.assertEqual(score()['count'],2)
        self.assertFalse(score()['passed'])


if __name__=='__main__':unittest.main()
