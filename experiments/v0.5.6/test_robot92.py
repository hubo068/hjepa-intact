"""Tests for the deployment boundary, hand bridge and sharing interventions."""
import importlib.util
from pathlib import Path
import unittest
import original90


@unittest.skipUnless(importlib.util.find_spec("torch") and original90.AUTHOR.exists(),"requires pinned A10 modules")
class RobotTests(unittest.TestCase):
    def setUp(self):
        import torch
        import robot92 as r
        self.r=r
        self.t=torch
        torch.set_num_threads(2)
        torch.manual_seed(421)
        self.x=dict(robot=torch.randn(2,5,28),prev=torch.randn(2,5,14),views=torch.randn(2,3,384),
                    ids=torch.randint(0,163,(2,2)),skills=torch.randint(0,5,(2,2)),goals=torch.randn(2,2,4))
        self.stats={k:torch.rand(14)+.05 for k in ("std","mean","absolute_std","absolute_mean")}

    def model(self,name):
        return self.r.model92(name,3072,self.t.zeros(2,163,5,35),self.stats).eval()

    def test_sharing(self):
        count=lambda m:sum(p.numel() for p in m.parameters())
        m=self.model("Hand")
        self.assertFalse(hasattr(m,"local"))
        size=count(m.core.intent_actor)
        for name in ("TwoHeads","Matched","Separate"):
            n=self.model(name)
            self.assertFalse(set(n.core.intent_actor.parameters())&set(n.local.parameters()))
            if name=="TwoHeads":
                self.assertEqual(count(n.local),count(m.core.intent_actor.net[-1]))
            elif name=="Matched":
                self.assertLess(abs(2*count(n.local)/size-1),.003)
            else:
                self.assertEqual(count(n.local),size)

    def test_causality_and_reuse(self):
        t,r,x=self.t,self.r,self.x
        m=self.model("Hand")
        with self.assertRaises(AssertionError):
            r.step92(m,dict(x,next_views=x["views"]),None,"one")
        y,base,c,p,i=r.step92(m,x,None,"two")
        a,b,d,q,k=r.step92(m,x,None,"copy")
        t.testing.assert_close(a,y)
        t.testing.assert_close(p[:,0],q[:,0])
        self.assertGreater(float((p[:,1]-q[:,1]).abs().max()),0)
        y2,b2,n,plan,j=r.step92(m,dict(x,robot=x["robot"]+1),c,"two")
        self.assertEqual((i,k,j),(0,0,1))
        self.assertIsNone(n["queued"])
        self.assertIs(plan,p)
        t.testing.assert_close(y2,b2+r.ds.decode91(p[:,1].reshape(2,5,14),self.stats))
        self.assertFalse(t.equal(base,b2))

    def test_error_channel_and_unit(self):
        t,r,x=self.t,self.r,self.x
        alt={**x,"robot":x["robot"].clone()}
        alt["robot"][...,14:]+=2
        for name in ("Hand","NoError"):
            m=self.model(name)
            self.assertEqual(t.equal(m.state(x),m.state(alt)),name=="NoError")
        m=self.model("Split")
        from net65 import UNIT
        t.testing.assert_close(m.unit,t.tensor(UNIT*2))
        t.testing.assert_close(m(**x)[4],r.ds.hand25(x,m.beta))
