"""Factorial interventions must not alter targets, issue histories or control rights silently."""
import unittest
import importlib.util
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("torch") and Path("cache/v056/reference90").is_dir(),"pinned A10")
class Training(unittest.TestCase):
    def setUp(self):
        import torch
        import actor97 as a
        self.a,self.t=a,torch
        torch.set_num_threads(2)
        torch.manual_seed(73)
        self.beta=torch.randn(2,163,5,35)*.005
        self.stats=dict(mean=torch.zeros(14),std=torch.ones(14)*.1,
                        absolute_mean=torch.zeros(14),absolute_std=torch.ones(14))
        self.data=dict(robot=torch.randn(2,114,5,28),prev=torch.randn(2,114,5,14),
            views=torch.randn(2,114,3,384),goals=torch.rand(2,114,2,4),
            skills=torch.randint(0,5,(2,114,2)),ids=torch.randint(0,163,(2,114,2)),
            y=torch.randn(2,114,5,14)*.1)
        self.s=a.sequence(self.data,[[0,0],[1,106]])
        self.x={k:self.s[k][:,0].clone() for k in a.ds.INPUT}

    def model(self,g):
        return self.a.create(g,3072,self.beta,self.stats)

    def test_no_future_or_cross_row(self):
        m=self.model("Full").eval()
        t=self.t
        with t.inference_mode():
            y,base,mu=m.predict_packet(self.x)
            with self.assertRaises(AssertionError):
                m.predict_packet(dict(self.x,next_views=self.x["views"]))
            z=m.state(self.s)
            for k in ("views","robot","y"):
                self.s[k][:,1:]+=10
            t.testing.assert_close(z[:,0],m.state(self.s)[:,0])
            t.testing.assert_close(z[:,0],m.state(self.x))
            first={k:v[:1] for k,v in self.x.items()}
            t.testing.assert_close(y[:1],m.predict_packet(first)[0])
            self.assertEqual(y.shape,(2,5,14))
            a,b,_,plan,i=self.a.step(m,self.x,None,"one")
            t.testing.assert_close(a,y)
            t.testing.assert_close(plan[:,0],mu)
            self.assertEqual(int(plan[:,1:].count_nonzero()),0)
            self.assertTrue(self.s["valid_goal"][0].all())
            self.assertEqual(self.s["valid_goal"][1].tolist(),[True]*5+[False]*2)

    def test_one_factor_and_reference(self):
        a,t=self.a,self.t
        base=self.model("C101")
        for key,n in (("mean","C001"),("issued","C111"),("predicted","C100"),("motion","Full")):
            other=self.model(n)
            self.assertEqual([k for k in base.opts if base.opts[k]!=other.opts[k]],[key])
            with t.inference_mode():
                x1,b1,u=base.predict_packet(self.x)
                x2,b2,v=other.predict_packet(self.x)
                t.testing.assert_close(u,v)
                if key=="issued":
                    shift=(self.x["robot"][:,-1:,:14]-self.x["prev"][:,-1:])*u.new_tensor(a.ds.SCALE)
                    shift*=u.new_tensor([.75,.75,.75,0.,0.,0.,0.]*2)
                    t.testing.assert_close(b1-b2,shift.expand_as(b1))
                else:
                    t.testing.assert_close(x1,x2)

    def test_only_requested_gradients(self):
        t=self.t
        for n in (*self.a.AUX,"C100"):
            m=self.model(n)
            loss,k=m.objective(self.s)
            self.assertEqual("local" in k,m.opts["local"])
            self.assertEqual("forward" in k,m.opts["forward"])
            actor_path=t.autograd.grad(k["goal"],list(m.goal.parameters()),allow_unused=True,retain_graph=True)
            self.assertEqual(any(v is not None and v.abs().sum()>0 for v in actor_path),m.opts["predicted"])
            loss.backward()
            def active(module):
                return any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters())
            self.assertTrue(active(m.core.intent_actor) and active(m.camera))
            self.assertEqual(active(m.core.predictor),m.opts["forward"])
