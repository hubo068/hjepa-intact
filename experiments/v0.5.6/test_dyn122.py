"""CPU fixtures for the VIII shared spatial actor. No rollouts or training updates."""
from importlib.util import find_spec
import json
from pathlib import Path
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("torch") and Path("cache/v056/reference90").is_dir(),
                     "requires torch and pinned original INTACT on A10")
class SpatialActor(unittest.TestCase):
    def setUp(self):
        import torch
        import dyn122 as d
        self.t, self.d = torch, d
        torch.set_num_threads(2)
        torch.manual_seed(122)
        data = dict(robot=torch.randn(2,114,5,28), prev=torch.rand(2,114,5,14),
                    views=torch.randn(2,114,3,384), goals=torch.rand(2,114,2,4),
                    skills=torch.randint(0,5,(2,114,2)), ids=torch.randint(0,163,(2,114,2)),
                    y=torch.rand(2,114,5,14))
        self.beta = torch.randn(2,163,5,35)*.004
        self.seq = d.sequence(data,[[0,0],[1,106]])
        self.x = {k:self.seq[k][:,0] for k in d.ds.INPUT}
        ref = .5*(d.ds.hand25(data,self.beta) + d.hand_pose(data).flatten(-2).unsqueeze(-2))
        self.stats = d.ds._moments(data["y"],ref)

    def model(self,g):
        return self.d.create(g,3072,self.beta,self.stats).eval()

    def test_no_bypass_and_external_goal(self):
        t, d = self.t,self.d
        x = self.x
        for g in ("BC","I11"):
            m = self.model(g).requires_grad_(False)
            z = m.state(x)
            target = m.target(z,x).clone().requires_grad_()
            a,ref,raw = m.predict_packet(x)
            b,_,_ = m.predict_packet(x,goal=target)
            t.testing.assert_close(a,b)
            self.assertEqual(tuple(b.shape),(2,5,14))
            self.assertEqual(tuple(raw.shape),(2,70))
            t.testing.assert_close(a,ref+raw.reshape_as(a)*m.norm_std+m.norm_mean,atol=2.e-6,rtol=0.)
            self.assertGreater(t.autograd.grad(b.square().mean(),target)[0].norm().item(),0.)
            self.assertFalse(any(p.grad is not None for p in m.parameters()))
            with patch.object(m.core.intent_actor,"action_mean",return_value=t.zeros(4,105)):
                t.testing.assert_close(m.predict_packet(x)[0],ref,atol=0.,rtol=0.)
            with self.assertRaises(ValueError):
                m.predict_packet(dict(x,next_views=x["views"]))
            with self.assertRaises(ValueError):
                m.predict_packet(x,goal=target[0])

    def test_spatial_basis_and_active_mask(self):
        t,d = self.t,self.d
        x = dict(self.x,ids=t.tensor([[1,0],[0,1]]))
        hand = d.hand_pose(x)
        coeff = t.zeros(2,2,5,21)
        coeff[...,14:16] = 1.
        y = d.affine(coeff,x,hand)
        delta = dict(x,goals=x["goals"].clone())
        delta["goals"][...,0] += .02
        effect = d.affine(coeff,delta,hand)-y
        wanted = t.zeros_like(y)
        wanted[0,:,0] = .4
        wanted[1,:,7] = .4
        t.testing.assert_close(effect,wanted,atol=5.e-6,rtol=0.)

    def test_matched_training_targets_and_gradient_routes(self):
        import dyn116
        t,d = self.t,self.d
        bc = self.model("BC")
        noise = t.randn(2,7,2,7)*.006
        loss,terms = bc.objective(self.seq,noise)
        self.assertEqual(set(terms),{"goal"})
        self.assertEqual(self.seq["valid_goal"][1].tolist(),[True]*5+[False]*2)
        partial = {k:v[:,:7] for k,v in self.seq.items()}
        t.testing.assert_close(bc.objective(partial,noise)[0],loss)
        for g in d.GROUPS:
            m = self.model(g)
            t.testing.assert_close(bc.state_dict(),m.state_dict(),rtol=0.,atol=0.)
            total,v = m.objective(self.seq,noise)
            self.assertEqual("forward" in v,g in ("I10","I11"))
            self.assertEqual("local" in v,g in ("I01","I11"))
            self.assertEqual("adapter" in v,g!="BC")
            t.testing.assert_close(v["goal"],loss)
            expected = loss + .05*v.get("adapter",0.) + .02*v.get("sig",0.)
            expected = expected + .1*(v.get("forward",0.)+v.get("local",0.))
            t.testing.assert_close(total,expected)
            probe = dyn116.pilot(m,self.seq)
            json.dumps(probe,allow_nan=False)
            if probe["inverse"]:
                iv = probe["inverse"]
                self.assertGreater(iv["views_l1"],0.)
                for field in ("prev_l1","tracking_l1","measured_l1","perturb_loss"):
                    self.assertEqual(iv[field],0.)
            total.backward()
            self.assertGreater(m.clock.weight.grad.norm().item(),0.)
            self.assertGreater(m.arm.weight.grad.norm().item(),0.)
            self.assertGreater(m.skill.weight.grad.norm().item(),0.)

    def test_checkpoint_identity(self):
        t,d = self.t,self.d
        m = self.model("I10")
        ck = dict(version=d.VERSION,alpha=d.ALPHA,name=m.name,seed=3072,model=m.state_dict(),
                  beta=self.beta,stats=self.stats)
        with patch.object(t,"load",return_value=ck):
            restored = d.restore("fixture",expected=("I10",3072))
            t.testing.assert_close(m.predict_packet(self.x)[0],restored.predict_packet(self.x)[0])
            with self.assertRaises(ValueError):
                d.restore("fixture",expected=("I10",3073))
            with self.assertRaises(ValueError):
                d.restore("fixture",expected=("I11",3072))
            ck["alpha"] = .25
            with self.assertRaises(ValueError):
                d.restore("fixture")
