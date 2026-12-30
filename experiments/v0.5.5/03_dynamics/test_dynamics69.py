"""Functional checks for input isolation and independent gradients."""
import unittest
import numpy as np
import torch

from control68 import condition,Stage,Driver,VARIANTS
from net65 import INPUT
from dynamics69 import Dynamics
from dataset69 import indices


def sample(n):
    r=lambda *s: torch.randn(n,*s)
    ids=torch.tensor([[75,9],[0,125]],dtype=torch.long).repeat(n//2,1)
    x=dict(robot=r(5,28),prev=r(5,14),views=r(3,384),ids=ids,
           skills=torch.ones_like(ids),goals=r(2,4),y=r(5,14),
           teach=torch.ones(n,2),next_views=r(3,384),far_views=r(3,384),
           next_valid=torch.ones(n),far_valid=torch.ones(n),next_robot=r(5,28),
           object_future=r(2,2,6))
    for k in ("object_valid","object_risk","object_hold","object_lost"):
        x[k]=torch.ones(n,2,2)
    return x


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_input_contract(self):
        b=sample(4)
        for name in ("Sense","Soft","Free"):
            m=Driver(name).eval()
            m.beta.normal_()
            x={k:b[k] for k in INPUT}
            before=m(**x)[0]
            x["ids"]=torch.where(x["ids"]!=0,x["ids"]+4,0)
            x["skills"]+=2
            torch.testing.assert_close(m(**x)[0],before,rtol=0.,atol=0.)
        self.assertFalse(set(INPUT)&{"next_views","object_future","next_robot","y"})

    def test_scale_and_origin(self):
        b=sample(4)
        y={k:b[k] for k in INPUT}
        for v in ("RefN","RefW","AbsN","AbsW","Blend","Delta","Coarse","Free"):
            net=Driver(v)
            net.beta.normal_()
            m,raw,_,_,ref=net(**y)
            torch.testing.assert_close(m,ref+net.unit*raw)
            if v.startswith("Abs"):
                self.assertFalse(ref.count_nonzero())
            if v in ("Delta","Free","Coarse"):
                torch.testing.assert_close(ref[:,0],b["prev"][:,-1]*net.scale)

    def test_auxiliary_gradients(self):
        b=sample(132)
        for g in ("BC","I00","Fwd","Inv","Split","Blind","Clean"):
            model=Dynamics("Mostly",g)
            loss,terms=model.objective(b)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            def active(m):
                return any(p.grad is not None and p.grad.abs().sum()>0 for p in m.parameters())
            self.assertTrue(active(model.fuse))
            self.assertTrue(active(model.control.action_encoder))
            self.assertTrue(active(model.bc if g=="BC" else model.control.actor))
            self.assertEqual(active(model.control.layers),g in ("Fwd","Split","Blind","Clean"))
            self.assertEqual(active(model.outcome),g in ("Fwd","Split","Clean"))
            if g!="BC":
                self.assertEqual(active(model.inverse),g in ("Inv","Split","Blind","Clean"))

    def test_inverse_no_future_state(self):
        b=sample(132)
        net=Dynamics("RefN","Inv")
        t=net.objective(b)[1]
        b["next_robot"]+=100.
        b["object_future"]+=100.
        b["y"][128:]+=100.
        values=net.objective(b)[1]
        for k,v in t.items():
            torch.testing.assert_close(v,values[k],rtol=0.,atol=0.)

    def test_draws(self):
        d=dict(teach=np.ones((4,114,2),bool),fix=np.zeros((4,114),bool),
               object_lost=np.zeros((4,114,2,2),bool))
        d["fix"][2:]=True
        d["teach"][2:,:30]=False
        d["object_lost"][3,8,0,0]=True
        a,h=indices(d,681,steps=20)
        b,_=indices(d,681,steps=20,corrections=False)
        self.assertTrue((a[:,:112]<228).all())
        self.assertTrue((a[:,112:128]>=258).all())
        self.assertTrue((b[:,:128]<228).all())
        np.testing.assert_array_equal(a[:,128:],b[:,128:])
        self.assertTrue((a[:,-8:]==350).all())
        self.assertEqual(indices(d,681,steps=20)[1],h)


if __name__=="__main__":
    unittest.main()
