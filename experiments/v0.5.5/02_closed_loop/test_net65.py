import unittest
import numpy as np
import torch

from net65 import INPUT, METHODS, Policy, affine_fit
from sensor65 import tcp, wrist, signal, measurements, SPAN


def fixture(n=12):
    rng=np.random.default_rng(6565)
    ids,skills=map(np.stack,zip(*(signal(q) for q in range(4,118))))
    return dict(ids=np.tile(ids,(n,1,1)),skills=np.tile(skills,(n,1,1)),
                goals=rng.normal(0,.1,(n,114,2,4)),y=rng.normal(0,.2,(n,114,5,14)))


class TestPolicies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_codec(self):
        a=np.random.default_rng(1).normal(0,.2,(8,5,14))
        a[:,:,[6,13]]=np.array([4.5,1.9])
        np.testing.assert_allclose(wrist(tcp(a)),a,atol=1.e-7)
        x,b=measurements(a,a)
        np.testing.assert_allclose(x[...,14:],0)
        np.testing.assert_allclose(x[...,:14],b)

    def test_clock(self):
        d=fixture()
        for c in range(3):
            token=d["ids"][0,:,int(c!=1)]
            selected=token[(token>c*SPAN)&(token<=(c+1)*SPAN)]
            self.assertEqual(selected.tolist(),list(range(1+c*SPAN,1+(c+1)*SPAN)))
        self.assertTrue((signal(3)[0]==0).all())

    def test_affine_prediction(self):
        d=fixture()
        d["y"][...]=0
        d["y"][...,0]=d["goals"][:,:,0,0,None]
        d["y"][...,9]=d["goals"][:,:,1,3,None]+.1
        m=Policy("Affine")
        m.beta.copy_(torch.tensor(affine_fit(d)))
        y=m.reference(torch.tensor(d["ids"][0]),torch.tensor(d["goals"][0]).float()).numpy()
        np.testing.assert_allclose(y,d["y"][0],atol=.009)

    def test_prediction_and_auxiliary_paths(self):
        torch.manual_seed(22)
        d=fixture()
        b=dict(robot=torch.randn(5,5,28),prev=torch.randn(5,5,14),views=torch.randn(5,3,384))
        for k in ("ids","skills","goals","y"):
            x=torch.tensor(d[k][0,30:35])
            b[k]=x if x.dtype==torch.long else x.float()
        for key in ("next","far"):
            b[key+"_valid"]=torch.tensor([1.,1.,1.,0.,0.])
            for n in ("robot","views"):
                b[key+"_"+n]=torch.randn_like(b[n])
        for g in METHODS[1:]:
            m=Policy(g)
            x={k:b[k] for k in INPUT}
            y=m(**x)[0]
            self.assertEqual(y.shape,(5,5,14))
            other=m(**dict(x,goals=x["goals"]+.04))[0]
            self.assertEqual(torch.equal(y,other),g=="NoGoal")
            loss,log=m.objective(b)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertEqual(m.control.delta[-1].weight.grad is not None,g not in ("BC","I00","I01"))
            self.assertEqual("near" in log,g not in ("BC","I00","I10"))
            if hasattr(m,"inverse"):
                self.assertIsNotNone(m.inverse[-1].weight.grad)


if __name__ == "__main__":
    unittest.main()
