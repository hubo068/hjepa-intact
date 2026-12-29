import unittest
import numpy as np
import torch
from actor62 import Motion,INPUTS
from fit62 import draws


def synthetic():
    x=dict(task=torch.arange(6)%3,dino_seq=torch.randn(6,5,3,384),state_seq=torch.randn(6,5,14),
           time_seq=torch.arange(5).repeat(6,1)/20.,valid_seq=torch.ones(6,5,dtype=torch.bool),
           long_valid=torch.tensor([1,0,1,0,0,1]))
    for k in ('history','tracking','prev_action','action'):x[k]=torch.randn(6,5,14)
    for k in ('long','future'):
        x[k+'_dino']=torch.randn(6,3,384)
        x[k+'_state']=torch.randn(6,14)
    return x


class ActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(736)

    def test_inference_causality_and_clock(self):
        m=Motion().eval()
        b=synthetic()
        def get():
            return m(**{k:b[k] for k in INPUTS})
        x,sd,z,h=get()
        self.assertEqual(tuple(x.shape),(6,5,14))
        self.assertTrue((sd>=-5).all() and (sd<=2).all())
        val=m.control._distribution(z,m.goal(torch.cat((z,m.tasks(b["task"]),
            m.recent(torch.cat([b[n].flatten(1) for n in ("history","prev_action","tracking")],1)),
            torch.zeros(6,256),torch.cat((b["time_seq"]-.2,torch.ones(6,5),
                                         torch.tensor([.05,1.,1.]).repeat(6,1),torch.zeros(6,19)),1)),1)),h)[0]
        torch.testing.assert_close(x,val)
        for k in set(b)-set(INPUTS):b[k]=torch.zeros_like(b[k])
        torch.testing.assert_close(get()[0],x)
        b["task"]=(b["task"]+1)%3
        self.assertGreater((get()[0]-x).abs().max(),1.e-6)

    def test_auxiliary_gradients(self):
        b=synthetic()
        for fw,inv in [(False,False),(True,False),(False,True),(True,True)]:
            m=Motion()
            loss,parts=m.objective(b,fw,inv)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(m.control.delta[-1].weight.grad is not None,fw)
            self.assertEqual('goal' in parts,inv)
            self.assertEqual('local' in parts,inv)
            for p in (m.encoder.temporal[0].weight,m.control.action_encoder.weight,m.control.actor[-1].weight):
                self.assertGreater(p.grad.abs().sum(),0)

    def test_stages_and_heads(self):
        for i in range(1,5):
            m=Motion()
            m.stage(i)
            for part,s in [(m.goal,1),(m.control.actor,2),(m.control.action_encoder,3),
                           (m.encoder,4),(m.control.layers,4)]:
                self.assertEqual(all(p.requires_grad for p in part.parameters()),i>=s)
        for kind in ('bc','separate','adapt'):
            m=Motion(kind)
            flag=kind!='bc'
            loss,_=m.objective(synthetic(),flag,flag)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))

    def test_pairing(self):
        d=dict(task=np.repeat(np.arange(3),14),ep=np.tile(np.repeat([0,1],7),3),
               raw=np.random.default_rng(0).normal(size=(42,5,14)),s0=np.zeros((42,14)))
        idx=draws(d,6201)
        self.assertTrue(np.array_equal(idx,draws(d,6201)))
        other=draws({k:v[14:28] for k,v in d.items()},6201)
        np.testing.assert_array_equal(idx[:,32:64],other+14)


if __name__=='__main__':unittest.main()
