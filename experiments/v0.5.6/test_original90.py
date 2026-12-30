import unittest
from types import SimpleNamespace
import torch
import original90 as o


class TestOriginal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(3072)
        cls.m=o.build90(10,False).eval()

    def test_boundaries_and_law(self):
        m=self.m
        z=torch.randn(3,8,192,requires_grad=True)
        local,goal=o.intents90(z)
        for t in range(7):
            dl=torch.autograd.grad(local[:,t].sum(),z,retain_graph=True)[0]
            dg=torch.autograd.grad(goal[:,t].sum(),z,retain_graph=True)[0]
            self.assertTrue((dl[:,t+1]==1).all() and (dg[:,t]==-1).all() and (dg[:,-1]==0).all())
        a,p=torch.randn(2,3,7,10)
        calls=[]
        h=m.intent_actor.register_forward_hook(lambda mod,x,y:calls.append((id(mod),len(x[0]))))
        torch.manual_seed(11)
        loss,terms=o.objective90(m,z,a,p)
        h.remove()
        self.assertEqual(calls,[(id(m.intent_actor),42)])
        self.assertTrue(torch.isfinite(loss))
        r=o.reference90()
        cfg=SimpleNamespace(loss=SimpleNamespace(intent=SimpleNamespace(local_weight=.1,goal_weight=.05)))
        intent=r.paired_intent_action_loss(m,z,p,a,cfg)
        pa=m.action_encoder(torch.cat([a,a[:,:1]],dim=1))
        pred=r.predict_adjacent_latents(m,z,pa,3)
        expected=(pred-z[:,1:]).square().mean()+intent["intent_loss"]
        torch.manual_seed(11)
        expected=expected+.02*m.sigreg(z.transpose(0,1))
        torch.testing.assert_close(loss,expected)
        for key in ("local","goal"):
            torch.testing.assert_close(terms[key],intent[key+"_nll"])
        for v in (z,m.intent_actor.net[0].weight,m.action_encoder.patch_embed.weight):
            ga,gb=[torch.autograd.grad(l,v,retain_graph=True)[0] for l in (loss,expected)]
            torch.testing.assert_close(ga,gb,atol=2.e-6,rtol=5.e-5)
        self.assertTrue(torch.autograd.grad(terms["forward"],z)[0][:,-1].abs().sum()>0)
        for i in range(7):
            k=slice(max(i-2,0),i+1)
            torch.testing.assert_close(pred[:,i],m.predict(z[:,k],pa[:,k])[:,-1],atol=2.e-6,rtol=2.e-5)

    @torch.inference_mode()
    def test_rollout(self):
        m=self.m
        z,g=torch.randn(2,4,192)
        p=torch.randn(4,10)
        events=[]
        a=m.predictor.register_forward_pre_hook(lambda mod,x:events.append(x[0].size(1)))
        b=m.intent_actor.net.register_forward_pre_hook(lambda mod,x:events.append("actor"))
        act,state=o.direct90(m,z,g,p)
        a.remove()
        b.remove()
        self.assertEqual(events,["actor",1,"actor",2,"actor",3,"actor",3,"actor",3])
        hist,cmd=z[:,None],p[:,None]
        for i in range(5):
            y=hist[:,-1]
            expected=m.intent_actor.action_mean(y,g-y,m.action_encoder(cmd[:,-1:])[:,-1])
            torch.testing.assert_close(act[:,i],expected)
            hist,cmd=m.rollout_one_step(hist,expected,cmd,3)
            torch.testing.assert_close(state[:,i],hist[:,-1])
        alt=o.direct90(m,z,g,p,"permute")[0]
        torch.testing.assert_close(alt[:,0],act[:,0])
        self.assertGreater(float((alt[:,1:]-act[:,1:]).abs().max()),.001)

    def test_history(self):
        v=torch.zeros(3,5,2)
        mean=torch.tensor([1.,2.])
        out=o.advance90(v,torch.ones(3,2,2)*4,mean,2.)
        torch.testing.assert_close(out[0,:,0],torch.tensor([-.5,-.5,-.5,1.5,1.5]))
        torch.testing.assert_close(out[0,:,1],torch.tensor([-1.,-1.,-1.,1.,1.]))
