"""CPU tests for timing, isolation, geometry and outcome semantics."""
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

import mt128live as a
import mt128audit as r


def fixture():
    norm = dict(sm=np.zeros(14),ss=np.ones(14),am=np.zeros(14),astd=np.ones(14),anchor=np.zeros(14))
    states=np.zeros((25,2,14))
    states[...,6]=4.5
    states[...,13]=1.9
    states[...,0]=np.arange(25)[:,None]/1000
    sent=states.copy()
    sent[...,0]+=.001
    views=np.broadcast_to(np.arange(6)[:,None,None,None],(6,2,3,384)).copy()
    return norm,states,sent,views


class Port(unittest.TestCase):
    def test_first_termination_keeps_failure(self):
        hit=np.arange(590)==15
        for step,success in [(2,False),(15,False),(20,True),(None,True)]:
            drop=[] if step is None else np.arange(590)==step
            row=r.termination(hit,drop,dict(proxy=True,strict=None))
            self.assertEqual(row["native"],success)
            self.assertTrue(row["native_any"] and row["proxy_raw"])
            self.assertEqual(row["proxy"],step is None)
            self.assertEqual(row["drop_at"],None if step is None else step+1)
            self.assertIsNone(row["strict"])
        row=r.termination([],[],dict(proxy=False,strict=False))
        self.assertFalse(row["native"] or row["proxy"] or row["dropped"])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"needs torch")
    def test_drop_uses_original_signal_without_reset(self):
        import torch
        def original(env,cut):
            return env<cut
        cfg=SimpleNamespace(func=original)
        mgr=SimpleNamespace(active_terms=["any_object_dropped"],get_term_cfg=lambda k:cfg,
                            set_term_cfg=lambda k,c:None)
        drop=a.DropTrace(mgr)
        for _ in range(590):
            self.assertFalse(cfg.func(torch.arange(10),cut=1).any())
        drop.close()
        self.assertIs(cfg.func,original)
        self.assertEqual(drop.array().shape,(590,10))
        self.assertTrue(drop.array()[:,0].all())
        self.assertFalse(drop.array()[:,1:].any())

    def test_no_future_or_hidden_labels(self):
        n,s,c,v=fixture()
        x,origin,sim=a.inputs(20,s,c,v,n,2)
        self.assertEqual(set(x),set(a.m.X.OBS))
        self.assertTrue((x["task"]==2).all())
        self.assertEqual(x["dino_seq"][0,:,0,0].tolist(),[2,3,3,3,4])
        np.testing.assert_allclose(x["state_seq"][0,:,0],-a.LAG/1000,atol=1e-7)
        np.testing.assert_allclose(x["tracking"][...,0],.001,atol=1e-7)
        np.testing.assert_allclose(origin[:,[6,13]],[[2.8,1.52]]*2,atol=1e-6)
        np.testing.assert_array_equal(sim,s[19])
        s[20:]=c[20:]=np.nan
        v[5:]=123
        y,_,_=a.inputs(20,s,c,v,n,2)
        for k in x:
            np.testing.assert_array_equal(y[k],x[k])
        with self.assertRaises(ValueError):
            a.inputs(20,s[:18],c,v,n,2)

    def test_action_clock_and_jaw(self):
        n,s,c,v=fixture()
        _,origin,sim=a.inputs(20,s,c,v,n,0)
        mu=np.zeros((2,5,14))
        mu[...,0]=np.arange(1,6)/1000
        mu[...,6]=1.52
        mu[...,13]=2.8
        raw,plan,request=a.decode(mu,origin,sim,n)
        np.testing.assert_allclose(plan[...,6],1.9,atol=1e-6)
        np.testing.assert_allclose(plan[...,13],4.5,atol=1e-6)
        np.testing.assert_allclose(request[0,:,0]-sim[0,0],np.arange(1,6)/1500,atol=1e-6)
        mu[:,4,0]=.10
        _,alt,replan=a.decode(mu,origin,sim,n)
        self.assertFalse(np.allclose(alt,plan))
        np.testing.assert_array_equal(request,replan)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            a.T.write(d/"norm.json",{})
            weights={}
            for g in a.m.KINDS:
                for i in range(3):
                    k=a.m.key(a.SEED,48,g,i)
                    file=d/(k+".pt")
                    file.write_bytes(k.encode())
                    weights[k]=dict(sha=a.T.sha(file),seed=a.SEED,group=g,tasks=list(a.m.TASKS))
            a.T.write(d/"fit.json",dict(norm=a.T.sha(d/"norm.json"),models=weights))
            dev,pair=[a.jobs(t,d) for t in a.STAGES]
            self.assertEqual((len(dev),len(pair)),(3,12))
            self.assertEqual(len({s for j in dev+pair for s in j["seeds"]}),60)
            self.assertEqual(len({j["run"] for j in dev+pair}),15)
            (d/(pair[0]["key"]+".pt")).write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                a.jobs("pair",d)

    def test_contact_is_not_order(self):
        forces=np.zeros((590,3))
        forces[[25,30,35],[2,0,1]]=1.1
        result=r.buttons(forces,np.arange(590)>=35,np.ones((590,2),bool))
        self.assertTrue(result["proxy"] and result["native_agrees"])
        self.assertEqual(result["contacts"],[2,0,1])
        self.assertIsNone(result["strict"])
        self.assertIsNone(result["order_ok"])
        forces[45,1]=2.
        self.assertFalse(r.buttons(forces,np.arange(590)>=35,np.ones((590,2)))["proxy"])

    @unittest.skipUnless(importlib.util.find_spec("scipy"),"requires scipy")
    def test_no_motion_no_transfer(self):
        arms=np.zeros((590,14))
        arms[:,[6,13]]=4.5
        objects={k:np.zeros((590,10)) for k in ("apple","banana","pear","platform_pink","bread")}
        for obj in objects.values():
            obj[:,6]=1.
        meta=dict(basket="platform_pink",targets=["apple","banana","pear"])
        row=r.fruits(arms,objects,np.ones(590,bool),np.ones((590,2)),meta)
        self.assertTrue(row["native_agrees"])
        self.assertFalse(row["proxy"])
        self.assertFalse(any(v["held"] for v in row["targets"].values()))

    @unittest.skipUnless(importlib.util.find_spec("scipy"),"requires scipy")
    def test_native(self):
        native=np.zeros((590,10,16))
        native[:,:,[6,14]]=1.
        command=np.zeros((590,10,14))
        base=np.zeros((590,10,3))
        np.testing.assert_array_equal(r.native_error(native,command,base),0.)
        command[400,2,8]=.1
        with self.assertRaises(ValueError):
            r.native_error(native,command,base)
