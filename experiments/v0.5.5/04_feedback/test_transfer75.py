"""Metadata, pairing, motion proxies and metric tests without private demos or CUDA."""
import copy
import importlib.util
import unittest

import numpy as np
import transfer75 as X


class TransferTests(unittest.TestCase):
    def test_split_and_nested_target_exposure(self):
        sp=X.T.partition(1)
        six=X.tracks(sp,6)
        self.assertEqual(len(six),6)
        self.assertTrue(set(six)<set(X.tracks(sp,48)))
        self.assertEqual(len({6*i//sp["n"] for i in six}),6)
        bad=copy.deepcopy(sp)
        bad["dev"][2]=sp["partitions"]["test"][0]
        with self.assertRaises(ValueError):
            X.tracks(bad,6)

    def test_same_schedule_per_model(self):
        d=dict(ep=np.repeat([3,9,10],4),t=np.tile(np.arange(5,25,5),3),task=np.full(12,2))
        x=X.sample(d,7501)
        self.assertEqual(x.shape,(180,32))
        self.assertEqual(X.schedule_hash(d,x),X.schedule_hash(d,X.sample(d,7501)))
        self.assertNotEqual(X.schedule_hash(d,x),X.schedule_hash(d,X.sample(d,7503)))
        self.assertEqual(set(np.unique(d["ep"][x])),{3,9,10})

    def test_masks_and_error(self):
        start=np.zeros((2,14))
        prior=start.copy()
        prior[0,2]=.009
        gt=np.zeros((2,5,14))
        gt[0,:,2]=.012
        gt[1,:,9]=-.014
        gt[1,:,13]=.6
        idx=X.motion_masks(start,prior,gt)
        self.assertEqual([int(idx[k].sum()) for k in ("turn","up","down","close")],[1,1,1,1])
        d=dict(task=np.full(2,1),ep=np.array([1,2]),t=np.full(2,5),raw=gt,s0=start,state_seq=prior[:,None])
        norm=dict(sm=np.zeros(14),ss=np.ones(14),am=np.zeros(14),astd=np.ones(14),rep="R2")
        s=X.score(d,norm,np.zeros_like(gt))
        np.testing.assert_allclose(s["xyz_mm"],[6,7])
        self.assertEqual(s["skills"]["close"]["jaw"],.6)
        self.assertIsNone(s["skills"]["open"]["xyz_mm"])
        with self.assertRaises(ValueError):
            X.score(d,norm,gt[...,7:])

    def test_exact_track_pairing_and_multiplicity(self):
        x=X.paired(np.ones((3,12)))
        y=X.paired(np.zeros((3,12)))
        self.assertEqual(x["p"],2/4096)
        self.assertEqual(y["p"],1.)
        X.holm(dict(x=x,y=y))
        self.assertEqual(x["holm"],4/4096)
        with self.assertRaises(ValueError):
            X.paired(np.zeros((1,36)))

    @unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch required")
    def test_actor_reset_control(self):
        from actor62 import Motion,INPUTS
        import torch
        self.assertEqual(INPUTS,X.OBS)
        torch.manual_seed(35)
        source=Motion()
        models=[X.init_model(1,g,7501,source.state_dict()) for g in X.GROUPS]
        scratch,reset,transfer=models
        self.assertEqual(X.actor_hash(scratch),X.actor_hash(reset))
        self.assertEqual(X.actor_hash(transfer),X.actor_hash(source))
        self.assertNotEqual(X.actor_hash(reset),X.actor_hash(source))
        for m in models:
            self.assertTrue(torch.equal(m.tasks.weight[1],m.tasks.weight[0]))
        for k,v in reset.state_dict().items():
            if not k.startswith("control.actor."):
                self.assertTrue(torch.equal(v,transfer.state_dict()[k]))
