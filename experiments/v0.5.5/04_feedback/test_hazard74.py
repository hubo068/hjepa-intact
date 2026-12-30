"""Isolated numerical tests. No simulator or real demonstrations required."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from metrics74 import platt,threshold,score,by_event


class MetricChecks(unittest.TestCase):
    def test_censored_grasp_never_changes_denominator(self):
        ids=np.zeros((1,114,2),int)
        ids[0,:5,1]=1
        risk=np.zeros((*ids.shape,2))
        risk[0,:2,1]=1
        y=np.zeros_like(risk)
        y[0,:2,1,1]=1
        y[0,1,1,0]=1
        p=np.zeros_like(y)
        p[0,0,1,1]=.7
        p[0,3,1,1]=.8
        d=dict(ids=ids,object_lost=y,object_risk=risk,seed=[11])
        ev=[dict(red=[30,50],green=[],yellow=[])]
        r=score(d,p,np.ones_like(ids),p>.5,ev)
        self.assertEqual(r["20"]["risk"]["fp"],0)
        self.assertEqual(r["20"]["risk"]["fn"],1)
        self.assertEqual(r["20"]["active"]["fp"],1)
        self.assertEqual(r["20"]["physical"]["warned"],1)
        self.assertEqual(r["20"]["physical"]["missed"],1)
        self.assertEqual(r["20"]["physical"]["median_lead_steps"],10)
        self.assertEqual(r["20"]["physical"]["coverable"],1)
        with self.assertRaises(ValueError):
            by_event(ids,y[...,1].astype(bool),p[...,1]>.5,[dict(ev[0],red=[])],20)

    def test_threshold_does_not_count_ties(self):
        p=np.array([.2,.2,.4,.4,.9])
        y=np.array([0,0,0,0,1])
        self.assertEqual(threshold(p,y,1),.4)
        self.assertGreater(platt(p,y)[0],0.)
        self.assertTrue(np.isfinite(platt(-p,y)).all())
        with self.assertRaises(ValueError):
            platt(p,np.zeros_like(y))

    def test_false_label_outside_risk_rejected(self):
        ids=np.ones((1,114,2),int)
        p=np.zeros((*ids.shape,2))
        y=p.copy()
        y[0,0,0]=1
        with self.assertRaises(ValueError):
            score(dict(seed=[1],ids=ids,object_lost=y,object_risk=p),p,ids,p>.5)


@unittest.skipUnless(find_spec("torch"),"torch required on training host")
class CausalityChecks(unittest.TestCase):
    def test_dispatch_invariant_to_skill_clock(self):
        import torch
        from switch74 import Observer,Switch74,signals
        from hazard74 import features
        torch.manual_seed(7427)
        r=torch.randn(4,5,28)
        p=torch.randn(4,5,14)
        g=torch.randn(4,2,4)
        v=torch.randn(4,3,384)
        ids=torch.tensor([[55,1],[55,109],[0,1],[0,0]])
        shifted=torch.where(ids>0,ids+30,0)
        torch.testing.assert_close(signals(r,p,ids,g),signals(r,p,shifted,g))
        torch.testing.assert_close(features(r,p,ids,g,v),features(r,p,shifted,g,v))
        with TemporaryDirectory() as d:
            f=Path(d)/"model.pt"
            torch.save(Observer().state_dict(),f)
            left,right=Switch74(f),Switch74(f)
            for _ in range(3):
                x=left.update(r,p,ids,g)
                y=right.update(r,p,shifted,g)
                torch.testing.assert_close(x,y)
                self.assertTrue((x[1][ids==0]==0).all())
            left.reset()
            torch.testing.assert_close(left.update(r,p,ids,g),Switch74(f).update(r,p,shifted,g))

    def test_risk_prediction_uses_no_hidden_state(self):
        import torch
        from hazard74 import features,Predictor,Risk74,FOLDS
        r=torch.randn(3,5,28)
        p=torch.randn(3,5,14)
        g=torch.randn(3,2,4)
        v=torch.randn(3,3,384)
        ids=torch.tensor([[55,1],[55,109],[0,0]])
        width=features(r,p,ids,g,v).shape[-1]
        net=Predictor(width)
        with TemporaryDirectory() as d:
            path=Path(d)/"risk.pt"
            torch.save(dict(folds=[net.state_dict()]*FOLDS,cal=torch.ones(3,2),
                            threshold=torch.zeros(2),width=width),path)
            model=Risk74(path)
            x,y=model.predict(r,p,ids,g,v)
            self.assertEqual(tuple(x.shape),(3,2,2))
            self.assertTrue((x[...,0]<=x[...,1]).all() and not y[-1].any())
            torch.testing.assert_close((x,y),model.predict(r,p,ids,g,v))
