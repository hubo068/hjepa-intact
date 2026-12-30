"""Causality, packed-tree equivalence and deployment tests, CPU only."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from signal77 import (FIELDS, Sensors, Signal77, make_features, pack_forest,
                      predict_forest, DEPTH, FOLDS)


def data():
    rng=np.random.default_rng(7712)
    return dict(ids=np.tile([55,1],(3,12,1)),robot=rng.normal(size=(3,12,5,28)),
                prev=rng.normal(size=(3,12,5,14)),views=rng.normal(size=(3,12,3,384)),
                goals=rng.normal(size=(3,12,2,4)))


class Checks(unittest.TestCase):
    def test_causal_history(self):
        d=data()
        base=make_features(d)
        d["ids"]+=36
        np.testing.assert_array_equal(base,make_features(d))
        d["prev"][:,9:]=12.
        d["views"][:,10:]=99.
        np.testing.assert_array_equal(base[:,:9],make_features(d)[:,:9])
        other=data()
        other["robot"][:,0]=5.
        b=make_features(other)
        self.assertFalse(np.array_equal(base[:,4],b[:,4]))
        np.testing.assert_array_equal(base[:,6:],b[:,6:])

    def test_hand_dispatch_reset(self):
        d=data()
        d["ids"][:,6:,1]=109
        x=make_features(d)
        d["robot"][:,:6]=-2.
        d["prev"][:,:6]=1.
        d["views"][:,:6]=5.
        b=make_features(d)
        np.testing.assert_array_equal(x[:,6:,1],b[:,6:,1])
        self.assertFalse(np.array_equal(x[:,6,0],b[:,6,0]))
        self.assertTrue(np.isfinite(x).all())

    def test_tree_cutoff_and_state(self):
        starts=np.array([0],np.int32)
        tree=np.array([[1,2,0,1,.5],[1,1,0,0,.1],[2,2,0,0,.8]])
        np.testing.assert_allclose(predict_forest(np.array([[1.],[1.01]]),starts,tree),[.1,.8])
        with TemporaryDirectory() as dirname:
            w={}
            for f in range(FOLDS):
                for j in range(3):
                    w[f"f{f}_{j}_starts"]=starts
                    w[f"f{f}_{j}_trees"]=tree
            path=Path(dirname)/"model.npz"
            np.savez(path,**w,training_roots=np.arange(70),cut=np.zeros(2),cal=np.ones((3,2)))
            d=data()
            d["ids"][0,:,1]=0
            a=Signal77(path)
            p,h,hit=a.estimate(make_features(d),d["ids"])
            for t in range(12):
                pred,alarm=a.predict(*(d[k][:,t] for k in FIELDS))
                np.testing.assert_array_equal(alarm,hit[:,t])
                np.testing.assert_array_equal(pred,p[:,t])
                self.assertFalse(alarm[0,1].any())
            a.reset()
            self.assertFalse(a.sensors.buffer)

    @unittest.skipUnless(find_spec("sklearn"),"sklearn on training host")
    def test_sklearn_numeric_export(self):
        from sklearn.ensemble import ExtraTreesClassifier
        rng=np.random.default_rng(778)
        x=rng.normal(size=(2400,23)).astype(np.float32)
        y=x[:,1]+x[:,2]>.5
        model=ExtraTreesClassifier(n_estimators=12,random_state=7,max_depth=DEPTH,min_samples_leaf=5,n_jobs=1)
        model.fit(x,y)
        pred=predict_forest(x,*pack_forest(model))
        np.testing.assert_allclose(pred,model.predict_proba(x)[:,1],atol=1.e-10,rtol=1.e-10)
