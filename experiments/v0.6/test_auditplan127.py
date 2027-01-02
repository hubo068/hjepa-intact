"""Receipt regression tests. Synthetic dictionaries, no torch or GPU access."""
import copy
import hashlib
import unittest

import numpy as np

import auditplan127 as qa


def _records(seed, counts):
    records = {}
    for name in qa.FITS+qa.LOW:
        planner = name in qa.FITS
        n = counts["train" if planner else "teach"]
        ix = np.random.default_rng(seed+127).integers(n,size=(600,128),dtype=np.int64)
        coeff = qa._terms(name)
        terms = {k:.02 for k in coeff}
        logs = [dict(step=s, grad=1., terms=terms, loss=sum(coeff.values())*.02) for s in (1,300,600)]
        records[name] = dict(mode=name, steps=600, updates=600, n=n, batch=128,
                             init="a"*64, after="b"*64, draw=hashlib.sha256(ix.tobytes()).hexdigest(),
                             logs=logs, parameters=qa._params(planner), seconds=2.)
    return records


class PlannerReceipt(unittest.TestCase):
    def test_identical_scores_are_not_an_engineering_failure(self):
        prototype = dict(packets=1140, n=1620, active_counts=[1620]+[0]*8, mm_by_root=[2.]*10,
                         changed_choices=0, mm=2., delta_mm=0., delta5_mm=0.,
                         delta_goal_mse=0., from_default_mm=0., from_default5_mm=0.)
        valid = {mode:copy.deepcopy(prototype) for mode in qa.MODES}
        qa._actions(valid, 1620, {"mm":2.})
        for name,key,value in (("HJ","mm",.4),("ZeroIntent","changed_choices",1),
                               ("Copy","active_counts",[1619,1]+[0]*7),
                               ("H0","from_default_mm",9.),("NoAction","n",0),
                               ("Permute","delta5_mm",float("nan"))):
            with self.subTest(mode=name, field=key):
                rows = copy.deepcopy(valid)
                rows[name][key] = value
                with self.assertRaises(AssertionError):
                    qa._actions(rows, 1620, {"mm":2.})

    def test_seed_draw_and_dynamic_loss(self):
        counts = {"teach":3604,"train":6850}
        records = _records(3072, counts)
        qa._records(records, 3072, counts)
        with self.assertRaises(AssertionError):
            qa._records(records, 3073, counts)
        records["HJ"]["logs"][0]["terms"]["latent"] = 0.
        with self.assertRaises(AssertionError):
            qa._records(records, 3072, counts)

    def test_root_disjointness(self):
        roots = qa.Random(650612).sample(range(72_000_000,78_000_000),100)
        meta = dict(train_seeds=roots[:34],excluded_train_seeds=roots[34:70],dev_seeds=roots[70:80])
        self.assertEqual(qa._roots(meta)["train"],roots[:70])
        meta["train_seeds"][1] = meta["dev_seeds"][0]
        with self.assertRaises(AssertionError):
            qa._roots(meta)
