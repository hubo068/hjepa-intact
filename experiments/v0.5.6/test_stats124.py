"""Synthetic paired evidence for the two full families, including absolute net 4."""
from copy import deepcopy
from itertools import product
import json
import unittest

import numpy as np

import stats124 as s
from test_stats104 import panel


def sample(name, all_fail=False):
    groups, seeds, tests = s.PANELS[name]
    n = 20 if tests else 10
    records = panel(groups,n,seeds)
    for b in records:
        b["reference_coefficient"] = .125
        for r in b["rows"]:
            g,i,t = r["group"],r["seed"],r["training"]
            positive = g in ("I11","I00","D","A")
            # Interaction equals +2 on root 0, -2 on root 1, and +1
            # on root 2 after averaging the two repetitions.
            ok = not all_fail and ((i==0 and positive) or (i==1 and not positive)
                or (i==2 and t==3072 and positive) or (i==3 and (positive == (t==3072))))
            near = int(g in ("I11","D") and t==3072) * 59
            r.update(passed=ok,event=ok,count=3 if ok else 0,overlap_steps=0,
                     same_hand_overlap=False,near=near,min_mm=104.99 if near else 105.)
            for c,p in enumerate(r["pieces"].values()):
                start = 101+140*c
                p.update(passed=ok,event=ok,evidence=False,bridge=False,
                         event_interval=[start,start+29] if ok else None,
                         event_steps=30 if ok else 0,progress_mm=20. if ok else 0.)
    return records, (list(range(n)),groups,seeds,tests)


class LayoutTests(unittest.TestCase):
    def test_early_panels_no_tests(self):
        for name,n in (("v056_dev123",80),("v06_dev127",40)):
            records,args = sample(name)
            z = s.analyze(records,*args)
            self.assertEqual((z["layouts"],z["pairs"],z["episodes"]),(10,10,n))
            self.assertEqual(z["tests"],{})
            self.assertEqual(z["interaction"],{})
            self.assertEqual(s.verify(records,z,*args)["counts"],z["counts"])

    def test_both_interactions_and_exact_tails(self):
        for name,tests,n in (("v056_pair124",s.LOWTEST,320),("v06_pair127",s.HIGHTEST,160)):
            records,args = sample(name)
            z = s.analyze(records,*args)
            self.assertEqual(z["episodes"],n)
            self.assertEqual(z,json.loads(json.dumps(z,allow_nan=False)))
            self.assertEqual(z,s.analyze(records[::-1],*args))
            self.assertEqual(set(z["tests"]),set(tests))
            self.assertEqual(z["near_tests"],{})
            self.assertEqual(z["training"],[3072,3073])
            self.assertEqual(z["counts"][tests[-1].split("-")[0]]["near"],20)
            x = z["interaction"]["event"]
            self.assertEqual(x,z["tests"][tests[-1]])
            self.assertEqual(x["delta"],.05)
            self.assertEqual((x["wins"],x["losses"],x["ties"]),(2,1,17))
            self.assertEqual(x["votes"],dict(wins=4,losses=3,ties=33))
            self.assertEqual(x["p"],sum(abs(a*4-b*4+c*2)>=2
                for a,b,c in product((-1,1),repeat=3))/8)
            independent = s.verify(records,z,*args)
            self.assertEqual(x["holm"],independent["tests"][tests[-1]]["holm"])
            values = np.array([2.,-2.,1.,0.]+[0.]*16)
            boot = np.random.default_rng(650617).choice(values,(20000,20))
            np.testing.assert_allclose(x["ci"], np.quantile(boot.mean(1),[.025,.975]))

    def test_interaction_part_of_holm_even_for_ties(self):
        for name in ("v056_pair124","v06_pair127"):
            records,args = sample(name,True)
            z = s.analyze(records,*args)
            self.assertEqual(z["interaction"]["event"]["p"],1.)
            self.assertEqual(z["interaction"]["event"]["holm"],1.)
            s.verify(records,z,*args)
            for i in range(4):
                bad = deepcopy(z)
                if i==0:
                    bad["tests"][args[-1][-1]]["holm"] = .01
                elif i==1:
                    bad["interaction"]["event"]["delta"] = .1
                elif i==2:
                    bad["tests"].pop(args[-1][-1])
                else:
                    bad["by_layout"]["1"][args[1][0]] += 1
                with self.assertRaises(ValueError):
                    s.verify(records,bad,*args)

    def test_integrity(self):
        records,args = sample("v056_pair124")
        for bad in (records[:-1], records+[records[0]]):
            with self.assertRaises(ValueError):
                s.analyze(bad,*args)
        for tests in ((),s.LOWTEST[:-1],s.HIGHTEST):
            with self.assertRaises(ValueError):
                s.analyze(records,*args[:3],tests)
        z = s.analyze(records,*args)
        b = records[0]
        b["reference_coefficient"] = .25
        with self.assertRaises(ValueError):
            s.analyze(records,*args)
        b["reference_coefficient"] = .125
        b["rows"][0]["pieces"]["red"]["event"] = True
        with self.assertRaises(ValueError):
            s.verify(records,z,*args)
