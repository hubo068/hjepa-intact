"""Synthetic-only arithmetic, layout isolation and output-label checks."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import numpy as np

import stats76 as s


def synthetic(rule, groups=s.GROUPS):
    from pilot72 import FRESH
    return [dict(seed=seed, training=t, group=g,
                 bridge=bool(rule(g, i, j)), passed=True, native=True, event=bool(i%2))
            for (i, seed), (j, t), g in product(enumerate(FRESH), enumerate(s.TRAINING), groups)]


class StatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = synthetic(lambda g, i, j: (g=="Latent" and (i<3 or (i==3 and j<2)))
                             or (g=="Blind" and j==0) or g=="Split")
        cls.scores = s.analyze76(cls.rows)

    def test_paired_votes_and_interactions(self):
        q=self.scores
        self.assertEqual((q["layouts"],q["pairs"]),(50,250))
        self.assertEqual(q["training"],[721,722,723,724,725])
        self.assertEqual(q["counts"]["Blind"]["bridge"],50)
        self.assertEqual(q["counts"]["Latent"]["bridge"],17)
        self.assertEqual(q["by_training"]["721"]["counts"]["Latent"]["bridge"],4)
        self.assertEqual(q["by_training"]["724"]["counts"]["Latent"]["bridge"],3)
        self.assertEqual(q["counts"]["BC"]["event"],125)
        self.assertEqual(q["bootstrap"],dict(seed=650617,draws=20000,level=.95,unit="layout"))
        self.assertEqual(q["tests"]["Latent-I00"]["votes"],dict(wins=17,losses=0,ties=233))
        self.assertEqual(q["tests"]["Latent-I00"]["wins"],4)
        self.assertEqual(q["tests"]["Latent-I00"]["p"],2/2**4)
        self.assertEqual(q["tests"]["Split-I00"]["p"],2/2**50)
        self.assertEqual(q["tests"]["Split-I00"]["ci"],[1.,1.])
        self.assertEqual(q["tests"]["Inv-I00"]["p"],1.)
        self.assertEqual(q["interactions"]["Blind-Latent-Inv+I00"]["delta"],(50-17)/250)
        self.assertEqual(q["interactions"]["Split-Fwd-Inv+I00"]["delta"],1.)
        self.assertNotIn("p",q["interactions"]["Split-Fwd-Inv+I00"])
        self.assertEqual(json.loads(json.dumps(q,allow_nan=False)),q)

    def test_exact_bootstrap_and_holm(self):
        q=self.scores
        names=("Split-BC I00-BC Split-I00 Latent-I00 Inv-I00 Blind-Inv Blind-Latent "
               "Fwd-Latent Split-Blind Split-Fwd Split-Inv Fwd-I00").split()
        self.assertEqual(list(q["tests"]),names)
        self.assertEqual(set(q["descriptive"]),{"native","passed","event"})
        self.assertNotIn("p",q["descriptive"]["native"]["Split-BC"])
        p=sorted(q["tests"].values(),key=lambda t:t["p"])
        expected=np.minimum(1.,np.maximum.accumulate([(12-i)*t["p"] for i,t in enumerate(p)]))
        np.testing.assert_allclose(expected,[t["holm"] for t in p],atol=0,rtol=0)
        counts=[q["by_layout"][str(k)]["Latent"] for k in q["seeds"]]
        sample=np.random.default_rng(650617).choice(counts,(20000,50)).sum(1)/250
        np.testing.assert_allclose(q["tests"]["Latent-I00"]["ci"],np.quantile(sample,[.025,.975]))
        self.assertEqual(q,s.analyze76(reversed(self.rows),q["seeds"]))

    def test_rejects_malformed_or_incomplete_panel(self):
        for update in (dict(group="Switch"),dict(training=720),dict(seed=10),dict(bridge=1),
                       dict(event=None),dict(bridge=True,passed=False),dict(training=721.)):
            with self.assertRaises(ValueError):
                s.analyze76([dict(self.rows[0],**update),*self.rows[1:]])
        for rows in (self.rows[:-1],self.rows+[self.rows[0]],self.rows[35:]):
            with self.assertRaises(ValueError):
                s.analyze76(rows)
        with self.assertRaises(ValueError):
            s.analyze76(self.rows,[self.rows[0]["seed"]]*50)

    def test_switch_analyzed_separately(self):
        base=[r for r in self.rows if r["group"]=="Split"]
        candidate=[dict(r,group="Switch",bridge=r["training"]!=724) for r in base]
        result=s.switch76(base,candidate)
        self.assertEqual(result["family"],"secondary_switch_unadjusted")
        self.assertEqual(result["interactions"],{})
        self.assertEqual(list(result["tests"]),["Switch-Split"])
        value=result["tests"]["Switch-Split"]
        self.assertNotIn("holm",value)
        self.assertEqual(value["delta"],-.2)
        self.assertEqual(value["votes"],dict(losses=50,wins=0,ties=200))
        self.assertEqual(value["losses"],50)
        self.assertEqual(value["p"],2/2**50)
        with self.assertRaises(ValueError):
            s.switch76(base,candidate[:-1])
        with self.assertRaises(ValueError):
            s.switch76(candidate,base)

    def test_read_back_both_svg_tables(self):
        with TemporaryDirectory() as folder:
            s.render76(self.scores,folder)
            def table(stem,dims):
                tree=ElementTree.parse(Path(folder)/f"V055_feedback_{stem}.svg")
                self.assertEqual(tree.getroot().get("viewBox"),f"0 0 {dims[0]} {dims[1]}")
                return {(int(float(v.get("x"))),int(float(v.get("y")))):v.text
                        for v in tree.iter("{http://www.w3.org/2000/svg}text")}
            pairs=table("pairs",s.PAIR_SIZE)
            for index,(a,b) in enumerate(s.CONTRASTS):
                y=229+51*index
                self.assertEqual(pairs[32,y],a+" − "+b)
                t=self.scores["tests"][a+"-"+b]
                self.assertEqual(pairs[1036,y],f'{t["votes"]["wins"]} / {t["votes"]["losses"]}')
                self.assertEqual(pairs[1214,y],f'{t["wins"]} / {t["losses"]} / {t["ties"]}')
            self.assertEqual(pairs[1364,229],"<0.0001")
            self.assertEqual(pairs[804,229],"+100.00   [+100.00, +100.00]")
            grid=table("seeds",s.SEED_SIZE)
            for j,t in enumerate(s.TRAINING):
                self.assertEqual(grid[208+105*j,229],str(t))
            for i,g in enumerate(s.GROUPS):
                rows=[r for r in self.rows if r["group"]==g]
                self.assertEqual(grid[32,277+56*i],g)
                for j,t in enumerate(s.TRAINING):
                    self.assertEqual(int(grid[208+105*j,278+56*i]),
                                     sum(r["bridge"] for r in rows if r["training"]==t))
                for k,m in enumerate(s.METRICS):
                    self.assertEqual(int(grid[778+144*k,277+56*i]),sum(r[m] for r in rows))
            bad=deepcopy(self.scores)
            bad["counts"]["Split"]["bridge"]-=1
            with self.assertRaises(ValueError):
                s.render76(bad,folder)


if __name__=="__main__":
    unittest.main()
