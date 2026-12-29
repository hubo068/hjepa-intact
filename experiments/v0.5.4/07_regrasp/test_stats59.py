"""CPU synthetic checks. Run python -B src/test_stats59.py -v at the project root."""
import itertools
import json
import random
import unittest

import numpy as np

import stats59 as S


def fixtures(layouts):
    """Rows from per-source bit strings, defaulting to all-failure predictors."""
    return [dict(seed=k, source=source, sd=sd, passed=bool(int(layout.get(source, "000")[i])))
            for k,layout in enumerate(layouts,100)
            for source, sds in S.REPLICATES.items() for i,sd in enumerate(sds)]


class StatsTests(unittest.TestCase):
    def test_schema_validation(self):
        rows = fixtures([{},{}])
        self.assertEqual(len(rows), 26)
        for bad in ([], None, rows[1:], rows+[rows[0]], rows[:-1]+[rows[0]],
                    rows+[{}], rows+["bad"], rows[:-1]+[dict(seed=1)]):
            with self.assertRaises(ValueError):
                S.analyze(bad)
        for key,values in dict(passed=["False","True",1,0,None,np.nan,[]],
                               seed=[False,1.0,"100",None], source=["Other",None,1],
                               sd=[True,0.0,"0",601,604]).items():
            for v in values:
                with self.subTest(key=key,value=v), self.assertRaises(ValueError):
                    S.analyze([dict(rows[0],**{key:v}), *rows[1:]])
        with self.assertRaises(ValueError):
            S.analyze(rows, "missing")

    def test_one_layout_geometry_is_not_three_trials(self):
        result = S.analyze(fixtures([dict(Geo="1",Full="010")]))
        geo = result["groups"]["Geo"]
        self.assertEqual(geo["runs"],1)
        self.assertEqual(geo["by_seed"],{"0":dict(successes=1,n=1,rate=1.)})
        self.assertEqual(geo["mean_rate"],1.)
        pair = result["paired"]["Geo"]
        self.assertEqual(pair["layouts"][0]["other_hits"],3)
        self.assertEqual(pair["delta"],-2/3)
        self.assertEqual(pair["ci95"],[-2/3,-2/3])
        self.assertEqual(pair["p_exact"],1.)
        self.assertEqual(pair["by_seed"]["601"]["losses"],1)
        self.assertEqual(pair["by_seed"]["602"]["other_sd"],0)
        self.assertEqual(pair["by_seed"]["602"]["ties"],1)
        self.assertEqual(pair["losses"],1)
        self.assertEqual(pair["wins"],0)

    def test_exact_weighted_matches_exhaustive(self):
        for d in ([],[0,0,0],[1,-1,2,-2],[3,1,1,-1],[2,3,0,-2,1,-3,-3],[3]*10,
                  [3,2,-2,-1,2,1,1,-1]):
            n = sum(abs(sum(s*x for s,x in zip(signs,d)))>=abs(sum(d))
                    for signs in itertools.product((-1,1),repeat=len(d)))
            self.assertEqual(S._exact(d), n/(2**len(d)))
        self.assertEqual(S._exact([3,1,1,-1]), .5)
        self.assertEqual(S._exact([3]*100), 2**-99)

    def test_holm_stepdown_monotone(self):
        raw = dict(a=.05,b=.01,c=.009,d=.8)
        adjusted = S._holm(raw)
        for k,v in dict(a=.10,b=.036,c=.036,d=.8).items():
            self.assertAlmostEqual(adjusted[k],v)
        x = S.analyze(fixtures([dict(Full="111",BC="111")]*6))
        for key,r in x["paired"].items():
            same = key=="BC"
            self.assertEqual(r["p_exact"],1. if same else 1./32)
            self.assertEqual(r["p_holm"],1. if same else 1./8)
            self.assertEqual(r["ci95"],[0.,0.] if same else [1.,1.])
            self.assertEqual(r["ties"],6 if same else 0)

    def test_seed_disagreements_and_ties(self):
        rows = fixtures([dict(Full="110",Head="011"), dict(Full="101",Head="010"),
                         dict(Full="000",Head="000")])
        result = S.analyze(rows)
        self.assertEqual(result["groups"]["Full"]["mean_successes"],4/3)
        self.assertEqual(result["groups"]["Full"]["mean_rate"],4/9)
        pair = result["paired"]["Head"]
        self.assertEqual(pair["mixed_sign_layouts"],2)
        self.assertEqual(pair["tied_with_changes"],1)
        self.assertEqual(pair["layouts"][0]["changes"],{"601":1,"602":0,"603":-1})
        self.assertEqual(pair["layouts"][2]["seed_ties"],3)
        self.assertEqual(pair["delta"],1/9)
        self.assertEqual((pair["wins"],pair["losses"],pair["ties"]),(1,0,2))
        self.assertEqual(pair["by_seed"]["601"]["wins"],2)
        self.assertEqual(pair["by_seed"]["602"]["losses"],1)
        self.assertEqual(pair["by_seed"]["603"]["ties"],1)
        self.assertEqual(pair["by_seed"]["603"]["delta"],0.)

    def test_bootstrap_reproducibility_and_custom_outcome(self):
        patterns = [dict(Full=f"{i%8:03b}", End=f"{(3*i+2)%8:03b}") for i in range(19)]
        rows = fixtures(patterns)
        for item in rows:
            item["held"] = item.pop("passed")
        r = S.analyze(rows,field="held")
        random.Random(55).shuffle(rows)
        self.assertEqual(r,S.analyze(rows,field="held"))
        self.assertEqual(r,json.loads(json.dumps(r,allow_nan=False)))
        d = np.array([p["Full"].count("1")-p["End"].count("1") for p in patterns])
        idx = np.random.default_rng(S.BOOTSTRAP_SEED).integers(0,len(d),size=(20000,len(d)))
        lo,hi = np.percentile(d[idx].mean(axis=1)/3,[2.5,97.5])
        np.testing.assert_allclose(r["paired"]["End"]["ci95"],[lo,hi],rtol=1e-13,atol=1e-13)
        for base in S.BASELINES:
            pair = r["paired"][base]
            self.assertEqual(sum(pair[k] for k in ("wins","losses","ties")),len(patterns))
            self.assertAlmostEqual(pair["delta"],r["groups"]["Full"]["mean_rate"]-r["groups"][base]["mean_rate"])
            self.assertGreaterEqual(pair["p_holm"],pair["p_exact"])


if __name__=="__main__":
    unittest.main()
