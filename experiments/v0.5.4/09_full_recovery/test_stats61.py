"""Synthetic complete-panel tests for the six learned and three fixed policies."""
import itertools
import json
import random
import unittest
import numpy as np

import stats61 as S


def panel(intact, obs, view, keep, regrab):
    # Each string is an ordered list of outcomes on the same layout.
    rows = []
    for i, values in enumerate(zip(intact,obs,view,keep,regrab)):
        a,b,c,d,e = values
        flags = dict(view=c, regrab=e)
        flags["continue"] = d
        for name, bits in (("intact",a), ("obs",b)):
            flags.update({f"{name}_{s}":bit for s,bit in zip(S.SEEDS,bits)})
        for m,y in flags.items():
            rows.append(dict(seed=i, method=m, passed=y == "1", alternative=y != "1"))
    return rows


def brute(values):
    # Enumerate both signs even on tied layouts to test zero handling.
    sums = [sum(a*b for a,b in zip(values, signs))
            for signs in itertools.product((-1,1), repeat=len(values))]
    return sum(abs(s) >= abs(sum(values)) for s in sums)/len(sums)


class StatsTests(unittest.TestCase):
    def setUp(self):
        self.rows = panel(["111","100","110","001","010"],
                          ["000","011","010","000","100"], "01001", "11111", "00000")

    def test_pairing_and_seed_means(self):
        r = S.analyze(self.rows)
        self.assertEqual(json.loads(json.dumps(r, allow_nan=False)), r)
        self.assertEqual(r["n"], 5)
        self.assertEqual(r["means"], {"intact":8/3, "obs":4/3})
        self.assertEqual(r["groups"]["intact_6101"], 3)
        self.assertEqual(r["rates"]["intact"], (8/3)/5)
        self.assertEqual(set(r["paired"]), {"obs","continue","view"})
        pair = r["paired"]["obs"]
        self.assertEqual((pair["wins"],pair["losses"],pair["ties"]), (3,1,1))
        self.assertAlmostEqual(pair["delta"], 4/15)
        self.assertEqual(pair["by_seed"]["6101"], dict(wins=3, losses=1, ties=1, delta=.4))
        self.assertEqual(pair["delta_thirds"], {"-3":0,"-2":0,"-1":1,"0":1,"1":2,"2":0,"3":1})
        self.assertEqual(pair["p_exact"], .5)
        self.assertNotIn("p_exact", r["descriptive"]["regrab"])
        self.assertNotIn("p_holm", r["descriptive"]["regrab"])
        for name, diff in (("obs",[3,-1,1,1,0]), ("continue",[0,-2,-1,-2,-2]), ("view",[3,-2,2,1,-2])):
            one = r["paired"][name]
            self.assertEqual(one["p_exact"], brute(diff))
            self.assertAlmostEqual(one["delta"], np.mean([p["delta"] for p in one["by_seed"].values()]))
            draws = np.random.default_rng(610539).choice(np.array(diff), size=(20_000,5))
            np.testing.assert_allclose(one["ci95"], np.percentile(draws.mean(1)/3.,[2.5,97.5]))
        random.Random(1).shuffle(self.rows)
        self.assertEqual(S.analyze(self.rows), r)
        alt = S.analyze(self.rows, "alternative")["paired"]["obs"]
        self.assertEqual(alt["p_exact"], pair["p_exact"])
        self.assertEqual(alt["delta"], -pair["delta"])

    def test_exact_against_exhaustive_signs(self):
        rng = np.random.default_rng(42)
        for n in range(1,11):
            for _ in range(5):
                diff = rng.integers(-3,4,size=n)
                self.assertEqual(S._exact(diff), brute(diff.tolist()))

    def test_holm_family(self):
        n = 10
        rows = panel(["111"]*n, ["000"]*n, "0"*8+"11", "0"*6+"1111", "0"*n)
        r = S.analyze(rows)["paired"]
        for m, raw, mult in (("obs",2/1024,3), ("view",2/256,2), ("continue",2/64,1)):
            self.assertEqual(r[m]["p_exact"], raw)
            self.assertEqual(r[m]["p_holm"], mult*raw)

    def test_full_sample_and_singleton(self):
        for n in (1,100):
            rows = panel(["111"]*n, ["000"]*n, "1"*n, "0"*n, "1"*n)
            r = S.analyze(rows)
            self.assertEqual(r["n"], n)
            wins = r["paired"]["obs"]
            self.assertEqual(wins["wins"], n)
            self.assertEqual(wins["ci95"], [1.,1.])
            self.assertEqual(wins["p_exact"], 2.**(1-n))
            self.assertEqual(wins["p_holm"], min(1., 3.*2.**(1-n)))
            self.assertEqual(wins["p_holm"], r["paired"]["continue"]["p_holm"])
            tie = r["paired"]["view"]
            self.assertEqual((tie["p_exact"],tie["p_holm"],tie["ties"]), (1.,1.,n))
            self.assertEqual(tie["ci95"], [0.,0.])

    def test_invalid_panel(self):
        rows = self.rows
        for changed in ([], rows[:-1], rows+rows, rows+[rows[0]], [rows[0],*rows[:-1]],
                        *([*rows[:-1], bad] for bad in (None, {}, dict(rows[-1], method="viewX"),
                           dict(rows[-1], seed=True), dict(rows[-1], passed=1), dict(rows[-1], seed="4")))):
            with self.assertRaises(ValueError):
                S.analyze(changed)
        for field in ("seed","method","absent","",None):
            with self.assertRaises(ValueError):
                S.analyze(rows, field)


if __name__ == "__main__":
    unittest.main(verbosity=2)
