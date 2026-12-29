"""Synthetic paired-control experiments without a live simulator."""
import itertools
import json
import unittest

import numpy as np
import pairs65 as P


def row(group, seed, training, value):
    return dict(group=group, seed=seed, training=training, **{m:bool(value) for m in P.METRICS})


class PairedTests(unittest.TestCase):
    def test_layout_weight_and_cancelled_training_votes(self):
        rows = []
        for seed, training, a, b in [(20,601,1,0), (20,602,0,1), (11,601,1,0)]:
            rows.extend([row("a",seed,training,a),row("b",seed,training,b)])
        out = P.analyze(rows, [("a","b")])
        self.assertEqual(out["layouts"],2)
        self.assertEqual(out["pairs"],3)
        self.assertEqual(out["seeds"],[11,20])
        self.assertEqual(out["groups"]["a"]["bridge"],.75)
        self.assertEqual(out["counts"]["a"]["bridge"],2)
        r = out["tests"]["a-b"]
        self.assertEqual(r["votes"],dict(wins=2,losses=1,ties=0))
        self.assertEqual([r[k] for k in ("wins","losses","ties")],[1,0,1])
        self.assertEqual(r["changed"],[11])
        self.assertEqual(r["delta"],.5)
        self.assertEqual(r["ci"],[0.,1.])
        self.assertEqual(r["method"],"exact")
        self.assertEqual(r["p"],1.)
        self.assertNotIn("interaction",out)
        self.assertEqual(P.analyze(reversed(rows),[("a","b")]),json.loads(json.dumps(out)))

    def test_holm_family_and_ties(self):
        rows = []
        for g,n in [("none",0),("same",0),("four",4),("five",5)]:
            for seed in range(6):
                rows.append(row(g,seed,731,seed<n))
                rows[-1]["event"] = True
        out = P.analyze(rows,[("four","none"),("same","none"),("five","none")])
        for g,p,holm in [("four",.125,.25),("five",.0625,.1875),("same",1.,1.)]:
            label = g+"-none"
            self.assertEqual(out["tests"][label]["p"],p)
            self.assertEqual(out["tests"][label]["holm"],holm)
            self.assertEqual(out["descriptive"]["event"][label]["delta"],0.)
            self.assertNotIn("p",out["descriptive"]["event"][label])

    def test_no_pseudoreplication_and_exact_twenty(self):
        rows = [row(g,s,t,g=="yes") for g in ("yes","no") for s in range(20) for t in range(3)]
        test = P.analyze(rows,[("yes","no")])["tests"]["yes-no"]
        self.assertEqual(test["p"],2./2**20)
        self.assertEqual(test["wins"],20)
        self.assertEqual(test["votes"]["wins"],60)
        self.assertEqual(test["ci"],[1.,1.])

    def test_sign_test_keeps_magnitude(self):
        x = np.array([1.,.5,-.25,0.])
        p = np.mean([abs(np.dot(x,s)) >= abs(x.sum())
                     for s in itertools.product((-1,1), repeat=4)])
        self.assertEqual(P._sign_test(x),(p,"exact"))
        self.assertEqual(P._sign_test(-x),(p,"exact"))

    def test_interaction_and_reverse_direction(self):
        rows = [row(g,s,1,g=="I11") for g in ("I00","I10","I01","I11") for s in range(4)]
        out = P.analyze(rows,[("I00","I11")])
        self.assertEqual(out["interaction"]["delta"],1.)
        self.assertNotIn("p",out["interaction"])
        self.assertEqual(out["tests"]["I00-I11"]["losses"],4)

    def test_unpaired_or_malformed_data_rejected(self):
        a,b = row("a",0,1,1),row("b",0,1,1)
        for rows in ([],[a,b,a],[a,dict(b,seed=1)],[a,dict(b,training=2)],
                     [a,dict(b,bridge="false")],[a,dict(b,passed=None)],
                     [a,dict(b,seed=False)],[a,dict(b,training=None)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                P.analyze(rows,[("a","b")])
        for c in [[("a","c")],[("a","a")],[("a","b")]*2,["ab"]]:
            with self.subTest(contrast=c), self.assertRaises(ValueError):
                P.analyze([a,b],c)


if __name__ == "__main__":
    unittest.main()
