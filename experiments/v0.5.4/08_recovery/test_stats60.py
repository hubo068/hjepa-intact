"""Synthetic checks. Run python -B src/test_stats60.py from the project root."""
import itertools
import json
import random
import unittest
import numpy as np
import stats60 as S


def panel(n):
    return [dict(seed=100+i, method=k, passed=i<limit, other=i>=limit)
            for i in range(n) for k,limit in zip(S.METHODS,[0,1,2,3,4,8])]


class Stats60Test(unittest.TestCase):
    def test_full_and_order(self):
        rows = panel(40)
        r = S.analyze(rows)
        self.assertEqual(json.loads(json.dumps(r,allow_nan=False)),r)
        self.assertEqual(r["n"],40)
        self.assertEqual(r["groups"],dict(off=0,old=1,fixed=2,guard=3,obs=4,intact=8))
        random.Random(19).shuffle(rows)
        self.assertEqual(r,S.analyze(rows))
        for i,k in enumerate(S.METHODS[:-1]):
            z = r["paired"][k]
            self.assertEqual((z["wins"],z["losses"],z["ties"]),(8-i,0,32+i))
            self.assertEqual(z["delta"],(8-i)/40)
            self.assertEqual(z["p_exact"],2**(i-7))
            self.assertEqual(z["p_holm"],(5-i)*2**(i-7))
        rng = np.random.default_rng(S.BOOTSTRAP_SEED)
        v = np.array([1]*8 + [0]*32)
        ci = np.percentile(rng.choice(v,(20000,40)).mean(1), [2.5,97.5])
        self.assertEqual(r["paired"]["off"]["ci95"],ci.tolist())

    def test_two_sided_and_monotonicity(self):
        for d in range(9):
            totals = [sum(x) for x in itertools.product((-1,1),repeat=d)]
            for w in range(d+1):
                p = sum(abs(t)>=abs(2*w-d) for t in totals)/len(totals)
                self.assertEqual(S._exact(w,d-w),p)
        rows = panel(12)
        for r in rows:
            if r["method"]=="old":r["passed"]=r["seed"]==100+9
            if r["method"]=="obs":r["passed"]=False
        z = S.analyze(rows)["paired"]
        self.assertEqual((z["old"]["wins"], z["old"]["losses"], z["old"]["ties"]),(8,1,3))
        self.assertEqual(z["obs"]["p_holm"],z["off"]["p_holm"])
        self.assertEqual(z["old"]["p_holm"],z["fixed"]["p_holm"])

    def test_single_layout_and_alternate_field(self):
        z = S.analyze(panel(1),"other")["paired"]
        self.assertEqual(z["off"],dict(wins=0,losses=1,ties=0,delta=-1.,ci95=[-1.,-1.],p_exact=1.,p_holm=1.))
        self.assertEqual(z["obs"],dict(wins=0,losses=0,ties=1,delta=0.,ci95=[0.,0.],p_exact=1.,p_holm=1.))
        self.assertEqual(S.analyze(panel(6))["n"],6)

    def test_corrupt_or_incomplete(self):
        a = panel(3)
        for rows in ([],a[:-1],a+[a[0]],panel(41),a[:-1]+[{}],
                     *([dict(a[0],**v)]+a[1:] for v in (dict(seed=True),dict(seed="1"),
                        dict(method="Full"),dict(passed=1),dict(passed=None)))):
            with self.assertRaises(ValueError):S.analyze(rows)
        for field in ("seed","method","missing",""):
            with self.assertRaises(ValueError):S.analyze(a,field)


if __name__=="__main__":unittest.main(verbosity=2)
