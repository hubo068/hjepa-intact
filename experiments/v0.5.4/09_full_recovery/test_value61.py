"""CPU tests with synthetic branches only. No simulator or project data."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import fitvalue61 as F
import value61 as V


def synthetic(i):
    # The two states have identical observations and opposite Actor inputs.
    k = i % 2
    x = [0.]*32
    x[2] = x[5] = 1.
    h = [float(2*k-1)] + [0.]*1023
    y = [0,0,0,0,1-k,k]
    return dict(id=str(i), seed=i//2, split="train" if i < 28 else "val",
                x=x, actor=h, success=y, piece=[0,1,1,k,1-k,k],
                count=[1,2,3,1+2*k,3-2*k,1+2*k], cost=[130,120,80,90,125-20*k,100+20*k])


class ValueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root/"synthetic.jsonl"
        self.rows = [synthetic(i) for i in range(36)]

    def write(self, rows):
        self.path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")

    def train(self, folder="out"):
        self.write(self.rows)
        with contextlib.redirect_stdout(io.StringIO()):
            return F.run(self.path, self.root/folder)

    def test_six_models(self):
        report = self.train()
        keys = {f"{g}_{s}" for g in V.GROUPS for s in F.SEEDS}
        out = self.root/"out"
        self.assertEqual({p.name for p in out.iterdir()}, {k+".npz" for k in keys} | {"summary.json"})
        self.assertEqual(json.loads((out/"summary.json").read_text()), json.loads(json.dumps(report)))
        self.assertEqual(report["fixed"]["counts"]["view"], 8)
        self.assertEqual(report["hindsight"]["successes"], 8)
        self.assertEqual(report["fixed"]["layouts"], 4)
        self.assertEqual(report["seed_means"]["intact"]["rate"], 1.)
        for key in keys:
            model = V.Value61(out/(key+".npz"))
            self.assertEqual(key, f"{model.group}_{model.seed}")
            vals = []
            for r in self.rows[-8:]:
                v = model.predict(r["x"], r["actor"])
                self.assertEqual(json.loads(json.dumps(v, allow_nan=False)), v)
                p,t,n,c,u = [np.array(v[k]) for k in ("prob","piece","count","cost","utility")]
                self.assertEqual(u.shape, (6,))
                np.testing.assert_allclose(u, p+.2*t+.1*n/3.-.1*c/180.)
                self.assertEqual(v["action"], int(u.argmax()))
                self.assertTrue(np.all((0 <= p) & (p <= t) & (t <= 1)))
                self.assertTrue(np.all((3*p <= n+1e-12) & (t <= n) & (n <= t+2)))
                self.assertTrue(np.all((0 <= c) & (c <= V.MAX_STEPS)))
                vals.append(v)
            targets = np.array([r["success"] for r in self.rows[-8:]])
            brier = np.mean((np.array([v["prob"] for v in vals])-targets)**2)
            self.assertAlmostEqual(brier, report["metrics"][key]["brier"])
            if model.group == "intact":
                self.assertEqual([v["action"] for v in vals], [4,5]*4)
                self.assertEqual(report["paired"][str(model.seed)]["wins"], 4)
                self.assertGreater(report["metrics"][key]["zero_actor"]["intact_vs_zero"]["changed"], 0)
            else:
                self.assertEqual(vals[0], vals[1])
        with self.assertRaises(FileExistsError):
            self.train()

    def test_fixed_and_layout_mean(self):
        x = np.zeros((5, V.OBS))
        x[:,3:8] = np.eye(5)
        np.testing.assert_array_equal(F.fixed(x), [0,1,3,3,0])
        np.testing.assert_allclose(F.by_layout({"seed":np.array([2,2,1])}, np.array([1,0,1])), [1.,.5])

    def test_constant_targets_missing_actor_and_ties(self):
        self.rows = [dict(r, actor=[0.]*V.ACTOR, success=[1]*6, piece=[1]*6, count=[3]*6,
                          cost=[80]*6) for r in self.rows]
        report = self.train()
        self.assertEqual(report["config"]["effective_rank"], 0)
        for key in report["metrics"]:
            pred = V.Value61(self.root/"out"/(key+".npz")).predict(self.rows[0]["x"], [0.]*V.ACTOR)
            self.assertEqual(pred["action"], 0)
            self.assertEqual(pred["cost"], [80.]*6)
            np.testing.assert_allclose(pred["prob"], [28.5/29]*6)

    def test_validation_never_changes_weights(self):
        self.train("a")
        self.rows = [r if r["split"] == "train" else
                     dict(r, x=r["x"][:8]+[20.]*24, actor=[999.]*1024,
                          success=[0]*6, piece=[0]*6, count=[0]*6, cost=[55]*6)
                     for r in reversed(self.rows)]
        report = self.train("b")
        for key in report["metrics"]:
            a,b = [V.Value61(self.root/folder/(key+".npz")) for folder in ("a","b")]
            for k in a.params:
                np.testing.assert_array_equal(a.params[k], b.params[k])
            for x,h in (([0.]*31,[0.]*1024),([0.]*32,[0.]*1025),([np.nan]*32,[0.]*1024)):
                with self.assertRaises(ValueError):
                    a.predict(x,h)

    def test_reject_bad_data(self):
        changes = (dict(split="test"), dict(seed=0), dict(x=[0.]*32), dict(x=[0.]*31),
                   dict(actor=[np.nan]*1024), dict(success=[0]*5), dict(piece=[2]*6),
                   dict(count=[0]*6), dict(count=[1.2]*6), dict(cost=[-1]*6), dict(cost=[np.inf]*6))
        for rows in ([], self.rows[:2], self.rows+[self.rows[0]],
                     *([*self.rows[:-1], dict(self.rows[-1],**change)] for change in changes)):
            self.write(rows)
            with self.assertRaises(ValueError):
                F.load(self.path)

    def test_gradients(self):
        self.write(self.rows)
        data,_ = F.load(self.path)
        par,_ = F.fit(data, "intact", 6101)
        z = V.inputs("intact", par, data["x"], data["actor"])
        cost = (data["cost"]-par["cost_mean"])/np.maximum(par["cost_sd"], 1.)
        y, mask = F.targets(data)
        def objective():
            return F.objective(par, z, y, mask, cost)
        _, grad = objective()
        for k, idx in (("w",(32,1)), ("embedding",(3,2)), ("out",(4,5,0)), ("out",(3,3,1)),
                       ("out",(3,0,2)), ("out",(4,2,3))):
            v = par[k][idx]
            par[k][idx] = v+1e-5
            high = objective()[0]
            par[k][idx] = v-1e-5
            low = objective()[0]
            par[k][idx] = v
            self.assertAlmostEqual((high-low)/2e-5, grad[k][idx], places=7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
