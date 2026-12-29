"""Tests use ephemeral synthetic outcomes only. No model service or CUDA."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import fitvalue60 as F
import value60 as V


def example(i):
    # Separation intentionally lives in the Actor, apart from one observation class.
    k=i%3
    x=[float(k==0)]+[0.]*31
    h=[float(k==2)-float(k==1)]+[0.]*1023
    return dict(id=str(i),split="train" if i<36 else "val",seed=i//3,
                x=x,actor=h,success=[int(k==a) for a in range(3)],cost=[30,60,105+10*k])


class ValueTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.path=self.root/"data.jsonl"
        self.rows=[example(i) for i in range(45)]

    def write(self,rows):
        self.path.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")

    def train(self,name="out"):
        self.write(self.rows)
        with contextlib.redirect_stdout(io.StringIO()):return F.run(self.path,self.root/name)

    def test_fit_and_deploy(self):
        s=self.train()
        self.assertEqual({f.name for f in (self.root/"out").iterdir()},
                         {"intact.npz","obs.npz","constant.npz","summary.json"})
        self.assertEqual(json.loads((self.root/"out/summary.json").read_text()),json.loads(json.dumps(s)))
        self.assertEqual(s["metrics"]["intact"]["selected"]["successes"],9)
        self.assertGreater(s["metrics"]["intact"]["zero_actor"]["changed"],0)
        for group in V.GROUPS:
            model=V.Value60(self.root/"out"/(group+".npz"))
            results=[]
            for r in self.rows[-3:]:
                v=model.predict(r["x"],r["actor"])
                self.assertEqual(json.loads(json.dumps(v,allow_nan=False)),v)
                np.testing.assert_allclose(v["utility"],np.array(v["prob"])-.1*np.array(v["cost"])/180.)
                self.assertEqual(v["action"],int(np.argmax(v["utility"])))
                self.assertTrue(all(0<=q<=1 for q in v["prob"]))
                self.assertTrue(all(0<=q<=180 for q in v["cost"]))
                results.append(v)
            if group=="intact":self.assertEqual([r["action"] for r in results],[0,1,2])
            else:self.assertEqual(results[1],results[2])
            if group=="constant":
                self.assertEqual(results[0],results[-1])
                np.testing.assert_allclose(results[0]["prob"],[1/3]*3)
                np.testing.assert_allclose(results[0]["cost"],[30,60,115])
        with self.assertRaises(FileExistsError):self.train()

    def test_label_absence_and_sentinel(self):
        self.rows=[dict(r,success=[0,0,0],cost=[45]*3,actor=[0.]*1024) for r in self.rows]
        s=self.train()
        self.assertEqual(s["metrics"]["intact"]["rank"],0)
        for group in V.GROUPS:
            v=V.Value60(self.root/"out"/(group+".npz")).predict([0.]*32,[0.]*1024)
            self.assertEqual(v["action"],0)
            self.assertEqual(v["cost"],[45.]*3)
            np.testing.assert_allclose(v["prob"],[0. if group=="constant" else .5/37]*3)

    def test_reject(self):
        for wrong in ([],self.rows[:3],self.rows+[self.rows[0]],
                      *([*self.rows[:-1],dict(self.rows[-1],**change)] for change in (
                      dict(split="test"),dict(seed=0),dict(x=[0.]*31),dict(actor=[np.nan]*1024),
                      dict(success=[1,2,0]),dict(cost=[1,2,181]),dict(cost=[np.nan,2,0])))):
            self.write(wrong)
            with self.assertRaises(ValueError):F.load(self.path)

    def test_no_validation_fit(self):
        self.train("a")
        self.rows=[dict(r,cost=[1,2,3],success=[0,0,0],x=[9.]*32,actor=[99.]*1024)
                   if r["split"]=="val" else r for r in self.rows]
        self.train("b")
        for group in V.GROUPS:
            a,b=[V.Value60(self.root/d/(group+".npz")) for d in ("a","b")]
            for k in a.params:np.testing.assert_array_equal(a.params[k],b.params[k])
            for x,h in (([0.]*33,[0.]*1024),([0.]*32,[0.]*1023),([np.inf]*32,[0.]*1024)):
                with self.assertRaises(ValueError):a.predict(x,h)

    def test_derivative(self):
        self.write(self.rows)
        data,_=F.load(self.path)
        params,_=F.fit(data,"intact")
        z=V.inputs("intact",params,data["x"],data["actor"])
        targets=(data["cost"]-params["cost_mean"])/np.maximum(1.,params["cost_sd"])
        def f():return F.objective(params,z,data["success"],targets)
        _,grad=f()
        for k,idx in (("w",(32,1)),("embedding",(0,3)),("out",(2,5,1)),("out",(1,3,0))):
            old=params[k][idx]
            params[k][idx]=old+1e-5
            up=f()[0]
            params[k][idx]=old-1e-5
            low=f()[0]
            params[k][idx]=old
            self.assertAlmostEqual((up-low)/2e-5,grad[k][idx],places=7)


if __name__=="__main__":unittest.main(verbosity=2)
