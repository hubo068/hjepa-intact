"""Synthetic, CPU-only checks for the supplementary paired simulation audit."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from audit53 import audit, episode, exact_flip, holm, paired, prepare_groups, response, settled


def fixture(color=0):
    # 0.02 m high for exactly 15 steps. Other cubes are 12 cm or more away.
    obs = np.zeros((28,14))
    obs[:,11] = np.pi/2
    obs[:,9] = .154
    obs[:,13] = 4.5
    c = np.zeros((140,3,3))
    c[:,:,0] = [.08,-.15,.20]
    c[98:113,color,2] = .02
    m = np.zeros((140,14))
    m[:,11] = np.pi/2
    m[:,9] = .154
    m[:,13] = 4.5
    m[79:,7] = c[0,color,0]
    m[80:,13] = 1.9
    obs[1:] = m[4:-1:5]
    seq = []
    for q,o in enumerate(obs):
        row = dict(q=q,arm=1,color=color,obs=o.tolist(),sent=m[5*q:5*q+5].tolist())
        if q==4:
            row["objects"] = {key+"_brick":[0,0,-.02,0,0,0,1]
                              for key in ("red","yellow","green")}
        seq.append(row)
    return seq,m,c


class Audit53(unittest.TestCase):
    def test_alignment_and_closing_time(self):
        rows,m,c = fixture()
        r = episode(rows,m,c,1,0)
        self.assertTrue(r["success"] and r["at80"])
        self.assertFalse(r["early"] or r["final"])
        self.assertEqual((r["first_measured"],r["near_step"],r["held_steps"]),(81,80,15))
        self.assertIsNone(r["clamp"])
        m[77,13]=1.90
        m[109,7]+=.06
        rows[22]["obs"][7]+=.06
        r = episode(rows,m,c,1,0)
        self.assertTrue(r["early"] and r["before_near"] and r["lift_only"])
        self.assertFalse(r["success"])
        m[24,7]=.1
        with self.assertRaises(AssertionError):
            episode(rows,m,c,1,0)

    def test_flags_and_opposite(self):
        rows,m,c = fixture(color=2)
        for row in rows[4:]:
            row.update(requested=row["sent"],safety=[["jaw","xyz"],[],[],[],[]])
        r = episode(rows,m,c,1,0)
        self.assertTrue(r["wrong"] and r["opposite_only"])
        self.assertEqual(r["projection_steps"],24)
        self.assertEqual(r["clamp"],.2)
        self.assertEqual(r["changed_steps"],0)

    def test_responses_cancel_common_drift(self):
        pair = [dict(success=True,axis_xy=[.07,0.],motion_xy_mm=[x,50]) for x in [45,25]]
        r=response("Full",42,*pair)
        self.assertAlmostEqual(r["along_mm"],20.)
        self.assertTrue(r["positive"])
        r=response("Swap",42,*pair[::-1])
        self.assertAlmostEqual(r["along_mm"],-20.)

    def test_layout_cluster(self):
        x={(i,c):c==0 for i in range(20) for c in (0,2)}
        y={k:not v for k,v in x.items()}
        r=paired(x,y,400)
        self.assertEqual((r["gain"],r["loss"],r["pp"],r["p_flip"]),(20,20,0.,1.))
        self.assertIsNone(r["ci95_pp"])
        self.assertEqual(exact_flip([2,2,2,2]),.125)
        self.assertEqual(exact_flip([-2,-1,-1]),.25)
        y.pop((1,0))
        with self.assertRaises(ValueError):paired(x,y,100)
        x.pop((1,0))
        with self.assertRaises(ValueError):paired(x,y,100)
        self.assertEqual(holm({"x":.02,"y":.031,"z":.005}),{"x":.04,"y":.04,"z":.015})

    def test_settled_and_duplicates(self):
        x=np.tile([0.,0.,0.,0.,0.,0.,1.],(3,1))
        y=x.copy()
        y[:,3:]*=-1
        self.assertTrue(settled({7:[x,y]})[0]["matched"])
        y[1,0]=.000011
        self.assertFalse(settled({7:[x,y]})[0]["matched"])
        with self.assertRaises(ValueError):
            prepare_groups([dict(seed=4,color=0,label="A")]*2)

    def test_audit_end_to_end(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            (base/"logs").mkdir()
            ids=list(range(20))
            jobs=[dict(split="train",name="missing_not_read")]
            def write(path,obj):
                path.write_text(json.dumps(obj),encoding="utf8")
            for label in ("Head","Full"):
                for b in range(2):
                    for c in (0,2):
                        name=f"{label}_{b}_{c}"
                        seeds=ids[b*10:b*10+10]
                        job=dict(split="test",name=name,arm=1,mode="free",label=label,
                                 color=c,packets=28,seeds=seeds)
                        jobs.append(job)
                        folder=base/"runs"/name
                        folder.mkdir(parents=True)
                        seq,m,pts=fixture(c)
                        if label=="Head" and c==0:pts[:,:,2]=0.
                        write(folder/"config.json",job)
                        write(folder/"results.json",[dict(i=i,seed=s,steps=140,probe=True)
                                                     for i,s in enumerate(seeds)])
                        with (folder/"trace.jsonl").open("w") as f:
                            for row in seq:
                                for i in range(10):
                                    print(json.dumps(dict(row,i=i)),file=f)
                        np.save(folder/"measured.npy",np.repeat(m[:,None],10,axis=1))
                        np.save(folder/"centers.npy",np.repeat(pts[:,None],10,axis=1))
            write(base/"logs/u_plan.json",dict(jobs=jobs,split=dict(train=[44],val=[55],test=ids)))
            report=audit("u",base,draws=80)
            self.assertEqual((report["n_matched"],report["n"]),(20,80))
            self.assertEqual(report["summary"]["Full"]["both"],20)
            self.assertEqual(report["effects"]["Full-Head"]["pp"],50.)
            self.assertEqual(len((base/"runs/u_report/scores.csv").read_text().splitlines()),81)


if __name__=="__main__":
    unittest.main()
