"""Synthetic observations only. No controller or physics is launched."""
from contextlib import nullcontext
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

import shadow100 as s


def _npz(**arrays):
    b = BytesIO()
    np.savez_compressed(b, **arrays)
    return b.getvalue()


class Shadow(unittest.TestCase):
    def test_source_state_and_no_counterfactual_feedback(self):
        name = "v056_fork100_Full_3073_0"
        job = dict(run=name,training=3073,policy="Full",seeds=list(range(10)),
                   use="one",recovery=False,weights="f")
        arm = np.zeros((590,10,14))
        objects = np.zeros((590,10,3,10))
        objects[...,0] = np.arange(590)[:,None,None]/1000
        obs = {k:np.zeros((10,114,2)) for k in s.INPUT}
        obs["ids"][:] = 1
        obs["prev"][:,:,0] = np.arange(114)
        raw = np.zeros((10,114,5,14))
        data = {"config.json":json.dumps(dict(job=job,objects=[c+"_brick" for c in
                    ("red","yellow","green")])).encode(),
                "state.npz":_npz(arm=arm,commands=arm,objects=objects),
                "deployed.npz":_npz(**obs,raw=raw,sent=raw,affine=raw)}
        record = dict(job=name,rows=[dict(seed=i) for i in job["seeds"]],
                      source={k:s._digest(v) for k,v in data.items()})
        tensor = lambda a: SimpleNamespace(numpy=lambda:a)
        def step(actor,x,cache,mode):
            self.assertEqual(set(x),set(s.INPUT))
            self.assertEqual(x["prev"].shape,(10,2))
            self.assertTrue((x["prev"][:,0] == len(seen)//2).all())
            x["prev"][:] = -123
            seen.append(actor)
            return tensor(raw[:,0]+actor),tensor(raw[:,0]),None,None,None
        def project(last,pred):
            self.assertTrue((last == 0).all())
            return pred*.5,[]
        mocks = dict(torch=SimpleNamespace(inference_mode=nullcontext,long=int,float32=np.float32,
                                      tensor=lambda a,dtype:a.astype(dtype)),
                     sensor65=SimpleNamespace(wrist=lambda a:a,tcp=lambda a:a),
                     actor97=SimpleNamespace(step=step),pick51=SimpleNamespace(project=project),
                     measure57=SimpleNamespace(xyz=lambda v,h:v[:,:3]))
        with patch.dict("sys.modules",mocks),patch.object(Path,"read_bytes",lambda p:data[p.name]):
            seen = []
            batch, rows, samples = s._one(record,"Full",3073,dict(Full=0,C101=.01))
            self.assertEqual(seen,[0,.01]*114)
            self.assertEqual((batch["packets"],len(rows),len(samples)),(1140,120,120))
            self.assertEqual(batch["errors"]["raw"],0.)
            at = next(r for r in rows if r["q"] == 68 and r["actor"] == "Full")
            self.assertAlmostEqual(at["xy"],339.)
            self.assertEqual(samples[1,68,"C101"][2][4,7],.005)
            data["state.npz"] += b"!"
            with self.assertRaises(AssertionError):
                s._one(record,"Full",3073,{})

    def test_delta_axes_and_fifth_step(self):
        a = tuple(np.zeros((5,14)) for _ in range(3))
        b = tuple(v.copy() for v in a)
        b[2][-1,7] = .020
        b[2][-1,13] = .7
        b[1][-1,0] = -.030
        d = s._difference(a,b,1)
        self.assertEqual((d["sent_gap"],d["packet_gap"],d["jaw_gap"]),(20.,4.,.7))
        self.assertEqual(d["left"]["ref_gap"],30.)
        self.assertEqual(d["left"]["sent_gap"],0.)

    def test_all_inputs_are_paired_once(self):
        blank = np.zeros((5,14))
        packet = (blank,blank,blank)
        diff = s._difference(packet,packet,0)
        v = s._values(np.zeros(3),blank[0],blank[0],*packet,0)
        rows = [dict(q=q,actor=g,history=h,seed=r,training=t,target=False,
                     change_actor=diff,change_history=diff,**v)
                for t in s.RUNS for q in s.CUTS for h in s.ACTORS for r in range(10) for g in s.ACTORS]
        tables,captions = s.summarize(rows)
        self.assertEqual(len(captions),2)
        self.assertEqual([len(p.splitlines()) for p in tables],[14,14])
        with self.assertRaises(AssertionError):
            s.summarize(rows[1:])
        with self.assertRaises(AssertionError):
            s.summarize(rows[:-1]+rows[:1])


if __name__ == "__main__":
    unittest.main()
