"""Historical packet alignment, intact denominators and independent projections."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import shadow115 as s


def archive(**fields):
    f = BytesIO()
    np.savez(f, **fields)
    return f.getvalue()


class Shadow115(unittest.TestCase):
    def test_probe_alignment_and_both_packet_ends(self):
        out = np.zeros((114,5,14))
        out[...,7] = .25
        out[8,0,7] = .102
        out[8,-1,7] = .104
        out[12,2,7] = .015
        out[-1,-1,7] = .105
        probes = s._probes(dict(first=61,min_step=83,crossing=83))
        v = s._summary(out,np.array([.02,0]),probes)
        p = v["by_step"]
        self.assertEqual(v["n_near"],2)
        self.assertEqual(v["at"],83)
        self.assertEqual(p["before_entry"]["end"],60)
        self.assertEqual(p["entry"]["end"],65)
        self.assertAlmostEqual(p["s65"]["min_mm"],102)
        self.assertAlmostEqual(p["s65"]["xy_mm"],84)
        self.assertAlmostEqual(p["closing"]["at_xy_mm"],5)
        self.assertAlmostEqual(p["closing"]["xy_mm"],230)
        self.assertEqual(p["closing"]["end"],85)
        self.assertNotIn("entry",s._probes(dict(first=None,min_step=380,crossing=83)))

    def test_projector_has_no_shadow_history(self):
        history = np.arange(28.).reshape(2,14)
        raw = np.ones((2,5,14))
        def project(last,pred):
            last[:] += 3.
            return last+pred, []
        expected = s._project(history,raw,lambda x:x,project)
        np.testing.assert_array_equal(expected[:,0],history+4.)
        np.testing.assert_array_equal(history,np.arange(28.).reshape(2,14))

    def test_read_only_replay_and_anchored_comparison(self):
        job = dict(run="old", policy="G6Half", training=3073, weights="sha",
                   key="G6_3073", dir="v056_fit107", seeds=list(range(10)),
                   use="one", recovery=False, fallback=True)
        cmd = np.zeros((590,10,14))
        arm = cmd.copy()
        arm[...,7] = .25
        arm[379,:,7] = .015
        arm[:82,:,13] = 4.
        obs = {k:np.zeros((10,114,2)) for k in s.KEYS}
        obs["ids"][:,:54,1] = np.arange(1,55)
        obs["goals"] = np.zeros((10,114,2,4))
        obs["prev"][:,:,1] = np.arange(114)
        zeros = np.zeros((10,114,5,14))
        data = {"config.json":json.dumps(dict(job=job)).encode(),
                "state.npz":archive(arm=arm,commands=cmd),
                "deployed.npz":archive(**obs,raw=zeros,affine=zeros,sent=zeros,decoded=zeros)}
        record = dict(job="old",rows=[dict(seed=i, training=3073, group="G6Half",
            near=1, min_step=380, min_mm=15., targets=[True]*3, red=dict(crossing=83))
            for i in range(10)],source={k:hashlib.sha256(v).hexdigest() for k,v in data.items()})
        actors = dict(zip(s.GROUPS,range(len(s.GROUPS))))
        seen = []
        def step(actor,x,cache,mode):
            self.assertEqual(set(x),set(s.KEYS))
            self.assertTrue((x["prev"][:,1] == len(seen)%114).all())
            x["prev"][:] = 1.e6
            seen.append(actor)
            pred = zeros[:,0].copy()
            pred[:,:,7] = actor*.05
            return SimpleNamespace(numpy=lambda:pred),SimpleNamespace(numpy=lambda:zeros[:,0]),None,None,None
        def project(last,decoded):
            self.assertFalse(last.any())
            return decoded*.5, []
        mocks = dict(torch=SimpleNamespace(long=int,float32=np.float32,tensor=lambda a,dtype:a.astype(dtype)),
            pick51=SimpleNamespace(project=project), live113=SimpleNamespace(audited_step=step),
            score51=SimpleNamespace(_tcp=lambda pose:pose[:,:3]),
            trace87=SimpleNamespace(rising=lambda jaw,lo,hi:np.nonzero(jaw<3.2)[0][0]),
            sensor65=SimpleNamespace(wrist=lambda a:a,tcp=lambda a:a,
                 measurements=lambda a,b:(obs["robot"],obs["prev"])))
        with patch.dict("sys.modules",mocks),patch.object(Path,"read_bytes",lambda p:data[p.name]):
            rows, batch = s._panel(record,actors,job)
            self.assertEqual(len(rows),10)
            self.assertEqual(len(seen),len(s.GROUPS)*114)
            self.assertEqual(batch["errors"]["archived_sent"],0.)
            self.assertEqual(rows[0]["first"],380)
            self.assertEqual(rows[0]["models"]["D0"]["raw"]["n_near"],0)
            pair = rows[0]["models"]["D12"]
            self.assertAlmostEqual(pair["raw"]["by_step"]["closing"]["xy_mm"],200.)
            self.assertAlmostEqual(pair["sent"]["by_step"]["closest"]["mm"],100.)
            self.assertEqual(pair["sent"]["n_near"],114)
            data["state.npz"] += b"!"
            with self.assertRaises(ValueError):
                s._panel(record,actors,job)


if __name__ == "__main__":
    unittest.main()
