"""Synthetic, in-memory tests only. No recordings, caches or model imports."""
import io
import unittest
from unittest.mock import patch

import numpy as np

import triplet62 as T
import windows62 as W


def episode(n, shift=0.):
    t = np.arange(n,dtype=np.float32)
    x = np.zeros((n,56),np.float32)
    x[:,0] = shift+t*.01
    x[:,5] = t*.035
    x[:,6] = 4.-t*.03
    x[:,8] = -.15-t*.02
    x[:,13] = t*.12
    x[:,14:] = 999.
    a = np.roll(x,-1,axis=0)
    a[-1] = -1234.
    y = np.broadcast_to((t+shift)[:,None,None],(n,3,384)).astype(np.float16)
    ts = t.astype(float)/20.
    return dict(state=x,action=a,action_valid=t<n-1,dino=y,timestamp=ts,
                camera_time=np.repeat(ts[:,None],3,axis=1))


def rotation(e):
    x,y,z = e
    c,d,f = np.cos(e)
    s,t,u = np.sin(e)
    return (np.array([[f,-u,0],[u,f,0],[0,0,1]]) @
            np.array([[d,0,t],[0,1,0],[-t,0,d]]) @
            np.array([[1,0,0],[0,c,-s],[0,s,c]]))


class Geometry(unittest.TestCase):
    def test_relative_is_local_and_jaw_is_absolute(self):
        s = np.zeros(14)
        s[[0,5,6,7,13]] = [.12,np.pi/2,4.,-.09,2.]
        p = s.copy()
        p[[0,3,6,7,13]] = [.19,np.pi/2,2.5,-.08,3.75]
        z = W.encode(s,p)
        # Rz(90).T Rz(90) Rx(90) is a rotation around local X.
        np.testing.assert_allclose(z,[.07,0,0,np.pi/2,0,0,2.5,.01,0,0,0,0,0,3.75],atol=1.e-12)

    def test_branch_cut_gimbal_and_batched_inverse(self):
        s = np.zeros(14)
        s[5] = np.pi-.01
        p = s.copy()
        p[5] = -np.pi+.01
        self.assertAlmostEqual(W.encode(s,p)[5],.02)
        rng = np.random.default_rng(62)
        s = rng.uniform(-3,3,(4,14))
        p = rng.uniform(-3,3,(4,5,14))
        p[0,0,4],p[1,2,11] = np.pi/2,-np.pi/2
        z = W.encode(s,p)
        pred = W.decode(s,z)
        for k in (0,7):
            np.testing.assert_allclose(pred[...,k:k+3],p[...,k:k+3],atol=1.e-12)
            np.testing.assert_array_equal(pred[...,k+6],p[...,k+6])
            self.assertTrue(np.all(np.linalg.norm(z[...,k+3:k+6],axis=-1) <= np.pi))
            for a,b in zip(pred.reshape(-1,14),p.reshape(-1,14)):
                np.testing.assert_allclose(rotation(a[k+3:k+6]),rotation(b[k+3:k+6]),atol=1.e-10)


class Timing(unittest.TestCase):
    def test_short_and_last_valid(self):
        for n,expected in ((6,[]),(10,[]),(11,[5]),(15,[5]),(16,[5,10]),(26,[5,10,15,20])):
            x = episode(n)
            r = W.windows(0,1,x)
            self.assertEqual(r["t"].tolist(),expected)
            self.assertEqual(r["raw"].shape,(len(expected),5,14))
            for i,t in enumerate(expected):
                np.testing.assert_array_equal(r["raw"][i],x["state"][t+1:t+6,:14])
                np.testing.assert_array_equal(r["dino_seq"][i],x["dino"][t-4:t+1])
                np.testing.assert_array_equal(r["state_seq"][i],x["state"][t-4:t+1,:14])
                np.testing.assert_array_equal(r["prev_action"][i],x["action"][t-5:t,:14])
                self.assertTrue(r["valid_seq"][i].all())
                np.testing.assert_array_equal(r["time_seq"][i],x["timestamp"][t-4:t+1])
                self.assertEqual(r["long_valid"][i],t+20<n)
                np.testing.assert_array_equal(r["long_dino"][i],x["dino"][min(t+20,n-1)])
                np.testing.assert_array_equal(r["future_dino"][i],x["dino"][t+5])
                np.testing.assert_allclose(r["history"][i],
                                           x["state"][t-5:t,:14],atol=1.e-6)

    def test_no_past_command_or_future_leakage(self):
        x = episode(11)
        a = W.windows(1,2,x)
        x["action"][:5] -= 1.
        x["state"][6:,0] += 80.
        x["action"][5:10] = x["state"][6:]
        x["dino"][6:] = 42.
        b = W.windows(1,2,x)
        for k in ("state_seq","history","dino_seq","task","t","ep"):
            np.testing.assert_array_equal(a[k],b[k])
        for k in ("raw","prev_action","future_state","future_dino"):
            self.assertFalse(np.array_equal(a[k],b[k]))

    def test_invalid_supervision_rejected(self):
        for k in ("camera_time","timestamp","action_valid"):
            x = episode(11)
            x[k][9] = 0
            with self.assertRaises(ValueError):
                W.windows(0,0,x)


class Cache(unittest.TestCase):
    def setUp(self):
        self.files = {}
        self.raw = {(task,e):episode(11+5*e, 1000.*(e==2)+i*2+e)
                    for i,task in enumerate(T.TASKS) for e in (0,1,2)}
        rows = [dict(task=t,ep=e,part="dev" if e<2 else "val",raw="raw",visual="vis",
                     n=len(x["state"])) for (t,e),x in self.raw.items()]
        self.meta = dict(rows=rows,split_sha="split.json",backbone="test",fps=20,views=T.VIEWS)
        def write(path,data):
            stream = io.BytesIO()
            np.savez(stream,**data)
            self.files[path] = stream.getvalue()
        np_load = np.load
        def records(part):
            return ((t,e) for t,e in self.raw if ("dev" if e<2 else "val")==part)
        self.v01 = {k:dict(mean=[.15]*14,std=[.7]*14) for k in ("state","action")}
        patches = [
            patch.object(T,"read",side_effect=lambda p:self.v01 if p==W.V01 else self.meta),
            patch.object(T,"write",side_effect=write),
            patch.object(T,"records",side_effect=records),
            patch.object(T,"paths",return_value=("raw","vis")),
            patch.object(T,"sha",side_effect=lambda path:getattr(path,"name",path)),
            patch.object(T,"load",side_effect=lambda t,e:self.raw[t,e]),
            patch.object(np,"load",side_effect=lambda p,**kw:np_load(io.BytesIO(self.files[p]),**kw))]
        for obj in patches:
            obj.start()
            self.addCleanup(obj.stop)

    def test_joint_constants_boundaries_and_scoring(self):
        self.assertEqual(sum(W.build("dev")["dev"].values()),9)
        self.assertTrue(all(args.args[1] < 2 for args in T.load.call_args_list))
        d,norm = W.load()
        self.assertEqual(len(set(zip(d["task"],d["ep"],d["t"]))),9)
        np.testing.assert_allclose(norm["sm"],.15)
        np.testing.assert_allclose(norm["ss"],.7)
        self.assertEqual(norm["rep"],"R2")
        encoded = W.encode(d["s0"],d["raw"])
        np.testing.assert_allclose(norm["am"],encoded.mean((0,1)),atol=1.e-6)
        self.assertTrue(np.all(norm["astd"] > 0))
        W.build("val")
        ds = W.Dataset("val",T.TASKS[1])
        self.assertEqual(len(ds),3)
        self.assertEqual(ds[[0,2]]["t"].tolist(),[5,15])
        self.assertEqual(ds[1]["task"],1)
        self.assertFalse(set(W.INPUTS) & set(W.TARGETS))
        for k in norm:
            np.testing.assert_array_equal(ds.norm[k],norm[k])
        val = ds[:]
        self.assertGreater(val["state"][0,0],100.)
        self.assertEqual(val["dino"].dtype,np.float32)
        self.assertEqual(val["task"].dtype,np.int64)
        np.testing.assert_array_equal(val["g0"],val["s0"][:,[6,13]])
        np.testing.assert_allclose(val["future_state"]*norm["ss"]+norm["sm"],val["raw"][:,-1],atol=1.e-5)
        decoded = W.decode(val["s0"],val["action"]*norm["astd"]+norm["am"])
        np.testing.assert_allclose(decoded,val["raw"],atol=1.e-5)
        self.assertEqual(len(W.Dataset("dev",2)),3)

    def test_real_labels_and_recorded_history(self):
        x = self.raw[T.TASKS[0],0]
        x["action"][0,0] += .125
        x["action"][9,1] += .05
        W.build("dev")
        for rep in ("R1","R2"):
            d,norm = W.load("dev",0,rep)
            self.assertEqual(norm["rep"],rep)
            self.assertAlmostEqual(d["future_state"][0,1]*norm["ss"][1]+norm["sm"][1],0.)
            self.assertAlmostEqual(d["raw"][0,-1,1],.05)
            self.assertAlmostEqual(d["tracking"][0,0,0]*norm["astd"][0],.125)
            for k,raw in (("history",x["state"][:5]),("prev_action",x["action"][:5]),
                          ("action",x["action"][5:10])):
                restored = W.decode(d["s0"][0],d[k][0]*norm["astd"]+norm["am"],rep)
                np.testing.assert_allclose(restored,raw[:,:14],atol=1.e-6)
            if rep == "R1":
                np.testing.assert_allclose(norm["astd"],.7)
            np.testing.assert_allclose(d["state"],d["state_seq"][:,-1])
            np.testing.assert_allclose(d["dino"],d["dino_seq"][:,-1])

    def test_sealed_and_stale(self):
        for fun in (W.load,W.build):
            with self.assertRaises(ValueError):
                fun("holdout")
        T.load.assert_not_called()
        W.build()
        self.meta["rows"][0]["raw"] = "replaced"
        with self.assertRaises(ValueError):
            W.load("val")
        with self.assertRaises(ValueError):
            W.build("dev")


if __name__ == "__main__":
    unittest.main()
