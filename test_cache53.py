"""CPU-only tests for paired V0.5.2 demonstration selection and packet timing."""
import json
import unittest

import numpy as np
import cache53 as cache


def example():
    jobs = [dict(name=part+str(color), split=part, arm=1, color=color, mode="geometry",
                 packets=28, seeds=list(range(first,first+10)))
            for part,first in (("train",0),("val",10)) for color in (0,2)]
    # Neither of these entries should be dereferenced for rollout data.
    jobs.extend([dict(split="test"), dict(split="train",mode="free")])
    return dict(jobs=jobs,split={"train":list(range(10)),"val":list(range(10,20)),"test":[20]})


def sample(color, lose=False):
    pts = np.zeros((140,3,3))
    pts[:,:,0] = [0.,.1,.2]
    pts[:,:,2] = -.22
    pts[70:,color,2] += .03
    if lose:
        pts[110:,color,2] -= .03
    arm = np.zeros((140,14))
    arm[:,7:10] = pts[:,color] - [.154,0.,0.]
    init = {c+"_brick":list(p-[0,0,.02])+[0.,0.,0.,1.] for c,p in zip(cache.COLORS,pts[19])}
    seq = [dict(q=q, i=0, color=color, arm=1, obs=arm[max(0,q*5-1)].tolist(),
                sent=arm[q*5:q*5+5].tolist(), det=np.zeros((3,2,3)), stage="settle" if q<4 else "lift",
                objects=init) for q in range(28)]
    item = cache.score_slot(seq,pts,arm,9,color,"demo",0)
    item["split"] = "train"
    return item,seq


class Stream:
    def __init__(self, missing=False, drift=False):
        self.missing, self.drift = missing, drift
        self.next_q = 0

    def read(self,q,state,ims,det,stage,color):
        assert q == self.next_q and ims == q
        self.next_q += 1
        target = None if q<4 or self.missing else [color,.001*q if self.drift else 0.,-.22]
        return dict(zstate=state, anchor=state, prev=np.tile(state,(5,1)), x=np.ones(149), target=target)


class PairedCache(unittest.TestCase):
    def test_restrict_access_and_splits(self):
        jobs, seeds = cache.inventory(example())
        self.assertEqual(len(jobs),4)
        self.assertEqual(set(seeds),set(range(20)))
        p = example()
        p["split"]["test"].append(12)
        with self.assertRaises(ValueError):
            cache.inventory(p)
        p = example()
        p["jobs"][2]["seeds"][0] = 1
        with self.assertRaises(ValueError):
            cache.inventory(p)

    def test_reject_duplicate_and_orphan(self):
        p = example()
        p["jobs"][0]["seeds"][1] = 0
        with self.assertRaises(ValueError):
            cache.inventory(p)
        p = example()
        p["jobs"].pop(1)
        with self.assertRaises(ValueError):
            cache.inventory(p)

    def test_orientation_sign_normalization_and_threshold(self):
        p = np.zeros((3,7))
        p[:,6] = 1
        q = p.copy()
        q[:,6] = -.99999999
        self.assertTrue(cache.matched(p,q)["matched"])
        q[1,0] = .000011
        self.assertFalse(cache.matched(p,q)["matched"])
        q[1,0] = 0
        q[2,5] = np.sin(np.deg2rad(.006))
        self.assertAlmostEqual(cache.matched(p,q)["deg"],.012,places=6)
        self.assertFalse(cache.matched(p,q)["matched"])
        with self.assertRaises(ValueError):
            cache.matched(p,np.zeros_like(q))

    def test_exclusive_still_held(self):
        a,b = sample(0),sample(2)
        self.assertEqual(cache.quality({0:a,2:b})["reasons"],[])
        c = sample(2,lose=True)
        self.assertTrue(c[0]["score"]["success"])
        self.assertFalse(c[0]["held_at_last"])
        self.assertIn("green_failed_hold",cache.quality({0:a,2:c})["reasons"])
        json.dumps(c[0],allow_nan=False)

    def test_native_labels_and_paired_coverage(self):
        out = []
        for color in (0,2):
            item, seq = sample(color)
            stream = Stream()
            data = cache.extract(item,seq,stream,int,int)
            self.assertEqual(stream.next_q,28)
            self.assertEqual(len(data),24)
            for row in data:
                np.testing.assert_array_equal(row["y"],seq[row["q"]]["sent"])
                row["z"] = np.zeros(384)
            out.extend(data)
        packed = cache.pack(out,[9])
        self.assertEqual(packed["y"].shape,(48,5,14))
        self.assertEqual(packed["y"].dtype,np.float32)
        self.assertEqual(packed["q"].tolist(), list(range(4,28))*2)
        self.assertEqual(packed["color"].tolist(), [0]*24+[2]*24)
        with self.assertRaises(ValueError):
            cache.pack(out[:-1],[9])

    def test_invisible_or_changing_target(self):
        item, seq = sample(0)
        self.assertEqual(cache.extract(item,seq,Stream(missing=True),int,int),[])
        with self.assertRaises(AssertionError):
            cache.extract(item,seq,Stream(drift=True),int,int)


if __name__=="__main__":
    unittest.main()
