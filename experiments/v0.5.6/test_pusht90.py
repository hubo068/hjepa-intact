"""Pure indexing tests. Set PUSH90_CACHE to add a pinned archive check."""
import os
import unittest
from unittest.mock import patch

import numpy as np

import pusht90 as p


def synthetic_rows():
    # No imitation data. These integer-valued rows only exercise the indexer.
    ids = np.sort(np.concatenate(list(p.split_ids().values())))
    act = np.arange(len(ids)*45*2,dtype=np.float32).reshape(-1,2)
    d = dict(episode=np.repeat(ids,45), step=np.tile(np.arange(45),len(ids)),
             action=act, mean=np.array([4.,6.],np.float32), std=np.array([2.,3.],np.float32))
    return d


def fake_image(d, i):
    return int(i) % 251


class Windows(unittest.TestCase):
    def test_holdout_not_in_normalizer(self):
        d = synthetic_rows()
        train, val = p.indices(d, "train"), p.indices(d, "val")
        self.assertEqual((len(train),len(val)),(72*6,8*6))
        self.assertFalse(np.intersect1d(d["episode"][train],d["episode"][val]).size)
        self.assertEqual(len(np.unique(d["episode"]//p.GROUP)),80)
        mu, sd = p.normalize(d)
        hold = np.isin(d["episode"],d["episode"][val])
        np.testing.assert_array_equal(sd,d["action"][~hold].std(0,ddof=1))
        d["action"][hold] += 1000
        np.testing.assert_array_equal((mu,sd),p.normalize(d))

    @patch.object(p,"_frame",fake_image)
    def test_padding_grounded_at_boundary(self):
        d = synthetic_rows()
        batch = p.batch(d,[45,47,50])
        first = np.vstack((np.zeros((3,2)),d["action"][45:47]))
        expected = np.stack([np.zeros((5,2)),first,d["action"][45:50]])
        np.testing.assert_allclose(batch["prev"][:,0],(expected-d["mean"])/d["std"],rtol=1e-6)
        np.testing.assert_array_equal(batch["prev"][:,1:],batch["actions"][:,:-1])
        self.assertEqual(batch["actions"].shape,(3,7,5,2))
        self.assertEqual(batch["images"].shape,(3,8,3,224,224))
        np.testing.assert_array_equal(batch["images"][1,:,0,0,0],47+5*np.arange(8))
        self.assertEqual(int(batch["images"][0,5,0,0,0]),45+25)
        expected = ((d["action"][47:82]-d["mean"])/d["std"]).reshape(7,5,2)
        np.testing.assert_array_equal(batch["actions"][1],expected)

    @patch.object(p,"_frame",fake_image)
    def test_bad_indices_and_unobserved_rows(self):
        d = synthetic_rows()
        for ix in ([-1], [6], [len(d["step"])-39], [45.0], [], [[45]]):
            with self.assertRaises(ValueError):
                p.batch(d,ix)
        before=p.batch(d,[45])
        d["action"][45:] += 12.
        after=p.batch(d,[45])
        np.testing.assert_array_equal(before["prev"][:,0],after["prev"][:,0])
        self.assertFalse(np.array_equal(before["actions"],after["actions"]))
        with self.assertRaises(ValueError):
            p.indices(d,"test")

    @unittest.skipUnless(os.environ.get("PUSH90_CACHE"),"set PUSH90_CACHE to check the private data file")
    def test_pinned_source(self):
        d=p.load(os.environ["PUSH90_CACHE"])
        train,val=p.indices(d,"train"),p.indices(d,"val")
        self.assertEqual((len(train),len(val)),(6024,704))
        b=p.batch(d,np.r_[train[0],train[-1],val[0],val[-1]])
        self.assertEqual(b["images"].dtype,np.uint8)
        self.assertTrue(np.isfinite(b["actions"]).all())
        self.assertEqual(len(np.unique(b["episode"])),4)
        d["pixels"][12] ^= 1
        with self.assertRaises(ValueError):
            p._verify(d)


if __name__=="__main__":
    unittest.main()
