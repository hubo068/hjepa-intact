"""Synthetic trajectories only. Physical score must not read policy logs."""
import importlib.util
import json
import unittest

import numpy as np

from score65 import _diagnose, _event, _overlap, score


class ProofTests(unittest.TestCase):
    def test_progress_and_duration_in_one_run(self):
        rel = np.zeros((61,3))
        continuously = np.ones(61, bool)
        progress = np.r_[np.linspace(100.,65.,20),np.full(41,65.)]
        self.assertTrue(_event(rel, continuously, continuously, progress)["event"])
        continuously[20] = False
        # The first run moves but is too short; the next is long but stationary.
        result = _event(rel, continuously, continuously, progress)
        self.assertFalse(result["event"])
        self.assertEqual(result["event_interval"], [22,61])
        self.assertEqual(result["progress_mm"], 0.)

    def test_no_splicing_or_unproven_contact(self):
        held = np.ones(59, bool)
        held[29] = False
        dist = np.arange(59, 0, -1)
        rel = np.zeros((59,3))
        self.assertFalse(_event(rel, held, held, dist)["event"])
        held[29] = True
        self.assertFalse(_event(rel, held, ~held, dist)["event"])
        rel[::2,1] = 9.
        self.assertFalse(_event(rel, held, held, dist)["event"])
        rel[::2,1] = 8.
        self.assertTrue(_event(rel, held, held, dist)["event"])

    def test_event_thresholds_and_overlap(self):
        held = np.ones(30, bool)
        dist = np.linspace(100., 80., 30)
        a = _event(np.zeros((30,3)), held, held, dist)
        self.assertTrue(a["event"])
        self.assertEqual(a["event_interval"], [1,30])
        self.assertEqual(_overlap(a,dict(a,event_interval=[30,59])),1)
        self.assertEqual(_overlap(a,dict(a,event_interval=[31,60])),0)
        self.assertEqual(_overlap(a,dict(a,event=False)),0)

    @staticmethod
    def diagnose(z, hand, jaw=2.):
        z = np.asarray(z, float)
        rel = np.zeros((len(z),3))
        rel[:,2] = z-np.asarray(hand)
        return _diagnose(rel, z, np.abs(rel[:,2]), np.broadcast_to(jaw,z.shape), 371)

    def test_downward_hand_and_object_is_not_slip(self):
        z = [55.]*5+[10.]*3+[55.]*6
        p = self.diagnose(z,z)
        self.assertEqual((p["first_proof"],p["first_dip"]), (375,378))
        self.assertEqual(p["drop_mm"],45.)
        self.assertEqual(p["status"],"dip")
        self.assertFalse(p["slip"] or p["separated"] or p["empty"])

    def test_closed_jaw_loss_and_open_separation(self):
        z = [55.]*5+[0.]*6
        p = self.diagnose(z,55.)
        self.assertEqual((p["status"],p["first_slip"]), ("slip",378))
        self.assertTrue(p["separated"])
        self.assertFalse(p["dip"] or p["empty"])
        p = self.diagnose(z,55.,[2.]*5+[4.5]+[2.]*5)
        self.assertEqual((p["status"],p["first_separation"]), ("separated",378))
        self.assertFalse(p["slip"])

    def test_empty_and_ambiguous_graze(self):
        p = self.diagnose([0.]*9,60.)
        self.assertEqual(p["status"],"empty")
        self.assertIsNone(p["drop_mm"])
        p = self.diagnose([55.]*4+[0.]*5,55.)
        self.assertEqual(p["status"],"unknown")
        self.assertFalse(p["slip"] or p["empty"])
        self.assertEqual(self.diagnose([55.]*9,55.)["status"],"held")


def episode(red_end=135, interrupt=False):
    """A full three-color success, optionally with a one-sample break."""
    names = ["red_brick","yellow_brick","green_brick","pink_paper","yellow_paper","green_paper"]
    arm = np.zeros((590,14))
    arm[:,[2,9]] = .5
    arm[:,[6,13]] = 4.5
    objects = np.zeros((590,6,13))
    objects[:,:,6] = 1.
    for c,end in enumerate([red_end,275,415]):
        a = 0 if c == 1 else 7
        block = objects[:,c]
        objects[:,c+3,0] = .2
        block[:,1] = objects[:,c+3,1] = .2*c
        lo,hi = end-19,end+21
        block[lo:hi,0] = np.linspace(0.,.2,hi-lo)
        block[hi:,0] = .2
        block[lo:hi,2] = .05
        arm[lo:hi,a:a+3] = block[lo:hi,:3]+[-.154,0.,.020]
        arm[lo:hi,a+6] = 2.
        if c == 0 and interrupt:
            block[end-1,2] = 0.
            arm[end-1,a+2] = .02
    hits = np.all(np.abs(objects[:,:3,:3]-objects[:,3:,:3]) < [.08,.12,.04], axis=(1,2))
    return arm,objects,hits,names,arm[0].copy(),np.ones(3,bool)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "legacy scoring dependencies required")
class FullEpisodeTests(unittest.TestCase):
    def test_original_and_new_scores(self):
        p = score(*episode())
        json.dumps(p,allow_nan=False)
        for k in ("native","passed","strict","bridge","event","home"):
            self.assertTrue(p[k],k)
        self.assertFalse(p["same_hand_overlap"])
        self.assertEqual(p["pieces"]["red"]["intervals"], [[117,156]])
        self.assertEqual(p["pieces"]["green"]["longest"],40)

    def test_distinct_clocks(self):
        p = score(*episode(interrupt=True))
        self.assertTrue(p["strict"])
        self.assertFalse(p["bridge"] or p["event"])
        p = score(*episode(red_end=200))
        self.assertFalse(p["strict"] or p["bridge"])
        self.assertTrue(p["event"])

    def test_reject_missing_steps_or_native_mismatch(self):
        arm,obj,hits,names,home,target = episode()
        with self.assertRaises(ValueError):
            score(arm[:-1],obj,hits,names,home,target)
        with self.assertRaises(AssertionError):
            score(arm,obj,~hits,names,home,target)


if __name__ == "__main__":
    unittest.main()
