"""Regression tests for the physics-only V0.5.2 demonstration selector."""
import importlib.util
import unittest
import numpy as np

from cache52 import COLORS, assess, resample, targets


def example():
    stages = (["settle"]*4+["approach"]*3+["descend","align"]+["close"]*2+
              ["squeeze"]+["lift"]*3+["check","carry","carry","carry"])
    xyz = np.zeros((len(stages)*5-1,3,3))
    xyz[:,:,2] = -.240
    xyz[5*13:,0,2] += .055
    rows = []
    for q,stage in enumerate(stages):
        points = xyz[max(0,5*q-1)]
        obs = np.r_[points[0]+[0.,0.,.174],0.,np.pi/2,0.,1.9,np.zeros(7)]
        events = []
        if q == 4:
            events.append(dict(kind="dispatch",job=dict(correction=False, object="red", leg="red", arm=0)))
        rows.append(dict(q=q, arm=0,color=0,leg="red",attempt=1,stage=stage,events=events, obs=obs,
                         objects={c+"_brick":list(p)+[0.,0.,0.,1.] for c,p in zip(COLORS,points)}))
    return rows,xyz


class Selector(unittest.TestCase):
    def test_only_same_skill_pairs(self):
        rows, xyz = example()
        stages = {"approach":"approach", "descend":"approach", "align":"approach",
                  "close":"grasp", "squeeze":"grasp", "lift":"lift", "check":"lift"}
        keep, audit = targets(rows, xyz, stages.get)
        self.assertEqual(set(keep),{4,5,6,7,9,10,12,13,14})
        self.assertEqual(sum(keep.values()),0)
        self.assertTrue(audit[0]["accepted"])

    def test_co_lift_and_brief_slip(self):
        rows, xyz = example()
        xyz[71,1,2] += .025
        self.assertEqual(assess(rows, xyz, 9)["reason"],"other_lift")
        xyz[71,1,2] -= .025
        xyz[71,0,2] -= .045
        self.assertEqual(assess(rows, xyz, 9)["reason"],"insufficient_hold")

    def test_distant_hand_or_reset(self):
        rows, xyz = example()
        self.assertEqual(assess(rows, xyz[:84], 9)["reason"],"truncated")
        rows[16]["obs"][0] += .05
        self.assertEqual(assess(rows, xyz, 9)["reason"],"not_near_pad")

    def test_retry_or_correction(self):
        rows, xyz = example()
        rows[4]["events"][0]["job"]["correction"] = True
        self.assertEqual(assess(rows, xyz, 9)["retry"],1)
        rows[4]["events"][0]["job"]["correction"] = False
        for r in rows:
            r["attempt"] = 2
        self.assertEqual(assess(rows, xyz, 9)["retry"],1)
        rows[16]["color"] = 2
        self.assertFalse(assess(rows, xyz, 9)["accepted"])

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "SO(3) requires scipy")
    def test_command_clock(self):
        t = np.arange(1,9)/30
        rows = np.zeros((8,14))
        rows[:,[0,5,6,9,10,13]] = t[:,None]
        y = resample(rows)
        np.testing.assert_allclose(y, rows[:5]*1.5, atol=1.e-10)


if __name__=="__main__":
    unittest.main()
