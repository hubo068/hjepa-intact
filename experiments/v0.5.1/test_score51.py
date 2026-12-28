import json
import unittest

import numpy as np

from score51 import pick_score


class PickScore(unittest.TestCase):
    def setUp(self):
        self.pts = np.zeros((60,3,3), dtype=np.float64)
        self.pts[:,:,0] = [0., -.15, .15]
        self.obs = np.zeros((12,14))
        self.obs[:,7] = 0.
        self.obs[:,9] = .154
        self.obs[:,11] = np.pi/2
        self.obs[:,13] = 1.9
        self.sent = np.repeat(self.obs[:,None,:],5,axis=1)

    def score(self, arm=1, color=0):
        r = pick_score(self.pts,self.obs,self.sent,arm,color,centers=True)
        json.dumps(r,allow_nan=False)
        return r

    def test_success_with_fifteen(self):
        self.pts[20:35,0,2] = .02
        self.obs[5:8,9] += .02
        r = self.score()
        self.assertTrue(r["success"])
        self.assertFalse(r["wrong"])
        self.assertEqual(r["stable_step"],35)
        self.assertEqual(r["held_steps"],15)
        self.assertFalse(self.score(arm=0)["success"])
        self.assertTrue(self.score(color=2)["wrong"])
        alt = pick_score(self.pts-[0,0,.02],self.obs,self.sent,1,0)
        self.assertTrue(alt["success"])

    def test_simultaneous_stable_other(self):
        self.pts[20:,0,2] = .020
        self.pts[20:,2,:] = [.02,0.,.02]
        r = self.score()
        self.assertTrue(r["multi"] and r["wrong"] and r["target_held"])
        self.assertFalse(r["success"])

    def test_no_tail_certification(self):
        self.pts[41:,0,2] = .025
        r = self.score()
        self.assertEqual(r["held_steps"],14)
        self.assertEqual(r["ignored_tail_steps"],5)
        self.assertTrue(r["lift_only"])
        self.assertFalse(r["success"])

    def test_no_command_proxy(self):
        self.pts[20:,0,2] = .02
        self.obs[4:,7] = .1
        r = self.score()
        self.assertFalse(r["success"])
        self.assertAlmostEqual(r["min_mm"],100.)
        self.obs[4:,7] = 0.
        self.sent[:,:,:] = 3.
        self.assertTrue(self.score()["success"])

    def test_interruptions(self):
        self.pts[20:,0,2] = .025
        for i in (33,46):
            self.pts[i,0,2] = .019
        self.assertFalse(self.score()["success"])
        self.pts[20:,0,2] = .025
        self.obs[[6,9],7] = .08
        self.assertFalse(self.score()["success"])

    def test_suspected_slip_vs_opening(self):
        self.pts[20:36,0,2] = .05
        self.obs[5:,9] += .05
        r = self.score()
        self.assertTrue(r["success"] and r["slip"])
        self.assertFalse(r["held_at_last"])
        self.obs[8:,13] = 4.5
        r = self.score()
        self.assertTrue(r["success"])
        self.assertFalse(r["slip"])
        self.assertEqual(r["per_color"]["red"]["open_loss_step"],40)

    def test_warmup_and_invalid(self):
        self.pts[:19,0,2] = .05
        r = self.score()
        self.assertFalse(r["success"] or r["lift_only"])
        with self.assertRaises(ValueError): pick_score(self.pts,self.obs[1:],self.sent,1,0)
        self.obs[4,13] = np.nan
        with self.assertRaises(ValueError): self.score()


if __name__ == "__main__":
    unittest.main()
