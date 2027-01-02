"""Sensor-only tracking tests with artificial observations and an independent plant."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np
import hl_policy
import hl_b
if find_spec("follow_policy") is not None:
    import follow_policy as policy
else:
    import hl_c as policy

Rule = policy.TrackingRule


class ServoTests(unittest.TestCase):
    def setUp(self):
        self.home = np.array([-.14,-.12,.01,0.,.6,0.,4.5]*2)
        self.goal = np.array([.1,-.26,-.216])
        self.measured = self.home[:7].copy()
        self.measured[:3] += self.goal - Rule.tip(self.measured)

    def test_gate_needs_position_depth_and_recent_confirmation(self):
        r = Rule(self.home)
        self.assertTrue(r.aligned(self.measured,self.goal,0,False)[0])
        for axis in range(3):
            other = self.goal.copy()
            other[axis] += .012
            self.assertFalse(r.aligned(self.measured,other,1,False)[0])
        self.assertFalse(r.aligned(self.measured,self.goal,r.FRESH+1,False)[0])
        self.assertFalse(r.aligned(self.measured,self.goal,0,True)[0])

    def run_reach(self,shift_at,amount,hidden=(),stuck=False):
        r = Rule(self.home)
        prev = self.home.copy()
        frames,events = [],[]
        pos = self.goal[:2]
        target = pos+amount
        def observation(image):
            x = np.zeros((3,2,3))
            x[0,0,:2] = target if image>=shift_at else pos
            x[0,0,2] = 0. if image in hidden else .94
            x[0,1] = [.24,-.48,.9]
            return x
        def point(history,c,k):
            a=history[-1]
            return a[c,k,:2].copy() if a is not None and a[c,k,2]>.45 else None
        with patch.object(hl_policy,"detect",observation),patch.object(policy,"detect",observation), \
             patch.object(hl_b,"row_evidence",observation),patch.object(hl_policy,"locate",point), \
             patch.object(policy,"locate",point):
            for q in range(28):
                state = self.home.copy() if stuck else prev.copy()
                out,row = r.step(q,q*5,state,prev)
                self.assertEqual(out.shape,(5,14))
                self.assertTrue(np.isfinite(out).all())
                if "tracking" in row:
                    log = row["tracking"]
                    self.assertEqual(q*5,log["step"])
                    if not log["close"]:
                        np.testing.assert_allclose(out[:,13],4.5)
                    events.append(log)
                frames.append(out)
                prev = out[-1].copy()
        return frames,events

    def test_occlusion_reacquire_both_directions(self):
        for shift in (-.028,.035):
            _,rows = self.run_reach(50,[0.,shift],{45,50,55,*range(70,141,5)})
            self.assertTrue(any(r["mode"]=="search" for r in rows))
            self.assertTrue(any(r["updated"] for r in rows))
            self.assertTrue(rows[-1]["close"])
            np.testing.assert_allclose(rows[-1]["target"],self.goal[:2]+[0.,shift])
            self.assertEqual([r["step"] for r in rows],list(range(20,rows[-1]["step"]+1,5)))

    def test_new_shift_after_the_first_replan(self):
        _,rows = self.run_reach(65,[.022,0.])
        self.assertTrue(rows[-1]["close"])
        self.assertTrue(any(r["updated"] and r["step"]>=70 for r in rows))

    def test_do_not_close_if_target_remains_invisible(self):
        frames,rows = self.run_reach(45,[.01,0.],set(range(45,150,5)))
        self.assertEqual(rows[-1]["mode"],"abort")
        self.assertFalse(any(r["close"] for r in rows))
        self.assertTrue(all(np.allclose(x[:,13],4.5) for x in frames))

    def test_actual_hand_must_reach_the_pick(self):
        _,rows = self.run_reach(40,[0.,0.],stuck=True)
        self.assertFalse(any(r["close"] for r in rows))
        self.assertEqual(rows[-1]["mode"],"abort")

    def test_first_clear_observation_can_veto_a_blind_close(self):
        _,rows = self.run_reach(70,[0.,.029])
        self.assertTrue(rows[-1]["close"])
        self.assertGreater(rows[-1]["step"],75)
        self.assertFalse(next(r for r in rows if r["step"]==70)["close"])
