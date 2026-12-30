"""Synthetic one-based control steps. No archived demonstrations required."""
import json
import unittest
import numpy as np

from objects68 import DECISIONS, _grips, events, evaluate, labels


def row(step):
    i = (step-20)//5
    assert DECISIONS[i] == step
    return i


class LabelTests(unittest.TestCase):
    def setUp(self):
        self.names = ["green_brick", "yellow_brick", "pink_paper", "red_brick"]
        self.obj = np.zeros((590, len(self.names), 13))
        self.obj[:, :, 6] = 1.
        self.obj[:, :, 1] = [.25, -.15, .2, 0.]
        self.arm = np.zeros((590,14))
        self.arm[:, [0,7]] = -.154
        self.arm[:, 1] = -.15
        self.arm[:, [2,9]] = .020
        self.arm[:, [6,13]] = 4.5
        self.ids = np.zeros((114,2), int)
        self.ids[:,1] = 1

    def red(self, first, last, height=.050, tip=.050, jaw=2.):
        s = slice(first-1,last)
        self.obj[s, 3, 2] = height
        self.arm[s,9] = tip+.020
        self.arm[s,13] = jaw

    def targets(self):
        return labels(self.arm,self.obj,self.names,self.ids)

    def slips(self):
        return events(self.arm,self.obj,self.names)["red"]

    def test_target_coordinates_and_last_packet(self):
        self.ids[0,0] = 55
        self.ids[1:,1] = 109
        self.ids[-1] = [108,162]
        # Rotate red's local +Z to +X. Non-unit quaternion is normalized.
        self.obj[24,3,3:7] = [0.,1.,0.,1.]
        self.obj[24,3,0] = .23
        self.arm[24,7] = .1
        self.arm[24,12] = np.pi/2
        self.obj[39,3,0] = .13
        self.obj[589,0,0] = .42
        y = self.targets()
        self.assertEqual(set(y),{"future","valid","hold","risk","lost"})
        for k,v in y.items():
            self.assertEqual(v.dtype,np.float32)
            self.assertEqual(v.shape,(114,2,2,6) if k=="future" else (114,2,2))
        np.testing.assert_allclose(y["future"][0,1,0], [.25,0.,0.,.15,-.154,-.02],atol=1.e-7)
        # The decision at 20 targets red, even though the next token is green.
        np.testing.assert_allclose(y["future"][0,1,1,:3],[.13,0.,.02])
        np.testing.assert_allclose(y["future"][0,0,0],[0.,-.15,.02,0.,0.,0.],atol=1.e-7)
        np.testing.assert_allclose(y["future"][-1,1,0], [.42,.25,.02,.42,.25,0.])
        np.testing.assert_array_equal(y["valid"][-1],[[1,0],[1,0]])
        np.testing.assert_array_equal(y["valid"][-4:,1,1],[1,0,0,0])
        self.assertFalse(y["future"][-1,:,1].any())
        self.assertFalse(y["future"][1:-1,0].any())

    def test_right_arm_targets_and_left_grasp_are_independent(self):
        self.ids[:] = [55,109]
        self.arm[20:40,2] = .10
        self.arm[20:40,6] = 2.
        self.obj[20:40,1,2] = .08
        self.red(21,40)
        y = self.targets()
        self.assertTrue(y["hold"][0,0].all())
        self.assertFalse(y["hold"][:,1].any())
        self.assertFalse(y["risk"][:,1].any())

    def test_proof_is_not_backdated(self):
        self.red(22,41)
        y = self.targets()
        self.assertFalse(y["hold"][0,1,0])
        self.assertFalse(y["risk"][row(25),1].any())
        self.assertTrue(y["hold"][row(25),1,0])
        self.assertTrue(y["risk"][row(30),1].all())

    def test_dip_breaks_hold_without_separation(self):
        self.red(21,50)
        self.red(28,32,.0,.0)
        y = self.targets()
        self.assertFalse(y["hold"][row(25),1,0])
        self.assertFalse(y["risk"][row(35),1].any())  # only three new lift samples
        self.assertTrue(y["hold"][row(35),1,0])
        self.assertFalse(y["lost"].any())
        self.assertEqual(self.slips(),[])

    def test_one_event_per_grip_not_per_positive_window(self):
        self.red(21,65)
        self.red(33,47,height=0.)
        self.red(58,65,height=0.)
        y = self.targets()
        self.assertEqual(self.slips(),[35,60])
        np.testing.assert_array_equal(y["lost"][row(25),1],[0,1])
        np.testing.assert_array_equal(y["lost"][row(30),1],[1,1])
        self.assertFalse(y["risk"][row(35),1].any())
        np.testing.assert_array_equal(y["lost"][row(55),1],[1,1])
        self.assertTrue((y["lost"]<=y["risk"]).all())
        self.assertGreater(y["lost"].sum(),len(self.slips()))

    def test_loss_after_regrasp_does_not_label_previous_grasp(self):
        self.red(21,55)
        self.red(26,27,height=0.,jaw=4.5)
        self.red(37,55,height=0.)
        y = self.targets()
        self.assertEqual(self.slips(),[39])
        self.assertTrue(y["risk"][row(25),1].all())
        self.assertFalse(y["lost"][row(25),1].any())
        self.assertTrue(y["lost"][row(35),1].all())

    def test_opening_before_confirmation_cancels_loss(self):
        self.red(21,45)
        self.red(28,45,height=0.)
        self.red(30,30,height=0.,jaw=3.2)
        y = self.targets()
        self.assertEqual(self.slips(),[])
        self.assertFalse(y["lost"].any())
        self.assertTrue(y["risk"][row(25),1].all())

    def test_partial_separation_and_future_prefix_invariance(self):
        self.red(21,30)
        self.red(29,30,height=0.)
        before = self.targets()
        self.assertEqual(self.slips(),[])
        self.red(31,50,height=0.)
        self.ids[row(30):] = [55,109]
        after = self.targets()
        for k in before:
            np.testing.assert_array_equal(before[k][row(25),:,0],after[k][row(25),:,0])
        self.assertEqual(self.slips(),[31])
        np.testing.assert_array_equal(after["lost"][row(25),1],[0,1])
        self.assertFalse(after["lost"][row(30),1].any())

    def test_early_and_unobserved_loss(self):
        self.red(21,24)
        self.red(25,29,height=0.)
        self.assertEqual(self.slips(),[])   # no stable proof
        self.red(24,28)
        self.red(29,36,height=0.)
        # Reset steps 21-23 so proof first occurs at step 28.
        self.red(21,23,height=0.,tip=0.,jaw=4.5)
        self.assertEqual(self.slips(),[31])
        self.assertFalse(self.targets()["risk"].any())

    def test_horizon_end_and_inclusive_distance(self):
        self.red(581,587)
        self.red(588,590,height=0.)
        y = self.targets()
        np.testing.assert_array_equal(y["risk"][-1,1],[1,0])
        np.testing.assert_array_equal(y["lost"][-1,1],[1,0])
        self.assertEqual(self.slips(),[590])
        rel = np.zeros((28,3))
        rel[21:25,0] = 8.
        rel[25:,0] = 40.
        owner,lost = _grips(rel,np.full(28,20.),np.full(28,2.))
        self.assertEqual(lost[owner[24]],27)
        rel[21,0] = 8.01
        self.assertFalse(_grips(rel,np.full(28,20.),np.full(28,2.))[0].any())

    def test_masks_probability_and_zero_denominator(self):
        self.red(21,27)
        self.red(28,40,height=0.)
        y = self.targets()
        pred = y["future"].copy()
        pred[y["valid"]==0] = 10.
        pred[...,0] += .012
        p = evaluate(y,pred,y["hold"],np.full_like(y["lost"],.5))
        self.assertAlmostEqual(p["5"]["xyz_mm"],12.,places=4)
        self.assertEqual(p["20"]["relative_mm"],0.)
        self.assertEqual(p["5"]["count"],114)
        self.assertEqual(p["20"]["count"],111)
        self.assertEqual(p["5"]["lost"]["n"],1)
        self.assertEqual(p["5"]["lost"]["recall"],1.)
        self.assertEqual(p["20"]["lost"]["brier"],.25)
        with self.assertRaises(ValueError):
            evaluate(y,pred,y["hold"],y["lost"]+2)
        self.ids.fill(0)
        y = self.targets()
        p = evaluate(y,y["future"],y["hold"],y["lost"])
        self.assertIsNone(p["20"]["lost"]["brier"])
        self.assertIsNone(p["5"]["xyz_mm"])
        json.dumps(p,allow_nan=False)

    def test_invalid_inputs(self):
        for token in ([1,0],[0,55],[-1,0],[0,163]):
            self.ids[0] = token
            with self.assertRaises(ValueError):
                self.targets()
        self.ids[0] = [55,1]
        self.obj[10,3,3:7] = 0.
        with self.assertRaises(ValueError):
            self.targets()
        with self.assertRaises(ValueError):
            labels(self.arm[:-1],self.obj,self.names,self.ids)


if __name__=="__main__":
    unittest.main()
