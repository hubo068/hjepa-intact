"""CPU-only counterexamples for the three-task interface. No dataset required."""
import json
import unittest
import numpy as np

import interface57 as I


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.h = I.History("press_button_in_order")
        self.x = np.zeros(14)
        self.rgb = np.zeros((2, 3, 3), np.uint8)
        self.views = {"camera_front": self.rgb}
        self.h.reset("a", start=0.)

    def push(self, t, **kw):
        return self.h.push(t, self.x, self.views, remaining_steps=50, **kw)

    def test_real_clock_padding_and_reset(self):
        a = self.push(.01, view_times={"front": .003}, state_time=.005)
        self.assertEqual(a["timestamps"], (None,)*5+(.01,))
        self.assertEqual(a["valid"], (False,)*5+(True,))
        self.assertTrue(a["reset"])
        self.assertEqual(a["frames"][-1]["view_valid"], dict(front=True,left=False,right=False))
        self.assertEqual(a["instruction"], "Press the buttons in order")
        for t in [.04, .09, .16, .22, .33, .39]:
            b = self.push(t)
        self.assertEqual(b["timestamps"], (.04,.09,.16,.22,.33,.39))
        self.assertAlmostEqual(b["frames"][-1]["dt"], .06)
        self.assertFalse(b["reset"])
        self.h.reset("b", start=1.)
        c = self.push(1.1, episode="b", view_times={"camera_front": .38})
        self.assertEqual(c["timestamps"], (None,)*5+(1.1,))
        self.assertIsNone(c["frames"][-1]["views"]["front"])
        self.assertIsNone(c["frames"][-1]["dt"])
        self.assertTrue(c["reset"])

    def test_missing_and_stale_are_not_real(self):
        a = self.push(.11)
        self.x[0] = 7
        self.rgb.fill(255)
        b = self.push(.12, state_time=.11, view_times={"front": .11})["frames"][-1]
        self.assertFalse(b["view_valid"]["front"])
        self.assertIsNone(b["state"])
        self.assertTrue(a["frames"][-1]["state"][0] == 0)
        self.assertTrue((a["frames"][-1]["views"]["front"] == 0).all())
        c = self.push(.15, valid=False)
        self.assertFalse(c["valid"][-1])
        self.assertIsNone(c["frames"][-1]["views"]["front"])
        self.assertIsNone(c["frames"][-1]["state"])

    def test_leakage_and_duplicate_time(self):
        with self.assertRaises(ValueError):
            I.History("Press buttons in order: green, pink, blue")
        with self.assertRaises(ValueError):
            I.History("sort_blocks").push(0, self.x, {}, remaining_steps=1)
        with self.assertRaises(ValueError):
            self.push(.1, episode="b")
        with self.assertRaises(ValueError):
            self.push(.1, state_time=.11)
        with self.assertRaises(ValueError):
            self.push(.1, view_times={"front": .11})
        with self.assertRaises(ValueError):
            self.push(.1, relations=[dict(subject=1, predicate="on", t=.11)])
        with self.assertRaises(ValueError):
            self.push(.1, events=[dict(subject=1, event="held", t=.09, force=2)])
        with self.assertRaises(ValueError):
            self.push(.1, events=[dict(subject=1, event="contact_force", t=.09)])
        with self.assertRaises(ValueError):
            self.push(.1, objects=[dict(id=1, kind="button", t=.08, expected_order=[1,0,2])])
        with self.assertRaises(TypeError):
            self.push(.1, truth="secret")
        self.push(.1)
        with self.assertRaises(ValueError):
            self.push(.1)
        with self.assertRaises(ValueError):
            self.push(.09)

    def test_only_completed_commands(self):
        packet = np.ones((5,14))
        self.push(.1)
        for times in (None, [.1,.2,.3,.4,.5], [.2,.3,.4,.5,.7], [.2,.3,.4,.4,.5]):
            with self.assertRaises(ValueError):
                self.push(.6, executed=packet, executed_at=times)
        b = self.push(.6, executed=packet, executed_at=[.2,.3,.4,.5,.6])
        self.assertNotIn("episode", b)
        self.assertNotIn("task", b)
        self.assertIsNone(b["frames"][-2]["executed"])
        self.assertEqual(b["frames"][-1]["executed"].shape, (5,14))
        packet.fill(2)
        self.assertTrue((b["frames"][-1]["executed"] == 1).all())

    def test_per_slot_events(self):
        event = dict(subject=2, event="press_seen", t=.03)
        a = self.push(.03, objects=[dict(id=2, kind="button", xy=[.1,.2], t=.03)],
                      relations=[dict(subject="R", predicate="near", object=2, t=.02)],
                      events=[event])
        event["subject"] = 0
        self.assertEqual(a["events"][0]["subject"], 2)
        b = self.push(.1, events=[dict(subject=2, event="press_seen", t=.03)])
        self.assertEqual(len(b["events"]), 1)
        self.assertFalse(b["frames"][-1]["events"])
        c = I.History("sort_blocks")
        c.reset(1)
        self.assertFalse(c.push(0, self.x, {}, remaining_steps=0)["events"])
        self.h.reset("b")
        self.assertFalse(self.push(0)["events"])

    def test_actions(self):
        x = np.arange(70).reshape(5,14)
        np.testing.assert_array_equal(I.check_packet(x, observed_at=.1, issued_at=.14), x)
        for bad in (x.T, x.reshape(70), x[:-1], x*np.nan):
            with self.assertRaises(ValueError):
                I.check_packet(bad)
        with self.assertRaises(ValueError):
            I.check_packet(x, observed_at=.2, issued_at=.17)
        with self.assertRaises(ValueError):
            I.check_packet(x, bounds=[np.zeros(14),np.ones(14)])


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.p = np.zeros((6,3,3))
        self.v = self.p.copy()
        self.r = np.ones((6,3))
        self.home = np.zeros(14)
        self.arms = np.zeros((6,14))

    def blocks(self):
        return I.score_placement("sort_blocks", self.p, np.zeros((3,3)), self.v,
                                 released=self.r, retracted=I.withdrawal(self.arms, self.home, tolerance=.04))

    def fruit(self, inside):
        return I.score_placement("fruits_to_basket", self.p, np.zeros(3), self.v, targets=[1,1,0],
                                 released=self.r, inside=inside, retracted=True)

    def test_strict_thresholds_and_missing_speed(self):
        self.assertTrue(self.blocks()["success"])
        for axis, threshold in enumerate([.08,.12,.04]):
            self.p[-1,1,axis] = -threshold
            self.assertFalse(self.blocks()["official"])
            self.p.fill(0)
        self.v[-1,0,:] = [.3,.4,0]
        self.assertFalse(self.blocks()["official"])
        self.v[-1,0,:] = np.nan
        self.assertIsNone(self.blocks()["official"])
        self.assertIsNone(I.score_placement("sort_blocks", self.p, [0,0,0], None)["success"])

    def test_wrong_target_release_withdrawal_and_loss(self):
        self.p[:,0,0], self.p[:,1,0] = .2, -.2
        self.assertTrue(I.score_placement("sort_blocks", self.p, self.p[0], self.v)["official"])
        self.assertFalse(I.score_placement("sort_blocks", self.p, self.p[0,[1,0,2]], self.v)["official"])
        self.p.fill(0)
        self.r[-1,0] = 0
        self.assertTrue(self.blocks()["official"])
        self.assertFalse(self.blocks()["success"])
        self.r.fill(1)
        self.arms[-1,7] = .1
        self.assertFalse(self.blocks()["retracted"])
        self.assertFalse(self.blocks()["success"])
        self.p[-1,2,2] = .08
        self.assertEqual(self.blocks()["lost_after_stable"], [False,False,True])
        self.assertTrue(self.blocks()["official_ever"])
        self.assertFalse(self.blocks()["official"])
        json.dumps(self.blocks(), allow_nan=False)

    def test_basket_is_not_a_distance_threshold(self):
        inside = np.tile([1,1,0], (6,1))
        self.p[:,2,1] = .8
        self.assertTrue(self.fruit(inside)["success"])
        self.assertTrue(self.fruit(None)["official"])
        self.assertIsNone(self.fruit(None)["success"])
        inside[-1,0] = 0
        self.assertTrue(self.fruit(inside)["official"])
        self.assertFalse(self.fruit(inside)["success"])
        inside[-1,0], inside[1,2] = 1, 1
        self.assertTrue(self.fruit(inside)["non_target_entered"])
        self.assertFalse(self.fruit(inside)["success"])
        for axis, threshold in enumerate([.14,.14,.12]):
            self.p[-1,1,axis] = threshold
            self.assertFalse(self.fruit(inside)["official"])
            self.p[-1,1,axis] = 0

    def test_no_five_step_proof(self):
        x, r = self.p[:4], self.r[:4]
        a = I.score_placement("sort_blocks", x, [0,0,0], x, released=r, retracted=True)
        self.assertTrue(a["official"])
        self.assertIsNone(a["stable"])
        self.assertIsNone(a["success"])


class ButtonTests(unittest.TestCase):
    def setUp(self):
        self.names = ("a","b","c")
        self.s = np.repeat(np.eye(3), 2, axis=0)
        self.s[1::2] = 0
        self.f = self.s*2

    def audit(self, f, **kw):
        return I.score_buttons(f, self.names, names=self.names, **kw)

    def test_order_proxy_never_proves_card_or_switch(self):
        r = self.audit(self.f)
        self.assertTrue(r["official"])
        self.assertTrue(r["contact_order_ok"])
        self.assertIsNone(r["trigger_order_ok"])
        self.assertIsNone(r["card_ok"])
        self.assertIsNone(r["success"])
        self.assertTrue(self.audit(None, triggers=self.s, card_read=self.names, retracted=True)["unknown"])
        self.assertIsNone(self.audit(self.f, triggers=self.s, retracted=True)["success"])
        self.assertIsNone(self.audit(self.f, card_read=self.names, retracted=True)["success"])
        no_answer = I.score_buttons(self.f, names=self.names)
        self.assertIsNone(no_answer["contact_order_ok"])
        self.assertEqual(no_answer["contact_order"], list(self.names))

    def test_contact_hold_noise_and_repress(self):
        p = I.ContactEdges(self.names)
        for k, v in enumerate([1.,1.1,1.,.7,.51,.5,2.,0.]):
            p.step(k*.03,[v,0.,0.])
        s = p.result(self.names)
        self.assertEqual(s["contact_order"], ["a","a"])
        self.assertEqual([e["index"] for e in s["contact_events"]], [1,5,6,7])
        self.assertEqual(s["repeats"], ["a"])
        self.assertEqual(s["missing"], ["b","c"])
        self.assertFalse(s["official"])
        with self.assertRaises(ValueError):
            p.step(.21, [1,1,1])
        p.reset()
        self.assertIsNone(p.result()["official"])

    def test_permutation_is_distinct_from_missing(self):
        r = self.audit(self.f[:,[1,0,2]])
        self.assertTrue(r["official"])
        self.assertTrue(r["wrong_order"])
        self.assertEqual(r["missing"], [])
        s = self.audit(self.f[[0,1,4,5]])
        self.assertFalse(s["wrong_order"])
        self.assertEqual(s["missing"], ["b"])
        self.assertFalse(s["contact_order_ok"])

    def test_missing_and_ambiguous_evidence(self):
        f = self.f.copy()
        f[0,1] = 2
        self.assertTrue(self.audit(f)["contact_ambiguous"])
        self.assertIsNone(self.audit(f)["contact_order_ok"])
        f = self.f.copy()
        f[1,1] = np.nan
        self.assertTrue(self.audit(f)["official"])
        self.assertIsNone(self.audit(f)["contact_order_ok"])
        f[2,1] = np.nan
        self.assertIsNone(self.audit(f)["official"])
        with self.assertRaises(ValueError):
            self.audit(self.f, timestamps=[0,1,2,2,4,5])

    def test_true_switch_sequence_release_and_retreat(self):
        def audit(triggers, card=self.names, retreat=True):
            return self.audit(self.f, triggers=triggers, card_read=card, retracted=retreat)
        self.assertTrue(audit(self.s)["success"])
        self.assertFalse(audit(self.s, card=self.names[::-1])["success"])
        self.assertFalse(audit(self.s, retreat=[True, False])["success"])
        wrong = audit(self.s[:,[1,0,2]])
        self.assertTrue(wrong["contact_order_ok"])
        self.assertFalse(wrong["trigger_order_ok"])
        self.assertTrue(wrong["trigger_wrong_order"])
        self.assertFalse(wrong["success"])
        self.s[-1,2] = 1
        self.assertFalse(audit(self.s)["success"])
        self.assertFalse(audit(self.s)["trigger_released"])

    def test_force_norm(self):
        v = self.f[:,:,None]*np.array([.4,-.4,0])
        r = self.audit(v, timestamps=np.arange(6)*.001)
        self.assertTrue(r["official"])
        self.assertEqual(r["clock"], "measured")
        json.dumps(r, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
