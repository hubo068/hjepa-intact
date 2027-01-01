"""Matched direct supervision, visual inverse channel and 12.5% deployment."""
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch") and Path("cache/v056/reference90").is_dir(),
                     "requires PyTorch and the pinned INTACT files on A10")
class FromScratch(unittest.TestCase):
    def setUp(self):
        import torch
        import dyn116
        import policy112

        self.t, self.d, self.live = torch, dyn116, policy112
        torch.set_num_threads(2)
        torch.manual_seed(116)
        self.beta = torch.randn(2, 163, 5, 35) * .004
        data = dict(robot=torch.randn(2, 114, 5, 28), prev=torch.rand(2, 114, 5, 14),
                    views=torch.randn(2, 114, 3, 384), goals=torch.rand(2, 114, 2, 4),
                    skills=torch.randint(0, 5, (2, 114, 2)),
                    ids=torch.randint(0, 163, (2, 114, 2)), y=torch.rand(2, 114, 5, 14))
        self.s = dyn116.sequence(data, [[0, 0], [1, 106]])
        self.x = {k: self.s[k][:, 0] for k in dyn116.ds.INPUT}
        flat = {k: data[k].flatten(0, 1) for k in dyn116.ds.INPUT}
        self.stats = dyn116.ds._moments(data["y"].flatten(0, 1),
                                        policy112.reference(flat, .125, self.beta))

    def model(self, name):
        return self.d.create(name, 3072, self.beta, self.stats)

    def test_identical_initialization_same_supervised_loss(self):
        t = self.t
        bc = self.model("BC").eval()
        direct, parts = bc.objective(self.s)
        self.assertEqual(set(parts), {"goal"})
        self.assertEqual(self.s["valid_goal"][1].tolist(), [True]*5 + [False]*2)
        # BC does not consume the next observation or the goal teacher.
        partial = {k: v[:, :7] for k, v in self.s.items()}
        t.testing.assert_close(bc.objective(partial)[0], direct)
        for name, fwd, inv in (("I00", False, False), ("I10", True, False),
                               ("I01", False, True), ("I11", True, True)):
            m = self.model(name).eval()
            t.testing.assert_close(bc.state_dict(), m.state_dict(), rtol=0., atol=0.)
            total, terms = m.objective(self.s)
            self.assertEqual(("forward" in terms, "local" in terms), (fwd, inv))
            t.testing.assert_close(direct, terms["goal"])
            expected = direct + .05*terms["adapter"] + .02*terms["sig"]
            expected = expected + .1*(terms.get("forward", 0.) + terms.get("local", 0.))
            t.testing.assert_close(total, expected)
        with self.assertRaises(ValueError):
            self.model("G6")

    def test_gradient_paths_and_inverse_shortcut(self):
        t = self.t
        for name in self.d.GROUPS:
            m = self.model(name)
            rng = t.get_rng_state()
            p = self.d.pilot(m, self.s)
            json.dumps(p, allow_nan=False)
            self.assertTrue(t.equal(rng, t.get_rng_state()))
            self.assertTrue(m.training)
            self.assertTrue(all(q.grad is None for q in m.parameters()))
            self.assertEqual(p["gradients"]["forward"] > 0., name in ("I10", "I11"))
            self.assertEqual(p["inverse"] is not None, name in ("I01", "I11"))
            if p["inverse"]:
                self.assertGreater(p["inverse"]["views_l1"], 0.)
                for k in ("prev_l1", "measured_l1", "tracking_l1", "perturb_loss"):
                    self.assertEqual(p["inverse"][k], 0.)
            loss, _ = m.objective(self.s)
            loss.backward()
            self.assertEqual(any(q.grad is not None for q in m.core.predictor.parameters()),
                             name in ("I10", "I11"))

    def test_one_packet_reference_and_reload(self):
        t = self.t
        for name in self.d.GROUPS:
            m = self.model(name).eval()
            ck = dict(name=name, seed=3072, beta=self.beta, stats=self.stats, model=m.state_dict())
            with patch.object(t, "load", return_value=ck):
                restored = self.d.restore("fixture.pt")
            with patch.object(restored.core.predictor, "forward", side_effect=AssertionError):
                y, ref, _, plan, which = self.live.step(restored, self.x, None, "one")
            self.assertEqual(which, 0)
            self.assertEqual(tuple(y.shape), (2, 5, 14))
            self.assertEqual(tuple(plan.shape), (2, 5, 70))
            self.assertFalse(plan[:, 1:].count_nonzero())
            t.testing.assert_close(y, m.predict_packet(self.x)[0])
            t.testing.assert_close(ref, self.live.reference(self.x, .125, self.beta))
            t.testing.assert_close(ref, m.reference(self.s)[:, 0])
            t.testing.assert_close(y, ref + plan[:, 0].reshape_as(y)*m.norm_std + m.norm_mean)
            with self.assertRaises(AssertionError):
                restored.predict_packet(dict(self.x, next_views=self.x["views"]))
