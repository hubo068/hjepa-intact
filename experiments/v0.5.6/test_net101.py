"""Training-only interventions and leakage tests for V0.5.6 supplement III."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("torch") and
                     Path("cache/v056/reference90").is_dir(), "pinned A10")
class MatchedActor(unittest.TestCase):
    def setUp(self):
        import torch
        import net101
        self.n, self.t = net101, torch
        torch.set_num_threads(2)
        torch.manual_seed(73)
        self.beta = torch.randn(2, 163, 5, 35) * .005
        self.stats = dict(mean=torch.zeros(14), std=torch.ones(14) * .1,
                          absolute_mean=torch.zeros(14), absolute_std=torch.ones(14))
        data = dict(robot=torch.randn(2, 114, 5, 28), prev=torch.rand(2, 114, 5, 14),
                    views=torch.randn(2, 114, 3, 384), goals=torch.rand(2, 114, 2, 4),
                    skills=torch.randint(0, 5, (2, 114, 2)),
                    ids=torch.randint(0, 163, (2, 114, 2)), y=torch.rand(2, 114, 5, 14))
        self.s = net101.sequence(data, [[0, 0], [1, 106]])
        self.x = {k: self.s[k][:, 0].clone() for k in net101.ds.INPUT}

    def model(self, group):
        return self.n.create(group, 3072, self.beta, self.stats)

    def test_loss_decomposition_matches_anchor_objectives(self):
        n, t = self.n, self.t
        for name in ("C101", "Full"):
            m = self.model(name)
            before = n.actor97.create(name, 3072, self.beta, self.stats)
            t.testing.assert_close(m.state_dict(), before.state_dict(), atol=0, rtol=0)
            t.manual_seed(547)
            loss_a, terms_a = before.objective(self.s)
            t.manual_seed(547)
            loss_b, terms_b = m.factored_objective(self.s)
            t.testing.assert_close(terms_a, terms_b)
            t.testing.assert_close(loss_a, loss_b)
            loss_a.backward()
            loss_b.backward()
            for p, q in zip(before.parameters(), m.parameters()):
                t.testing.assert_close(p.grad, q.grad)

    def test_mask_and_motion_factors(self):
        n, t = self.n, self.t
        self.assertEqual(self.s["valid_goal"][1].tolist(), [True]*5 + [False]*2)
        for group in n.SPLIT:
            enabled = {k for k in n.FACTORS if n.options(group)[k.lower()]}
            expected = set(n.FACTORS) - {group[2:]} if group.startswith("No") else {group}
            self.assertEqual(enabled, expected)
        y = t.zeros(1, 1, 5, 14)
        p = t.zeros_like(y)
        y[..., 0] = .025
        swing = n.action_weight(y, p, n.options("Swing"))
        self.assertTrue((swing[..., 0] == 3.).all())
        self.assertTrue((swing[..., 1:] == 1.).all())
        axis = n.action_weight(y, p, n.options("Axis"))
        self.assertEqual(axis.tolist(), [1.5, 1.5, 2., .5, .5, .5, 2.]*2)
        mu = y.clone()
        mu[:, :, -1, 13] += 1.
        self.assertTrue((n.action_error(mu, y, 1., True) >
                         n.action_error(mu, y, 1., False)).all())

    def test_hold_is_symmetric_and_requires_prior_and_current_closure(self):
        n, t = self.n, self.t
        y = t.zeros(1, 1, 5, 14)
        p = t.zeros_like(y)
        y[..., 6] = 1.
        p[..., -1, 13] = 1.
        weight = lambda: n.action_weight(y, p, n.options("Stable"))
        t.testing.assert_close(weight(), t.ones_like(y))
        p[..., -1, 6] = .5
        y[..., 13] = 1.
        expected = t.ones_like(y)
        expected[..., [2, 6]] = 1.25
        expected[..., [9, 13]] = 1.5
        t.testing.assert_close(weight(), expected)
        swap = lambda a: t.cat((a[..., 7:], a[..., :7]), -1)
        t.testing.assert_close(swap(weight()), n.action_weight(swap(y), swap(p), n.options("Stable")))

    def test_local_gradient_barrier_and_actual_loss_perturbation(self):
        n, t = self.n, self.t
        for name in ("C101", "Vis", "Stable", "StableNoF"):
            m = self.model(name)
            rng = t.get_rng_state()
            probe = n.audit_inverse(m, self.s)
            self.assertTrue(t.equal(rng, t.get_rng_state()))
            self.assertTrue(m.training)
            self.assertTrue(all(p.grad is None for p in m.parameters()))
            self.assertEqual(probe["measured_l1"] > 0, name == "C101")
            self.assertEqual(probe["tracking_l1"] > 0, name == "C101")
            self.assertEqual(probe["perturb_loss"] > 0, name == "C101")
            self.assertEqual(probe["prev_l1"], 0.)
            self.assertGreater(probe["views_l1"], 0.)
        # All seven intents depend on their own visual pair only.
        views = self.s["views"].detach().clone().requires_grad_()
        out = m.visual_intent(views[:, :8])
        for i in range(7):
            (grad,) = t.autograd.grad(out[:, i].square().mean(), views, retain_graph=True)
            active = grad.abs().sum((0, 2, 3)).nonzero().flatten().tolist()
            self.assertEqual(active, [i, i+1])

    def test_four_cells_and_single_packet(self):
        n, t = self.n, self.t
        expected = ((True, True), (False, True), (True, False), (False, False))
        reference = self.model("C101").eval()
        for name, flags in zip(n.AUX, expected):
            m = self.model(name)
            t.testing.assert_close(m.state_dict(), reference.state_dict(), atol=0, rtol=0)
            y, ref, cache, plan, which = n.step(m, self.x, None, "one")
            t.testing.assert_close(y, reference.predict_packet(self.x)[0])
            self.assertEqual(y.shape, (2, 5, 14))
            self.assertEqual(plan.shape, (2, 5, 70))
            self.assertFalse(plan[:, 1:].count_nonzero())
            self.assertIsNone(cache)
            self.assertEqual(which, 0)
            with self.assertRaises(AssertionError):
                n.step(m, dict(self.x, next_views=self.x["views"]), None, "one")
            loss, terms = m.objective(self.s)
            self.assertEqual(("forward" in terms, "local" in terms), flags)
            loss.backward()
            def active(module):
                return any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
            self.assertEqual(active(m.core.predictor), flags[0])
            self.assertTrue(all(active(v) for v in (m.core.intent_actor, m.goal, m.camera,
                                                    m.core.action_encoder, m.observation)))

    def test_restore_has_no_new_online_inputs(self):
        n, t = self.n, self.t
        for g in ("C101", "Full", "Stable", *n.LEGACY):
            factory = (n.robot92.model92 if g in n.LEGACY else
                       n.actor97.create if g in ("C101", "Full") else n.create)
            model = factory(g, 3072, self.beta, self.stats).eval()
            ck = dict(name=g, seed=3072, beta=self.beta, stats=self.stats, model=model.state_dict())
            with patch.object(t, "load", return_value=ck):
                restored = n.restore("fixture.pt")
            a = n.actor97.step(model, self.x, None, "one")
            b = n.step(restored, self.x, None, "one")
            t.testing.assert_close(a, b)
