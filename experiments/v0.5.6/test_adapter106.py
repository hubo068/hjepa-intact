"""Synthetic CPU contract tests. No data reader, weights or optimizer."""
import importlib.util
from pathlib import Path
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch CPU required")
class ImageFreeGoal(unittest.TestCase):
    def setUp(self):
        import torch
        import adapter106 as a
        self.t, self.a = torch, a
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(2)
        torch.manual_seed(106)
        self.h0 = a.H0().eval()
        self.adapter = a.GoalAdapter()
        self.z = torch.randn(2, 192)
        self.u = torch.randn(2, 64)
        self.inputs = dict(z=self.z, u=self.u, objects=torch.randn(2, 4, 256),
                           object_valid=torch.tensor([[True, True, False, False],
                                                      [False, True, True, False]]),
                           desired=torch.randn(2, 256), b=torch.randn(2, 3, 32),
                           valid=torch.tensor([[True, True, True], [True, True, False]]))

    def test_contract_and_single_subtraction(self):
        t, x = self.t, self.inputs
        g = self.h0(**x)
        self.assertEqual(g.g.shape, (2, 3, 256))
        self.assertTrue(((g.confidence >= 0) & (g.confidence <= 1)).all())
        self.assertEqual(self.adapter.net[0].in_features, 800)
        for i in range(3):
            out = self.adapter(self.z, self.u, g, slot=i)
            self.assertEqual(out.z_star.shape, (2, 192))
            t.testing.assert_close(out.intent, out.z_star - self.z, rtol=0, atol=0)
            t.testing.assert_close(out.valid, x["valid"][:, i])
        changed = self.h0(**dict(x, desired=-x["desired"]))
        self.assertFalse(t.allclose(g.g, changed.g))
        other = g._replace(g=g.g.flip(0))
        self.assertFalse(t.allclose(self.adapter(self.z, self.u, other).intent,
                                    self.adapter(self.z, self.u, g).intent))
        with self.assertRaises(TypeError):
            self.h0(**x, teacher=self.z)
        with self.assertRaises(TypeError):
            self.adapter(self.z, self.u, g, future=self.z)
        with self.assertRaises(ValueError):
            self.h0(**dict(x, valid=x["valid"].float()))

    def test_masked_padding_and_missing_evidence(self):
        t, x = self.t, self.inputs
        expected = self.h0(**x)
        x["objects"][~x["object_valid"]] = t.nan
        x["b"][~x["valid"]] = t.nan
        observed = self.h0(**x)
        t.testing.assert_close(observed, expected)
        x["object_valid"][0] = False
        x["valid"][1] = False
        blank = self.h0(**x)
        self.assertFalse(blank.valid.any())
        for v in (blank.g, blank.confidence, blank.b):
            t.testing.assert_close(v, t.zeros_like(v))
        out = self.adapter(self.z, self.u, blank)
        t.testing.assert_close(out.z_star, self.z)
        loss, _ = self.a.adapter_loss(out, self.z, self.z, out.valid, relation=0, execute=0)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(all(not p.grad.count_nonzero() for p in self.adapter.parameters()))

    def test_nonexecutability_terms_and_stopped_labels(self):
        t = self.t
        out = self.adapter(self.z, self.u, self.h0(**self.inputs))
        teacher = self.z.clone()
        teacher[1] = t.nan
        teacher.requires_grad_()
        target = t.randn(2, 256, requires_grad=True)
        readout = t.nn.Linear(192, 256).requires_grad_(False).eval()
        loss, terms = self.a.adapter_loss(
            out, self.z, teacher, t.tensor([True, False]), readout=readout,
            target_relation=target, execute=0.)
        self.assertEqual(set(terms), {"direction", "latent", "relation"})
        self.assertEqual(terms["direction"].item(), 0.)
        t.testing.assert_close(loss, out.intent[0].square().mean() + .5 *
                               (readout(out.z_star[0]) - target[0]).square().mean())
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertIsNone(target.grad)
        self.assertTrue(all(p.grad is None for p in readout.parameters()))

    def _executable(self, actor):
        t = self.t
        out = self.adapter(self.z, self.u, self.h0(**self.inputs), slot=1)
        prev = t.randn(2, 192, requires_grad=True)
        target = t.randn(2, 5, 14, requires_grad=True)
        options = dict(actor=actor, prev=prev, action=target, latent=0.,
                       direction=0., relation=0., execute=1.)
        with self.assertRaises(ValueError):
            self.a.adapter_loss(out, self.z, self.z, out.valid, **options)
        actor.requires_grad_(False).eval()
        loss, terms = self.a.adapter_loss(out, self.z, self.z, out.valid, **options)
        self.assertEqual(set(terms), {"execute"})
        mu = actor.action_mean(self.z, out.intent, prev)
        t.testing.assert_close(loss, t.nn.functional.smooth_l1_loss(mu, target.flatten(1)))
        loss.backward()
        self.assertTrue(all(p.grad is None for p in actor.parameters()))
        self.assertIsNone(target.grad)
        self.assertIsNone(prev.grad)
        for module in (self.adapter.net[0], self.adapter.net[-1], self.h0.query):
            self.assertGreater(module.weight.grad.abs().sum().item(), 0.)

    def test_executable_path(self):
        t = self.t

        class Stub(t.nn.Linear):
            def action_mean(self, z, intent, prev):
                return self(t.cat((z, intent, z*intent, prev), -1))

        self._executable(Stub(768, 70))

    @unittest.skipUnless(Path("cache/v056/reference90").is_dir(), "pinned INTACT unavailable")
    def test_pinned_actor_on_synthetic_tensors(self):
        from original90 import build90
        self._executable(build90(70, False).intent_actor)


if __name__ == "__main__":
    unittest.main()
