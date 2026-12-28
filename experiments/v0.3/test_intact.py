"""Run with python -m unittest test_intact. No video files or GPU needed."""

import unittest

import torch

from intact import Intact, gaussian_nll, sigreg


class IntactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(min(threads, 2))
        torch.manual_seed(412)
        cls.model = Intact(projections=32).eval()
        cls.z = torch.randn(2, 8, 384)
        cls.a = torch.randn(2, 7, 5, 14)
        cls.prev = torch.randn_like(cls.a)

    @torch.no_grad()
    def test_predict_has_exact_context(self):
        now = self.z[:, :-1]
        pred = self.model.predict(now, self.a)
        for t in (0, 2, 4, 6):
            j = max(0, t - 2)
            short = self.model.predict(now[:, j:t+1], self.a[:, j:t+1])
            torch.testing.assert_close(pred[:, t], short[:, -1], atol=1e-5, rtol=1e-5)
        changed = self.a.clone()
        changed[:, 2] += 1
        difference = (pred - self.model.predict(now, changed)).abs()
        self.assertEqual(difference[:, :2].max().item(), 0)
        self.assertEqual(difference[:, 5:].max().item(), 0)
        self.assertGreater(difference[:, 2:5].mean().item(), 0)

    def test_supervision_and_gradients(self):
        z = self.z.clone().requires_grad_()
        out = self.model(z, self.a, self.prev)
        self.assertEqual(out["pred"].shape, (2, 7, 384))
        for key in ("mu_goal", "mu_local"):
            self.assertEqual(out[key].shape, self.a.shape)
        g_goal, = torch.autograd.grad(out["goal"], z, retain_graph=True)
        g_local, = torch.autograd.grad(out["local"], z, retain_graph=True)
        self.assertEqual(g_goal[:, -1].abs().max().item(), 0)
        self.assertGreater(g_goal[:, :-1].abs().sum().item(), 0)
        self.assertGreater(g_local[:, -1].abs().sum().item(), 0)
        out["loss"].backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        for name, p in self.model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)

    @torch.no_grad()
    def test_actor_ignores_current_labels_and_direct_matches(self):
        out = self.model(self.z, self.a, self.prev)
        altered = self.model(self.z, -self.a, self.prev)
        for key in ("mu_local", "mu_goal"):
            torch.testing.assert_close(out[key], altered[key])
        direct = self.model.direct(self.z[:, :-1], self.z[:, -1:], self.prev)
        torch.testing.assert_close(direct, out["mu_goal"])
        torch.testing.assert_close(out["mu_goal"][:, -1], out["mu_local"][:, -1])
        with self.assertRaises(ValueError):
            self.model(self.z[:, :-1], self.a, self.prev)

    def test_direct_preserves_goal_gradient(self):
        target = self.z[:, -1].clone().requires_grad_()
        mu = self.model.direct(self.z[:, 0], target, self.prev[:, 0])
        self.assertEqual(mu.shape, (2, 5, 14))
        grad, = torch.autograd.grad(mu.square().mean(), target)
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_likelihood(self):
        mu = torch.randn_like(self.a)
        log_std = torch.randn_like(mu).clamp(-5, 2)
        reference = -torch.distributions.Normal(mu, log_std.exp()).log_prob(self.a).mean()
        torch.testing.assert_close(gaussian_nll(mu, log_std, self.a), reference)

    def test_regularizer_discriminates_collapsed_latents(self):
        torch.manual_seed(913)
        z = torch.randn(64, 8, 32, requires_grad=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            regular = sigreg(z, projections=64)
            collapsed = sigreg(torch.zeros_like(z), projections=64)
        self.assertEqual(regular.dtype, torch.float32)
        self.assertGreater(collapsed.item(), regular.item())
        regular.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(z.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
