"""Offline interface tests. Run with python -m unittest test_goal."""

import unittest

import torch
from torch.nn import functional as F

from goal import GoalNet, freeze_for_goal, goal_loss
from intact import Intact


class GoalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(min(threads, 2))
        torch.manual_seed(517)
        cls.actor = Intact()
        freeze_for_goal(cls.actor)
        cls.goal = GoalNet()
        cls.z = torch.randn(2, 384)
        cls.ref = torch.randn_like(cls.z)
        cls.prev = torch.randn(2, 5, 14)
        cls.actions = torch.randn_like(cls.prev)

    def test_action_gradient_crosses_frozen_actor(self):
        z = self.z.clone().requires_grad_()
        ref = self.ref.clone().requires_grad_()
        out = goal_loss(self.goal, self.actor, z, ref, self.prev, self.actions,
                        w_latent=0.)
        out["loss"].backward()
        self.assertIsNone(z.grad)
        self.assertIsNone(ref.grad)
        self.assertTrue(all(p.grad is None for p in self.actor.parameters()))
        self.assertGreater(self.goal.mlp[0].weight.grad.abs().sum().item(), 0.)

    @torch.no_grad()
    def test_labels_never_enter_prediction(self):
        a = goal_loss(self.goal, self.actor, self.z, self.ref, self.prev, self.actions)
        b = goal_loss(self.goal, self.actor, self.z, -self.ref, self.prev, -self.actions)
        torch.testing.assert_close(a["mu"], b["mu"])
        direct = self.actor.direct(self.z, self.z + self.goal(self.z), self.prev)
        torch.testing.assert_close(a["mu"], direct)

    @torch.no_grad()
    def test_boundary_mask(self):
        labels = self.actions.clone()
        labels[0, 2:] = float("nan")
        out = goal_loss(self.goal, self.actor, self.z, self.ref, self.prev, labels,
                        remaining=[2, 20])
        pred = torch.cat([out["mu"][0, :2], out["mu"][1]])
        truth = torch.cat([labels[0, :2], labels[1]])
        torch.testing.assert_close(out["action"], F.smooth_l1_loss(pred, truth))
        with self.assertRaises(ValueError):
            goal_loss(self.goal, self.actor, self.z, self.ref, self.prev, labels,
                      remaining=[0, 20])

    @torch.no_grad()
    def test_condition_contract(self):
        net = GoalNet(conditioned=True)
        features = {key: torch.randn(2, width) for key, width in net.widths.items()}
        self.assertEqual(net(self.z, **features).shape, self.z.shape)
        with self.assertRaises(ValueError):
            self.goal(self.z, **features)
        del features["arm"]
        with self.assertRaises(ValueError):
            net(self.z, **features)


if __name__ == "__main__":
    unittest.main()
