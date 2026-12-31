"""Analytical CPU fixtures for coordinate interventions."""
import json
import unittest

import torch
from sweep106 import evaluate


class Linear:
    training = False
    norm_std = torch.full((14,), .5)
    norm_mean = torch.full((14,), .12)

    def state(self, x):
        return x["views"][:, 0, :192]

    def target(self, z, x):
        return z + x["goals"].flatten(1).sum(-1, keepdim=True)

    def predict_packet(self, x):
        block, paper = x["goals"].split(2, dim=-1)
        mu = block.new_zeros(len(block), 5, 2, 7)
        ref = torch.zeros_like(mu)
        mu[:, -1, :, :2] = 2*block - 4*paper
        mu[:, -1, :, 2] = 2*block.sum(-1)
        ref[:, -1, :, :2] = 3*paper
        ref = ref.flatten(-2)
        mu = mu.flatten(-2)
        return ref+(mu*self.norm_std+self.norm_mean), ref, mu.flatten(1)


def sample():
    x = dict(robot=torch.zeros(10, 114, 5, 28), prev=torch.zeros(10, 114, 5, 14),
             views=torch.zeros(10, 114, 3, 384), goals=torch.zeros(10, 114, 2, 4),
             ids=torch.zeros(10, 114, 2, dtype=torch.long), skills=torch.zeros(10, 114, 2, dtype=torch.long))
    # Simultaneous left yellow and right red. Green later on the right.
    for t, a, token, skill in [(28, 0, 55, 1), (28, 1, 29, 2), (88, 1, 141, 3), (95, 1, 148, 4)]:
        x["ids"][:, t, a] = token
        x["skills"][:, t, a] = skill
        x["goals"][:, t, a] = torch.tensor([.1, -.3, .25, -.21])
    return x


class Sweep(unittest.TestCase):
    def test_decomposition(self):
        x = sample()
        original = x["goals"].clone()
        result = evaluate(Linear(), x)
        self.assertTrue(torch.equal(original, x["goals"]))
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["counts"], dict(active=40, attempts=160, valid=160, skipped=0))
        self.assertEqual(len(result["groups"]), 8)
        for row in result["rows"]:
            block = row["channel"] == "block"
            self.assertAlmostEqual(row["latent_rms"], .01, places=5)
            self.assertAlmostEqual(row["net_mm"], 10 if block else -20, places=3)
            self.assertAlmostEqual(row["ref_mm"], 0 if block else 30, places=3)
            self.assertAlmostEqual(row["total_mm"], 10, places=3)
            self.assertAlmostEqual(row["total_xyz_mm"], 200**.5 if block else 10, places=3)
        for group in result["groups"]:
            self.assertEqual(group["n"], 20)
            self.assertEqual(group["net_positive"], 20 if group["channel"] == "block" else 0)

    def test_exclusion_and_denominator(self):
        x = sample()
        x["goals"][0, 28, 0, 0] = .175
        out = evaluate(Linear(), x)
        self.assertEqual(out["counts"]["valid"], 159)
        self.assertEqual(out["skipped"], [dict(root=0, packet=28, arm=0, color="yellow", skill=1,
                                              channel="block", axis="x", reason="block_workspace")])
        with self.assertRaises(AssertionError):
            evaluate(Linear(), dict(x, object_hold=None))
        x["ids"][1, 28, 0] = 56
        with self.assertRaises(AssertionError):
            evaluate(Linear(), x)
