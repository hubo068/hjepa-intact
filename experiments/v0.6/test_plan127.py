"""CPU-only synthetic regressions. The miniature actor is never a policy result."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import plan127 as m


def data(n=3):
    rng = np.random.default_rng(13)
    def array(*shape):
        return rng.normal(0., .02, (n, 114, *shape)).astype(np.float32)
    d = dict(robot=array(5,28), views=array(3,384), goals=array(2,4), y=array(5,14),
             prev=array(5,14), ids=np.zeros((n,114,2), np.int64),
             skills=np.zeros((n,114,2), np.int64), teach=np.ones((n,114,2), bool),
             object_future=array(2,2,6), object_hold=np.zeros((n,114,2,2), np.float32),
             object_valid=np.zeros((n,114,2,2), np.float32),
             object_lost=np.zeros((n,114,2,2), np.float32))
    for a, start, first in ((1,0,1), (0,28,55), (1,56,109)):
        d["ids"][:,start:start+54,a] = np.arange(first,first+54)
        d["skills"][:,start:start+54,a] = 1
        d["object_valid"][:,start:start+54,a] = 1.
    d["teach"][-1] = False
    good = np.ones((n,3), np.float32)
    good[-1] = 0
    return d, good


class Tiny(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.register_buffer("beta", torch.ones(1))
        self.register_buffer("norm_std", torch.full((14,),.5))
        self.register_buffer("norm_mean", torch.zeros(14))

    def state(self, x):
        return x["views"][:,0,:192]

    def target(self, z, x):
        return z + .1

    def predict_packet(self, x, goal=None):
        z = self.state(x)
        if goal is None:
            goal = self.target(z, x)
        residual = (goal - z)[:, :70]
        ref = x["prev"]
        return ref + residual.reshape_as(ref) * self.norm_std, ref, residual


class PlanningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        self.d, self.y = data()
        self.b = m._examples(self.d, self.y)
        self.x = m._task(m._take(self.b, slice(18,35)))

    def test_time_and_hidden_information(self):
        original = m.inputs_now(self.x)
        for extra in ("seed", "future", "language", "outcome", "action", "truth", "y", "elapsed"):
            with self.assertRaises(ValueError):
                m.inputs_now(dict(self.x, **{extra: 0}))
        with self.assertRaises(ValueError):
            m.inputs_now(dict(self.x, robot=self.x["robot"][:,None]))
        # Staying inside the same assigned color while replacing clock values
        # must not change the high-level state or its projected visual features.
        ids = self.x["ids"]
        for left, right in zip(original, m.inputs_now(dict(self.x, ids=ids + (ids > 0)))):
            torch.testing.assert_close(left, right)
        self.d["object_future"] *= 20.
        self.d["y"] *= -200.
        self.d["views"][0,35:] = 890.
        other = m._examples(self.d, self.y)
        for k in self.x:
            torch.testing.assert_close(self.x[k], other[k][18:35])

    def test_masks_and_no_root_crossing(self):
        torch.testing.assert_close(self.b["valid"].sum(0), torch.tensor([50*3,100*3]))
        self.assertFalse(self.b["valid"].view(3,114,2)[:,110:].any())
        ix = self.b["next_index"]
        torch.testing.assert_close(ix // 114, torch.arange(3).repeat_interleave(114))
        self.assertEqual(ix[113].item(), 113)
        self.assertFalse(self.b["teach"][-114:].any())
        labels = m._intent(torch.zeros(3),torch.tensor([.001,.02,-.01]),torch.tensor([.01,-.03,.1]))
        torch.testing.assert_close(labels,torch.tensor([0,5,7]))

    def test_branch_interventions_and_active_arms(self):
        planner = m.Planner("HJ").eval()
        nominal = Tiny("BC")
        choices = torch.arange(9).expand(17,2,9)
        a = planner(self.x, choices)
        b = planner(self.x, choices, "Permute")
        torch.testing.assert_close(a["score"].roll(1,2), b["score"])
        torch.testing.assert_close(a["desired"], b["desired"])
        # Conditional second-step variations must not change the first step.
        torch.testing.assert_close(a["predicted"][:,:,0,0], a["predicted"][:,:,2,0])
        for model, mode in ((planner,"Copy"),(m.Planner("NoAction"),"NoAction")):
            u = model(self.x, choices, mode)
            torch.testing.assert_close(u["score"], u["score"][:,:,:1].expand_as(u["score"]))
        h = m.Hierarchy(nominal, planner, m.Adapter(), "HJ")
        y, ref, raw = h.predict_packet(self.x)
        self.assertEqual(y.shape,(17,5,14))
        torch.testing.assert_close(raw, (h.last["goal"]-h.last["z"])[:,:70])
        self.assertTrue((h.last["choice"][self.x["ids"]==0] == -1).all())
        h.mode = "ZeroIntent"
        z, _, _ = h.predict_packet(self.x)
        torch.testing.assert_close(z, ref)
        self.assertTrue((y-z).abs().max() > 0)
        h.mode = "HJ"
        blank = dict(self.x, ids=self.x["ids"]*0)
        py, _, _ = h.predict_packet(blank)
        torch.testing.assert_close(py, nominal.predict_packet(blank)[0])

    def test_success_only_goals_and_both_adapter_inputs(self):
        for key in m.FITS:
            p = m.Planner(key)
            p.calibrate(self.b)
            loss, terms = p.objective(self.b)
            self.assertEqual("latent" in terms, key != "H0")
            loss.backward()
            self.assertGreater(float(p.f2[0].weight.grad.abs().sum()), 0.)
            self.assertGreater(float(p.f1[0].weight.grad.abs().sum()), 0.)
            _, empty = p.objective(m._take(self.b, slice(-114,None)))
            self.assertEqual(float(empty["goal"].detach()),0.)
        actor = Tiny("BC")
        a = m.Adapter()
        t = m._adapt_targets(self.b, actor, [m.Planner("H0"), m.Planner("HJ")])
        _, terms = m._adapt_objective(a, actor, t)
        terms["action"].backward()
        for block in (a.u,a.short,a.long):
            self.assertGreater(float(block[0].weight.grad.abs().sum()),0.)

    def test_round_trip_and_wrong_weights(self):
        def models(seed, device):
            return {name:Tiny(name).eval() for name in m.LOW}
        with TemporaryDirectory() as tmp, patch.object(m,"_data",return_value=(self.b,self.b,{})), \
                patch.object(m,"_named",side_effect=models), patch.object(m,"LOWDIR",Path(tmp)), \
                patch.object(m,"BATCH",16), patch.object(m,"STEPS",4), patch.object(m,"UPDATES",20):
            for name in m.LOW:
                m._path(3072,name).write_text(name)
            path = Path(tmp)/"fixture.pt"
            m.pilot(3072)
            r = m.fit(3072,"cpu", path)
            chk = m.verify(path)
            self.assertEqual(r["sha"], chk["sha"])
            with self.assertRaises(ValueError):
                m.fit(3072,"cpu",path)
            bad = Tiny("I11").eval()
            bad.beta.zero_()
            with self.assertRaises(ValueError):
                m.load(path, "HJ", bad)
            m._path(3072, "I11").write_text("other")
            with self.assertRaises(ValueError):
                m.verify(path)


if __name__ == "__main__":
    unittest.main()
