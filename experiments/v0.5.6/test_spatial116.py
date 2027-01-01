import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import policy112
import spatial116 as s


class TestSpatial116(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(116)
        self.n = 6
        self.prior = nn.Module()
        self.prior.name = "G6"
        self.prior.base = nn.Module()
        self.prior.base.register_buffer("beta", torch.zeros(2, 163, 5, 35))
        self.stats = dict(mean=torch.full((14,), .0003), std=torch.full((14,), .01))
        self.x = dict(ids=torch.ones(self.n, 2, dtype=torch.long),
                      skills=torch.zeros(self.n, 2, dtype=torch.long),
                      goals=torch.zeros(self.n, 2, 4),
                      robot=torch.zeros(self.n, 5, 28),
                      prev=torch.zeros(self.n, 5, 14),
                      views=torch.zeros(self.n, 3, 384))
        self.b = dict(ids=self.x["ids"], skills=self.x["skills"], goals=self.x["goals"],
                      fixed=torch.full((self.n, 5, 14), .001),
                      hand=policy112.center(self.x), y=torch.full((self.n, 5, 14), .0025))
        self.ref = torch.zeros_like(self.b["y"])
        self.noise = torch.full_like(self.b["hand"], .002)

    def model(self, name):
        return s.Relative(name, self.prior, self.stats)

    def test_reference_and_zero(self):
        self.x["prev"].normal_(0, .04)
        self.x["robot"].normal_(0, .1)
        self.prior.base.beta.normal_(0, .1)
        fitted = self.prior.base.beta[:, 1, 0].reshape(2, 5, 7).transpose(0, 1).reshape(1, 5, 14)
        o = policy112.origin(self.x)
        for alpha in (.25, .125, .0625):
            ref = s.reference(self.x, alpha, self.prior.base.beta)
            torch.testing.assert_close(ref, (1.-alpha)*o+alpha*fitted, atol=1.e-6, rtol=0.)
        with patch.object(policy112.ds, "hand25", side_effect=AssertionError):
            torch.testing.assert_close(s.reference(self.x, 0., None), o.expand(-1, 5, -1))

    def test_direct_and_online_parity(self):
        self.x["goals"].normal_(0, .02)
        self.x["robot"].normal_(0, .02)
        self.b["hand"] = policy112.center(self.x)
        for g in s.NEW:
            m = self.model(g)
            with torch.no_grad():
                m.head.net[-1].weight.normal_(0., .01)
            with patch.object(policy112, "old_residual", return_value=self.b["fixed"]) as old:
                y, ref, mu = m.predict_packet(self.x)
                self.assertEqual(old.call_count, int(g != "Direct"))
            b = s.buffers(self.b, ref, 3)
            pred, target, _ = s._prediction(m, b)
            torch.testing.assert_close(pred.flatten(1), mu)
            torch.testing.assert_close(y, ref + pred*m.norm_std + m.norm_mean)
            torch.testing.assert_close(y - self.b["y"], (pred-target)*m.norm_std)
            self.assertEqual(y.shape, (6, 5, 14))
            self.assertRaises(ValueError, m.predict_packet, dict(self.x, next_robot=self.x["robot"]))

    def test_bias_blocks_only_spatial_terms(self):
        m = self.model("Bias")
        with torch.no_grad():
            m.head.net[-1].bias.view(5, 21)[:, :7].fill_(.25)
            m.head.net[-1].bias.view(5, 21)[:, 7:].fill_(1.)
        h = self.b["hand"] + .02
        b = m.correction(self.x["ids"], self.x["skills"], self.x["goals"], h)
        torch.testing.assert_close(b, torch.full_like(b, .25))
        self.assertFalse(torch.equal(b, m.head(self.x["ids"], self.x["skills"], self.x["goals"], h, True)))

    def test_augmentation_and_weights(self):
        b = s.buffers(self.b, self.ref, 3)
        clean = self.model("Clean")
        actual, terms = s.objective(clean, b, self.noise)
        torch.testing.assert_close(actual, s.objective(clean, b, self.noise * -7.)[0])
        self.assertEqual(float(terms["robust"]), 0.)
        direct = self.model("Direct")
        first, aux = s.objective(direct, b, self.noise)
        baseline = F.smooth_l1_loss(-self.stats["mean"].expand_as(self.ref)/.01,
                                    (self.b["y"]-self.stats["mean"])/.01)
        torch.testing.assert_close(aux["fit"], baseline)
        self.assertGreater(float(first), float(baseline))
        y = torch.zeros_like(self.ref)
        y[:, 1:4, 6] = 1.
        weights = s.weights(y, self.b["hand"])
        torch.testing.assert_close(weights[:, :, 2], weights[:, :, 6])
        torch.testing.assert_close(weights[0, :, 2], torch.tensor([1.,3.,2.,2.,1.]))
        torch.testing.assert_close(weights[0, :, 0], torch.tensor([1.,1.,1.5,1.5,1.]))
        self.assertTrue((weights[:, :, 7:] == 1.).all())

    def test_no_next_root_and_gradient_to_current_endpoint(self):
        data = dict(self.b, ids=torch.arange(6)[:, None].expand(-1, 2))
        b = s.buffers(data, self.ref, 3)
        self.assertEqual(b["valid"].tolist(), [True,True,False,True,True,False])
        self.assertEqual(b["next_ids"][:, 0].tolist(), [1,2,2,4,5,5])
        self.assertRaises(ValueError, s.buffers, data, self.ref, 4)
        # Independent gradients to current labels test that only step five
        # carries the local endpoint error into the second packet.
        b["y"] = b["y"].clone().requires_grad_()
        for g in s.MULTI:
            m = self.model(g)
            loss, terms = s.objective(m, b, self.noise)
            grad = torch.autograd.grad(terms["propagate"], b["y"], retain_graph=True)[0]
            self.assertTrue((grad[~b["valid"]] == 0).all())
            self.assertTrue((grad[:, :-1] == 0).all())
            self.assertGreater(float(grad[b["valid"], -1].abs().sum()), 0.)
            loss.backward()
            self.assertGreater(float(m.head.net[-1].bias.grad.abs().sum()), 0.)
            t = {k:v[~b["valid"]] for k,v in b.items()}
            self.assertEqual(float(s.objective(m, t, self.noise[~b["valid"]])[1]["propagate"]), 0.)
