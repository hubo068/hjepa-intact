"""CPU contracts for timing, assignment changes and the frozen C101 path."""
import importlib.util
from pathlib import Path
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch CPU required")
class GoalTest(unittest.TestCase):
    def setUp(self):
        import torch
        import goal107
        self.t, self.g = torch, goal107
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.manual_seed(107)
        torch.set_num_threads(2)
        ids = torch.zeros(2, 114, 2, dtype=torch.long)
        ids[:, :, 1] = 1+torch.arange(114)%54
        skills = (ids > 0).long()
        skills[:, 5:, 1] = 2
        self.data = dict(ids=ids, skills=skills, teach=torch.ones(2, 114, 2),
                         robot=torch.randn(2, 114, 5, 28),
                         prev=torch.randn(2, 114, 5, 14),
                         views=torch.randn(2, 114, 3, 384),
                         goals=torch.rand(2, 114, 2, 4),
                         y=torch.randn(2, 114, 5, 14)*.1,
                         object_valid=(ids > 0).float()[..., None].expand(-1, -1, -1, 2),
                         object_future=torch.randn(2, 114, 2, 2, 6)*.1,
                         object_hold=torch.zeros(2, 114, 2, 2))

    def test_no_crossing_into_new_skill_or_new_root(self):
        d = self.data
        r, t, times, ok = self.g.windows(d, [[0, 0], [1, 110]])
        self.assertEqual(r.tolist(), [0]*7+[1]*7)
        self.assertEqual(times[:3].tolist(), [[1, 3, 5], [2, 4, 5], [3, 5, 5]])
        self.assertEqual(ok[:5, 1].tolist(), [True, True, True, False, False])
        self.assertEqual(ok[7:].sum(0).tolist(), [3, 1, 0])
        self.assertLess(int(t.max()), 114)
        self.assertLess(int(times.max()), 114)
        d["ids"][0, 2, 1] = 109
        # A brief change followed by a return still ends the old skill.
        _, _, end, active = self.g.windows(d, [[0, 0]])
        self.assertEqual(int(end[0, 2]), 2)
        self.assertFalse(active[0, 1])
        d["teach"][0, 1] = 0.
        _, _, _, active = self.g.windows(d, [[0, 0]])
        self.assertEqual(active[0].tolist(), [True, False, False])
        with self.assertRaises(ValueError):
            self.g.windows(d, [[1, 111]])

    def test_object_alignment_excludes_twenty_step_field(self):
        t, d = self.t, self.data
        d["object_future"][0, :, 1, 0, 0] = t.arange(114)
        d["object_future"][..., 1, :] = -1
        d["object_hold"][0, 2, 1, 0] = 1.
        r, _, times, valid = self.g.windows(d, [[0, 0]])
        xyz, held, mask = self.g.object_labels(d, r, times, valid)
        self.assertEqual(xyz[0, :, 1, 0].tolist(), [0., 2., 4.])
        self.assertEqual(held[0, :, 1].tolist(), [0., 1., 0.])
        self.assertFalse(mask[..., 0].any())
        self.assertTrue(t.equal(mask[..., 1], valid))

    def _model(self, name):
        if not Path("cache/v056/reference90").is_dir():
            self.skipTest("requires pinned author modules on A10")
        import actor97
        t = self.t
        stats = dict(mean=t.zeros(14), std=t.ones(14)*.1,
                     absolute_mean=t.zeros(14), absolute_std=t.ones(14))
        base = actor97.create("C101", 3072, t.zeros(2, 163, 5, 35), stats)
        return self.g.Goal107(base, name)

    def test_only_enabled_losses_and_parameters(self):
        t = self.t
        first = None
        x = {k:self.data[k][:, 0] for k in self.g.ds.INPUT}
        for name in self.g.GROUPS:
            m = self._model(name).train()
            self.assertFalse(m.base.training)
            self.assertFalse(any(p.requires_grad for p in m.base.parameters()))
            # Loss switches must not change initialized policy outputs.
            with t.no_grad():
                y, ref, mu = m.predict_packet(x)
                if first is None:
                    first = y
                t.testing.assert_close(first, y)
                self.assertEqual(y.shape, (2, 5, 14))
                self.assertEqual(mu.shape, (2, 70))
                t.testing.assert_close(y, ref+(mu.view_as(ref)*m.norm_std+m.norm_mean))
            loss, terms = m.objective(self.data, [[0, 0], [1, 110]])
            self.assertTrue(t.isfinite(loss))
            self.assertTrue(all(v.ndim == 0 for v in terms.values()))
            self.assertEqual(int(terms["n15"]), 6)
            self.assertEqual(bool(terms["nend"]), name != "G3")
            self.assertEqual(bool(terms["n5"]), name != "G3")
            self.assertEqual(bool(terms["nrel"]), name in ("G5", "G6"))
            self.assertEqual(bool(terms["nexec"]), name == "G6")
            if name == "G6":
                for module in (m.h0, m.adapter):
                    gradients = t.autograd.grad(terms["execute"], list(module.parameters()),
                                                allow_unused=True, retain_graph=True)
                    self.assertTrue(any(v is not None and v.abs().sum() for v in gradients))
            loss.backward()
            self.assertTrue(all(p.grad is None for p in m.base.parameters()))
            for module in (m.h0, m.adapter, m.relation):
                active = any(p.grad is not None and p.grad.abs().sum() for p in module.parameters())
                self.assertEqual(active, module is not m.relation or name in ("G5", "G6"))

    def test_no_future_input_or_unmasked_empty_loss(self):
        m = self._model("G6")
        x = {k:self.data[k][:, 0] for k in self.g.ds.INPUT}
        with self.assertRaises(ValueError):
            m.predict_packet(dict(x, object_hold=self.data["object_hold"][:, 0]))
        self.data["teach"].zero_()
        loss, terms = m.objective(self.data, [[0, 0]])
        self.assertEqual(float(loss), 0.)
        self.assertTrue(all(float(v) == 0 for v in terms.values()))
        loss.backward()
        self.assertTrue(all(p.grad is None or not p.grad.count_nonzero() for p in m.parameters()))
