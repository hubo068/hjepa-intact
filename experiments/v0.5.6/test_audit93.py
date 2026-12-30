"""Offline invariants for two-packet consumption, safety and replay."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import audit93 as audit


class Decisions(unittest.TestCase):
    def setUp(self):
        self.idx = np.tile([0, 1, 0, 1], (2, 1))
        self.plan = np.arange(2*2*5*70, dtype=np.float32).reshape(2, 2, 5, 70).repeat(2, axis=1)
        self.obs = dict(ids=np.ones((2, 4, 2), int), skills=np.zeros((2, 4, 2), int),
                        goals=np.zeros((2, 4, 2, 4)))
        self.base = np.zeros((2, 4, 5, 14), np.float32)
        self.std = np.linspace(.01, .02, 14, dtype=np.float32)
        self.mean = np.linspace(-1., 1., 14, dtype=np.float32)
        self.raw = audit.selected_action(self.plan, self.idx, self.mean, self.std)
        self.saved = dict(plan=self.plan, chosen_index=self.idx, index=self.obs["ids"].copy(),
                          unit=self.obs["skills"].copy(), correction=self.raw.copy())

    def check(self, mode="two"):
        return audit.check_decisions(mode, self.obs, self.saved, self.raw, self.base)

    def test_selected_packet_for_both_arms_and_fifth_step(self):
        self.assertEqual(self.check(), [4, 4])
        self.assertEqual(self.check("copy"), [4, 4])
        for i in range(2):
            for q in range(4):
                delta = self.plan[i, q, q % 2].reshape(5, 14)
                np.testing.assert_array_equal(self.raw[i, q], delta*self.std+self.mean)

    def test_replanned_or_damaged_tail_not_accepted(self):
        self.plan[1, 1, 4, 69] += 1
        with self.assertRaises(AssertionError):
            self.check()
        self.saved["plan"] = self.plan[:, :, :-1]
        with self.assertRaises(AssertionError):
            self.check()

    def test_wrong_mode_and_wrong_index(self):
        with self.assertRaises(AssertionError):
            self.check("one")
        self.idx[0, 1] = 0
        with self.assertRaises(AssertionError):
            self.check()

    def test_wrong_phase_and_correction(self):
        self.saved["index"][0, 1, 0] += 1
        with self.assertRaises(AssertionError):
            self.check()
        self.saved["index"] = self.obs["ids"]
        self.saved["correction"][0, 2, 4, 13] += .1
        with self.assertRaises(AssertionError):
            self.check()

    def test_one_mode_zero_plan_and_unchanged_axes_allowed(self):
        self.idx.fill(0)
        self.plan.fill(0)
        self.raw[:] = self.base
        self.saved["correction"].fill(0)
        self.assertEqual(self.check("one"), [8, 0])

    def test_projection_uses_previous_sent_including_first_prefix(self):
        def project(previous, command):
            return command + previous, ["project"]

        previous = np.ones((2, 14))
        decoded = np.ones_like(self.raw)
        sent = np.broadcast_to(np.arange(2, 6)[None, :, None, None], self.raw.shape).copy()
        trace = [None]*8
        for q in range(4):
            for i in range(2):
                meta = dict(token=[1, 1], skills=[0, 0], goals=np.zeros((2, 4)).tolist())
                trace.append(dict(i=i, q=q+4, safe=["project"], meta=meta))
        args = project, trace, previous, decoded, sent, self.obs
        audit.check_safety(*args)
        trace[-1]["safe"] = []
        with self.assertRaises(AssertionError):
            audit.check_safety(*args)
        trace[-1]["safe"] = ["project"]
        sent[1, -1, 4, 13] += 1
        with self.assertRaises(AssertionError):
            audit.check_safety(*args)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch for CPU replay")
    def test_cpu_replay_consumes_current_frame_then_cache(self):
        import torch
        from types import SimpleNamespace

        calls = []
        def step(model, x, cache, mode):
            q = len(calls)
            calls.append(q)
            self.assertEqual(cache, None if not q else q-1)
            self.assertEqual(mode, "two")
            self.assertEqual(x["ids"].shape, (2, 2))
            self.assertTrue((x["goals"] == q).all())
            return (torch.tensor(self.raw[:, q]), torch.tensor(self.base[:, q]), q,
                    torch.tensor(self.plan[:, q]), q % 2)

        self.obs["goals"][:] = np.arange(4)[None, :, None, None]
        m = SimpleNamespace(name="Hand", absolute=False)
        stats = dict(mean=torch.tensor(self.mean), std=torch.tensor(self.std))
        api = SimpleNamespace(step92=step, stats92=lambda _: stats, BASELINES=("BC",))
        with patch.dict("sys.modules", {"robot92":api}):
            info = audit.replica(m, "two", self.obs, self.saved, self.raw, self.base)
            self.assertEqual(info["actor"], 0)
            self.assertEqual(calls, list(range(4)))
            # The same scripted step cannot conceal a command decoded from a different plan.
            self.raw[1, 3, 4, 13] += .01
            with self.assertRaises(AssertionError):
                audit.replica(m, "two", self.obs, self.saved, self.raw, self.base)
            self.assertEqual(len(calls), 4)


if __name__ == "__main__":
    unittest.main()
