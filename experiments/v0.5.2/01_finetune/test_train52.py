"""V0.5.2 synthetic data, paired sampling, and actor update tests."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from train52 import (FIELDS, SHAPES, UNFREEZE, _weights, plan, simulation, paired, swap_red_green,
                     configure, check_freeze, head, load52, predict)


class SamplerTest(unittest.TestCase):
    @staticmethod
    def sample(start=0):
        d = {k: np.zeros((12, *sh), np.float32) for k, sh in zip(FIELDS, SHAPES)}
        d.update(seed=np.arange(12)//4+start, retry=np.arange(12) < 2,
                 source=np.array(["run"]*12), frame=np.arange(12), stage=np.arange(12)%3)
        return d

    def test_pairing(self):
        sim = self.sample()
        a, k = plan(601, 8, sim, 100)
        self.assertEqual(k, 32)
        self.assertEqual(a.shape, (100, 256))
        np.testing.assert_array_equal(a, plan(601, 8, sim, 100)[0])
        self.assertFalse(np.array_equal(a, plan(602, 8, sim, 100)[0]))
        self.assertTrue((a[:, :128] < 8).all())
        self.assertTrue((a[:, 128:] >= 8).all())
        np.testing.assert_array_equal(sim["retry"][a[:, 128:]-8].sum(1), np.full(100, k))

    def test_no_retries(self):
        sim = self.sample()
        sim["retry"][:] = False
        self.assertEqual(plan(601, 8, sim, 3)[1], 0)
        sim["retry"][:] = True
        self.assertEqual(plan(601, 8, sim, 3)[1], 128)

    def test_balance(self):
        w = _weights(np.array([0, 0, 0, 1, 1]), np.array([0, 0, 0, 0, 1]))
        np.testing.assert_allclose(w, [1/12, 1/12, 1/12, 1/4, 1/2])

    def test_swap(self):
        x = self.sample()["x"]
        self.assertFalse(swap_red_green(x)[1].any())
        x[:, :18] = 1.
        x[:, 12:18] = [.2, .3, .9, .8, .8, 1.]
        x[4, [116, 119, 136, 137, 138]] = 1.
        x[6, [118, 120, 136, 137, 138]] = 1.
        out, keep = swap_red_green(x)
        np.testing.assert_array_equal(np.flatnonzero(keep), [4, 6])
        np.testing.assert_array_equal(out[4, 125:131], x[4, 12:18])
        np.testing.assert_array_equal(out[6, 125:131], x[6, :6])
        np.testing.assert_array_equal(out[:, :116], x[:, :116])
        np.testing.assert_array_equal(out[:, 133:], x[:, 133:])
        np.testing.assert_allclose(out[4, 131:133], [.54, .45])

    def test_cache_validation(self):
        with tempfile.TemporaryDirectory() as name:
            tr, va = Path(name)/"train.npz", Path(name)/"val.npz"
            np.savez(tr, **self.sample())
            np.savez(va, **self.sample(3))
            self.assertEqual(simulation(name)["val"]["seed"].min(), 3)
            for error in ("leak", "nan", "duplicate"):
                data = self.sample(2 if error == "leak" else 3)
                if error == "nan":
                    data["z"][0, 2] = np.nan
                if error == "duplicate":
                    data["frame"][1] = 0
                np.savez(va, **data)
                with self.assertRaises(ValueError):
                    simulation(name)

    def test_paired_intervals(self):
        values = dict()
        for key, val in (("T3_601", 3), ("T3_602", 5), ("T1_601", 5), ("T1_602", 7)):
            values[key] = dict(group=key[:2], real=[val]*4, sim=[-val]*2)
        out = paired(values)
        self.assertEqual(out["real"]["T3-T1"]["ci95"], [-2., -2.])
        self.assertEqual(out["sim"]["T3-T1"]["n"], 2)
        self.assertEqual(out["sim"]["T3-T1"]["lower"], 0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
class FreezeTest(unittest.TestCase):
    def test_control(self):
        import torch
        from intact import Intact
        torch.manual_seed(52)
        model = torch.nn.Module()
        model.control = Intact()
        model.encoder = torch.nn.Linear(14, 384)
        base = {k:v.clone() for k, v in model.state_dict().items()}
        vals = tuple(torch.randn(3, *sh) for sh in SHAPES)
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/"weights.pt"
            for group in UNFREEZE:
                method = "bc" if group.startswith("BC") else "intact"
                model.load_state_dict(base)
                net = head(method)
                initial = {k:v.clone() for k, v in net.state_dict().items()}
                opt = configure(model, net, group, fused=False)
                if opt:
                    y = predict(net, method, model.control, *vals[:4])
                    torch.nn.functional.smooth_l1_loss(y, vals[4]).backward()
                    opt.step()
                check_freeze(model, net, base, initial, group)
                with torch.no_grad():
                    expected = predict(net, method, model.control, *vals[:4])
                    torch.save(dict(group=group, version="0.5.2", method=method,
                                    head=net.state_dict(), actor=model.control.actor.state_dict(),
                                    action_encoder=model.control.action_encoder.state_dict()), path)
                    model.load_state_dict(base)
                    restored, how = load52(model.control, path)
                    actual = predict(restored, how, model.control, *vals[:4])
                    self.assertTrue(torch.equal(expected, actual))


if __name__ == "__main__":
    unittest.main()
