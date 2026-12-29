"""Check the exploratory horizon loss against the original two-term graph."""
import unittest
import torch
from actor62 import Motion
from inverse64 import OneInverse
from test_actor62 import synthetic


class TestHorizon(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_each_branch_retains_correct_shared_terms(self):
        torch.manual_seed(534)
        b = synthetic()
        full = Motion()
        for horizon, key in [("future","local"), ("long","goal")]:
            one = OneInverse("shared", horizon)
            one.load_state_dict(full.state_dict())
            torch.manual_seed(15)
            base, parts = full.objective(b)
            torch.manual_seed(15)
            loss, check = one.objective(b)
            for field in ("direct","reg","forward"):
                torch.testing.assert_close(check[field], parts[field])
            torch.testing.assert_close(check["inverse"], parts[key])
            torch.testing.assert_close(base-loss, parts["goal" if key == "local" else "local"])
            loss.backward()
            self.assertGreater(one.control.delta[-1].weight.grad.abs().sum(), 0)
            self.assertGreater(one.control.actor[-1].weight.grad.abs().sum(), 0)

    def test_long_mask_and_unused_inputs(self):
        b = synthetic()
        near, far = (OneInverse("shared", h) for h in ("future","long"))
        b["long_valid"].zero_()
        self.assertEqual(far.objective(b)[1]["inverse"].item(), 0)
        del b["long_state"], b["long_dino"], b["long_valid"]
        self.assertTrue(torch.isfinite(near.objective(b)[0]))
        with self.assertRaises(ValueError):
            near.objective(b, False, True)


if __name__ == "__main__":
    unittest.main()
