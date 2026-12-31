"""CPU regressions for reference interventions. No simulation or checkpoint use."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "requires the project PyTorch environment")
class GoalRuntimeTests(unittest.TestCase):
    def test_group_identity(self):
        from live108 import validate_job
        j = dict(policy="G6Zero", key="G6_3073", training=3073, use="one",
                 recovery=False, fallback=True)
        for name in ("G6", "G6Zero", "G6Half"):
            validate_job(dict(j, policy=name))
        for bad in (dict(key="G6Zero_3073"), dict(training=3072), dict(policy="G5"),
                    dict(fallback=False), dict(recovery=True), dict(use="two")):
            with self.assertRaises(AssertionError):
                validate_job(dict(j, **bad))

    @staticmethod
    def sample():
        x = dict(prev=torch.ones(2, 5, 14), robot=torch.zeros(2, 5, 28),
                 ids=torch.ones(2, 2, dtype=torch.long), goals=torch.zeros(2, 2, 4),
                 skills=torch.ones(2, 2, dtype=torch.long), views=torch.zeros(2, 3, 384))
        x["robot"][:, -1, :14] = 2.
        beta = torch.zeros(2, 163, 5, 35)
        beta[:, 1, 0, :] = 3.
        return x, beta

    def test_two_arms_and_all_five_steps(self):
        from live108 import declared_reference
        from robotdata91 import SCALE
        x, beta = self.sample()
        # Measured XYZ and previous issued rotation/closure in each arm.
        origin = torch.tensor(SCALE) * torch.tensor([2., 2., 2., 1., 1., 1., 1.]*2)
        for name, alpha in (("C101", .25), ("G6", .25), ("G6Half", .125), ("G6Zero", 0.)):
            ref = declared_reference(name, beta, x)
            self.assertEqual(tuple(ref.shape), (2, 5, 14))
            expected = origin*(1-alpha) + alpha*3.
            torch.testing.assert_close(ref, expected.expand_as(ref), atol=1.e-6, rtol=0.)
        beta.fill_(float("nan"))
        torch.testing.assert_close(declared_reference("G6Zero", beta, x), origin.expand_as(ref))

    def test_detect_wrong_reference_and_padding(self):
        from live108 import audited_step, declared_reference, policy107
        x, beta = self.sample()
        m = SimpleNamespace(name="G6Half", base=SimpleNamespace(beta=beta))
        good = declared_reference("G6Half", beta, x)
        plan = torch.zeros(2, 5, 70)
        with patch.object(policy107, "step", return_value=(good, good.clone(), None, plan, 0)) as run:
            audited_step(m, x, None, "one")
            run.return_value[1][:, 4, 13] += .01
            with self.assertRaises(AssertionError):
                audited_step(m, x, None, "one")
            run.return_value = (good, good, None, plan, 0)
            plan[:, 1, 0] = 1.
            with self.assertRaises(AssertionError):
                audited_step(m, x, None, "one")
