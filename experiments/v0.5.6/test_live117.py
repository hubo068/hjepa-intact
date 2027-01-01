"""CPU regressions for reference interventions. No simulation or checkpoint use."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from probe117 import jobs, indices
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None


class Assignment(unittest.TestCase):
    def test_cover_exactly_once_and_keep_device_3_unavailable(self):
        for run, sizes in [("v056_roots117", [1,1]), ("v056_dev117",[7,7,6]),
                           ("v056_pair118",[22,21,21])]:
            visible = ",".join(map(str,range(len(sizes))))
            with TemporaryDirectory() as folder, patch.dict(os.environ,PROJECT="",CUDA_VISIBLE_DEVICES=visible):
                os.environ["PROJECT"]=folder
                (Path(folder)/"logs").mkdir()
                (Path(folder)/"logs/v056_feedback116_authorized.json").write_text(
                    json.dumps(dict(episodes=840,withheld=[3],max_gpus=3)))
                work=Path(folder)/"runs"/run
                work.mkdir(parents=True)
                tasks=[dict(run=f"{run}_{i}",seeds=list(range(10))) for i in range(sum(sizes))]
                schedule=work/"schedule.json"
                schedule.write_text(json.dumps(tasks))
                packs=[jobs(run,i) for i in range(len(sizes))]
                self.assertEqual(list(map(len,packs)),sizes)
                self.assertCountEqual(sum(packs,[]),tasks)
                for pack,seq in zip(packs,indices(run),strict=True):
                    self.assertEqual(pack,[tasks[i] for i in seq])
                self.assertRaises(AssertionError,jobs,run,len(sizes))
                self.assertRaises(AssertionError,jobs,run,3)
                os.environ["CUDA_VISIBLE_DEVICES"]="0,1,2,3"
                self.assertRaises(AssertionError,jobs,run,0)
                os.environ["CUDA_VISIBLE_DEVICES"]=visible
                self.assertRaises(KeyError,jobs,"other",0)
                schedule.write_text(json.dumps(tasks[:-1]))
                self.assertRaises(AssertionError,jobs,run,0)
                schedule.write_text(json.dumps(tasks[:-1]+[tasks[0]]))
                self.assertRaises(AssertionError,jobs,run,0)


@unittest.skipIf(torch is None, "requires the project PyTorch environment")
class GoalRuntimeTests(unittest.TestCase):
    def test_group_identity(self):
        from live117 import validate_job
        j = dict(policy="Zero", key="Zero_3073", training=3073, use="one",
                 recovery=False, fallback=True)
        for name in ("G6", "Small", "Clock", "Zero", "BC", "I00"):
            validate_job(dict(j, policy=name,key=f"{name}_3073"))
        for bad in (dict(key="Other_3073"), dict(training=3072), dict(policy="D12"),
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
        from live117 import declared_reference
        from robotdata91 import SCALE
        x, beta = self.sample()
        # Measured XYZ and previous issued rotation/closure in each arm.
        origin = torch.tensor(SCALE) * torch.tensor([2., 2., 2., 1., 1., 1., 1.]*2)
        for name, alpha in (("C101", .25), ("G6", .25), ("R12", .125), ("Small", .0625), ("Zero", 0.)):
            ref = declared_reference(name, beta, x)
            self.assertEqual(tuple(ref.shape), (2, 5, 14))
            expected = origin*(1-alpha) + alpha*3.
            torch.testing.assert_close(ref, expected.expand_as(ref), atol=1.e-6, rtol=0.)
        beta.fill_(float("nan"))
        torch.testing.assert_close(declared_reference("Zero", beta, x), origin.expand_as(ref))

    def test_detect_wrong_reference_and_padding(self):
        from live117 import audited_step, declared_reference, policy116
        x, beta = self.sample()
        m = SimpleNamespace(name="R12", base=SimpleNamespace(beta=beta),
                            norm_std=torch.ones(14), norm_mean=torch.zeros(14))
        good = declared_reference("R12", beta, x)
        plan = torch.zeros(2, 5, 70)
        with patch.object(policy116, "step", return_value=(good, good.clone(), None, plan, 0)) as run:
            audited_step(m, x, None, "one")
            run.return_value[1][:, 4, 13] += .01
            with self.assertRaises(AssertionError):
                audited_step(m, x, None, "one")
            run.return_value = (good, good, None, plan, 0)
            plan[:, 1, 0] = 1.
            with self.assertRaises(AssertionError):
                audited_step(m, x, None, "one")
            plan.zero_()
            plan[0,0,69] = .02
            with self.assertRaises(AssertionError):
                audited_step(m, x, None, "one")

    def test_against_published_affine_input(self):
        import robotdata91 as ds
        from live117 import COEFFICIENT, declared_reference
        x, beta = self.sample()
        rng = torch.Generator().manual_seed(123)
        x["goals"] = torch.randn(2,2,4,generator=rng)*.15
        x["ids"][0,1],x["ids"][1,0] = 144, 0
        beta = torch.randn(beta.shape,generator=rng)*.1
        g = ds.hand25(x,beta)
        origin = declared_reference("Zero", beta, x)
        for name, alpha in COEFFICIENT.items():
            compare = (4*alpha)*g + (1-4*alpha)*origin
            torch.testing.assert_close(declared_reference(name,beta,x),compare,atol=1.e-6,rtol=0.)

    def test_near_stages_have_separate_times(self):
        from live117 import separations
        import numpy as np
        x = np.zeros((570,2,7))
        x[:,1,0] = .2
        raw, sent, actual = [x.copy() for _ in range(3)]
        raw[0,1,0] = .09
        sent[0,1,0] = .11
        actual[-1,1,0] = .05
        result = separations(raw,sent,actual)
        self.assertEqual(result["raw"]["first"],21)
        self.assertEqual(result["sent"]["near"],0)
        self.assertIsNone(result["sent"]["first"])
        self.assertEqual(result["actual"]["at"],590)
        self.assertEqual(result["actual"]["min_mm"],50.)
        self.assertEqual(result["raw"]["at_actual_min"],200.)
        actual[42,1,2] = np.nan
        self.assertRaises(AssertionError,separations,raw,sent,actual)
