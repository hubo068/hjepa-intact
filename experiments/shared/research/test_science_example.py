"""Synthetic CPU contract tests. No benchmark input or output participates."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import science_checks as gates
import science_example as toy
import science_runner as runner


class ExampleTests(unittest.TestCase):
    def test_template_does_not_request_gpu_or_real_data(self):
        for flat in (True, False):
            p = toy.plan("fixture_example", flat)
            self.assertEqual(p["budget"], {"cpu": 6})
            self.assertEqual(p["research"]["domain"], "fixture")
            self.assertEqual(gates.preflight(p, runner.ROOT)["roots"], 2)
            for f in p["inputs"]:
                self.assertTrue(f.startswith("src/" if flat else "experiments/"))
                self.assertTrue(f.endswith(".py"))

    def test_initial_gradient_by_finite_difference(self):
        import random
        fit = toy.train("Affine", 1)
        initial = random.Random(toy.SEED).uniform(-.1, .1)
        def mse(slope, bias):
            return sum((slope*x/2+bias-toy.target(x))**2 for x in toy.TRAIN.values())/len(toy.TRAIN)
        h = 1e-5
        ds = (mse(initial+h, 0)-mse(initial-h, 0))/(2*h)
        db = (mse(initial, h)-mse(initial, -h))/(2*h)
        self.assertAlmostEqual(fit["gradients"]["slope"], abs(ds), places=8)
        self.assertAlmostEqual(fit["gradients"]["bias"], abs(db), places=8)
        self.assertAlmostEqual(fit["parameters"]["slope"], initial-.2*ds, places=8)
        self.assertAlmostEqual(fit["parameters"]["bias"], -.2*db, places=8)

    def test_feedback_score_and_weights_are_rechecked(self):
        s = toy.plan("fixture_checks")["research"]
        fits = [toy.train(g, toy.STEPS) for g in toy.GROUPS]
        episodes = [toy.episode(f, i, s) for i in toy.ROOTS for f in fits]
        toy.verify(fits, episodes)
        bad = deepcopy(episodes)
        bad[0]["packets"][0]["feedback"][4][13] += .01
        with self.assertRaisesRegex(ValueError, "state drift"):
            toy.verify(fits, bad)
        bad = deepcopy(episodes)
        bad[0]["success"] = not bad[0]["success"]
        with self.assertRaisesRegex(ValueError, "wrong score"):
            toy.verify(fits, bad)
        bad = deepcopy(fits[0])
        bad["parameters"]["slope"] += .001
        with self.assertRaisesRegex(ValueError, "changed fixture weights"):
            toy.episode(bad, 101, s)

    def test_all_five_stages_then_verified_resume(self):
        tmp = runner.ROOT/"tmp"
        tmp.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=tmp) as d:
            p = Path(d)/"fixture_example"
            sha = runner.freeze(toy.plan("fixture_example"), p)
            state = runner.run(p, sha)
            self.assertEqual(state["status"], "done")
            self.assertEqual([a["task"] for a in state["attempts"]], list(gates.PHASES))
            self.assertEqual(state["remaining"], {"cpu": 1})
            result = state["science"]
            self.assertEqual(result["mode"], "fixture")
            self.assertEqual(result["independent_layouts"], 2)
            self.assertEqual(result["counts"][toy.TASK], dict(Linear=0, Affine=1))
            self.assertEqual(result["execution"]["failed"], 3)
            self.assertEqual(result["execution"]["safety"], 14)
            self.assertEqual(result["execution"]["rule"], 0)
            self.assertEqual(result["execution"]["packets"], 4)
            replay = runner.run(p, sha)
            self.assertEqual(replay["attempts"], state["attempts"])
            self.assertEqual(replay["science"], result)


if __name__ == "__main__":
    unittest.main()
