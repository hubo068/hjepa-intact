"""Small CPU-only tests for the recovery fit and online scorer."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import recovery55 as rec
import trainrec55 as fit


def observations(n, split="train", informative=True):
    rng = np.random.default_rng(5401)
    rows = []
    for i in range(n):
        y = i % 4
        p = .9 * np.eye(4)[y] + .025 if informative else np.full(4, .25)
        h = rng.normal(0., .01, rec.HIDDEN)
        h[y] += 8.
        rows.append(dict(seed=(100 if split == "train" else 700) + i // 2,
                         split=split, truth=rec.CLASSES[y], ok=y == 0,
                         probs=dict(zip(rec.CLASSES, p.tolist())),
                         frames=np.zeros((11, 29)).tolist(), hidden=h.tolist(),
                         action="relocate", recovered=y == 1))
    return rows


class RecoveryTest(unittest.TestCase):
    def test_causal_shape_and_probability_checks(self):
        row = observations(1)[0]
        p, f = row["probs"], row["frames"]
        x = rec.features(p, f)
        self.assertEqual(len(x), len(rec.NAMES))
        f[0][0] = float("nan")
        f[-1][28] = 9.
        np.testing.assert_array_equal(x, rec.features(p, f))
        with self.assertRaises(ValueError):
            rec.features(p, f[-9:])
        with self.assertRaises(ValueError):
            rec.features(dict(p, held=.1), f)
        f[-1][0] = float("nan")
        with self.assertRaises(ValueError):
            rec.features(p, f)

    def test_group_split_and_label_scope(self):
        tr = observations(16)
        va = observations(8, "val")
        train, val = fit.split(tr + va)
        self.assertEqual([len(train), len(val)], [16, 8])
        va[0]["seed"] = tr[0]["seed"]
        with self.assertRaises(ValueError):
            fit.split(tr + va)
        with self.assertRaises(ValueError):
            fit.split(tr + observations(2, "test"))
        old = fit.arrays(tr)
        tr[0].update(action="search", ok=False, recovered=True)
        for a, b in zip(old, fit.arrays(tr)):
            np.testing.assert_array_equal(a, b)

    def test_hidden_can_change_decision_and_obs_ignores_it(self):
        rows = observations(20, informative=False)
        x = fit.arrays(rows)
        obs = fit.fit(x, "Obs", 601)
        joint = fit.fit(x, "Joint", 601)
        joint = json.loads(json.dumps(joint, allow_nan=False))
        j = fit.evaluate(joint, x, rows, [{} for r in rows], "Joint")
        self.assertEqual(j["accuracy"], 1.)
        self.assertGreater(j["raw_zero"]["decisions_changed"], 0)
        self.assertEqual(j["train_mean"]["accuracy"], .25)
        p, f = rows[0]["probs"], rows[0]["frames"]
        with self.assertRaises(ValueError):
            rec.predict(joint, p, f)
        self.assertEqual(rec.predict(obs, p, f), rec.predict(obs, p, f, rows[1]["hidden"]))
        with self.assertRaises(ValueError):
            rec.predict(joint, p, f, [1.] * (rec.HIDDEN - 1))

    def test_small_sample_and_determinism(self):
        rows = observations(3)
        for r in rows:
            r["hidden"] = [0.] * rec.HIDDEN
        data = fit.arrays(rows)
        model = fit.fit(data, "Joint", 602)
        self.assertEqual(model["rank"], 0)
        self.assertEqual(model, fit.fit(data, "Joint", 602))
        pred = fit.evaluate(model, data, rows, [{} for r in rows], "Joint")
        self.assertIsNone(pred["recall"]["search"])

    def test_end_to_end_train_only(self):
        tr, va = observations(24), observations(8, "val")
        for r in va:
            r["hidden"][0] += 100.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "data.json"
            src.write_text(json.dumps(tr + va), encoding="utf8")
            with patch.multiple(fit, DATA=src, OUT=root/"runs", WEIGHTS=root/"weights"):
                fit.main()
            summary = json.loads((root/"runs"/"summary.json").read_text(encoding="utf8"))
            self.assertEqual(len(summary["metrics"]), 6)
            for seed in fit.SEEDS:
                m = root / "weights" / f"Joint_{seed}.json"
                self.assertEqual(summary["metrics"][m.stem]["sha256"], fit.sha(m))
                model = json.loads(m.read_text(encoding="utf8"))
                np.testing.assert_allclose(model["center"], fit.arrays(tr)[1].mean(0))
                self.assertEqual(summary["metrics"][m.stem]["validation"]["accuracy"], 1.)


if __name__ == "__main__":
    unittest.main()
