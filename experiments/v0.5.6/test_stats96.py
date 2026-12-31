"""Synthetic fixtures only. No policy, environment or real trajectory is used."""
from copy import deepcopy
from itertools import product
import json
import unittest

import numpy as np

import stats96 as s


ROOTS = tuple(range(40, 60))
SEEDS = (3072, 3073)


def episode(g, seed, root):
    i, j = root-40, seed-3072
    if g in s.CUBE:
        a, b, c = map(int, g[1:])
        event, pickup = bool(a and c), bool(b or (a and c))
        miss = 100 + i + j - a*i + b*20 - c*(j+1)
    else:
        # DropI and NoneAux have no event. DropF is tied with Full on
        # root 40 after aggregation, although the two seeds disagree.
        event = {"Full": i > 0 or j == 0, "DropF": i == 0 and j == 1,
                 "Split": i <= 2, "I00": i <= 5, "BC": i < 10}.get(g, False)
        pickup = event or g == "DropI"
        miss = 3.0 + i
    piece = dict(pickup=pickup, transport=event, event=event, passed=event,
                 empty=not pickup, dip=False, slip=False, separated=False)
    red = dict(target=True, initial=2.0, pickup=pickup, crossing=85 if pickup else None,
               first_pickup=95 if pickup else None, confirmed=109 if pickup else None,
               ticks={k: dict(miss=miss, dz=-3.0) for k in s.TICKS})
    for key in ("offset", "miss", "guard", "track", "vertical", "stale"):
        red[key] = 4.0 if pickup else None
    return dict(seed=root, training=seed, group=g, pieces={k: piece for k in ("red", "yellow", "green")},
                red=red, targets=[True]*3, event=event, native=event, passed=event,
                bridge=event, strict=event, home=True, near=0, min_mm=120.0, wrist_gap=2.,
                change_mm=5., change_jaw=.1, total=7980, edits=3, edit_steps=2, edit_fifth=1,
                task_edits=0)


def panels(groups, seeds=SEEDS):
    return [dict(job=f"{g}_{t}_{start}", rows=[episode(g, t, l) for l in ROOTS[start:start+10]],
                 latency_ms=[170.] + [8.]*113, actor=1.e-6, axes=70, use="one", selected=[1140, 0])
            for g, t, start in product(groups, seeds, range(0, len(ROOTS), 10))]


def main(records, tests=s.TESTS):
    return s.analyze(records, ROOTS, s.MAIN, SEEDS, tests)


class StatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = panels(s.MAIN)
        cls.results = main(cls.records)

    def test_primary_pairing(self):
        q = self.results
        self.assertEqual(q, json.loads(json.dumps(q, allow_nan=False)))
        self.assertEqual((q["layouts"], q["pairs"], q["episodes"]), (20, 40, 280))
        self.assertEqual(q["counts"]["Full"]["event"], 39)
        self.assertEqual(q["by_training"]["3072"]["counts"]["Full"]["event"], 20)
        self.assertEqual(q["by_training"]["3073"]["counts"]["Full"]["event"], 19)
        self.assertEqual(q["by_layout"]["40"]["Full"], 1)
        d = q["tests"]["Full-DropF"]
        self.assertEqual(d["votes"], dict(wins=39, losses=1, ties=0))
        self.assertEqual((d["wins"], d["losses"], d["ties"]), (19, 0, 1))
        self.assertNotIn(40, d["changed"])
        self.assertEqual(d["delta"], 38/40)
        self.assertEqual(d["p"], 2/2**19)
        self.assertEqual(d["holm"], 4*2/2**19)
        self.assertEqual(q["tests"]["Full-DropI"]["holm"], 6*2/2**20)
        self.assertEqual(q["pickup_tests"]["Full-DropI"]["delta"], -1/40)
        self.assertNotIn("p", q["pickup_tests"]["Full-DropI"])
        self.assertNotIn("holm", q["interaction"]["event"])
        self.assertEqual(q["interaction"]["event"]["delta"], 38/40)
        self.assertEqual(q["interaction"]["pickup"]["delta"], -2/40)

    def test_layout_resampling_and_order(self):
        sample = np.random.default_rng(650617).integers(20, size=(20000, 20))
        ci = np.quantile((sample != 0).mean(1), [.025, .975])
        np.testing.assert_allclose(self.results["tests"]["Full-DropF"]["ci"], ci)
        other = deepcopy(self.records)
        for batch in other:
            batch["rows"].reverse()
        self.assertEqual(self.results, s.analyze(other[::-1], ROOTS[::-1], s.MAIN,
                                                SEEDS[::-1], s.TESTS))

    def test_valid_failure_and_denominators(self):
        q = self.results
        self.assertEqual(q["counts"]["NoneAux"]["event"], 0)
        self.assertEqual(q["red"]["NoneAux"]["closed"], 0)
        self.assertIsNone(q["red"]["NoneAux"]["crossing"])
        self.assertIsNone(q["red"]["NoneAux"]["vertical"])
        self.assertEqual(q["red"]["Full"]["closed"], 39)
        self.assertEqual(q["red"]["Full"]["crossing"], 85.)
        self.assertEqual(q["red"]["Full"]["first_pickup"], 95.)
        self.assertEqual(q["red"]["Full"]["ticks"]["65"]["miss"], 12.5)
        ops = q["ops"]["BC"]
        self.assertEqual(ops["latency_ms"]["n"], 4*114)
        self.assertEqual(ops["latency_ms"]["over_packet_period"], 4)
        self.assertEqual(ops["edit_rate"], 3/7980)
        self.assertEqual(ops["fifth_total"], 40*114*14)

    def test_unseen_or_missing_target(self):
        batches = deepcopy(self.records)
        row = batches[0]["rows"][0]
        row["targets"][0] = row["red"]["target"] = False
        for k in ("offset", "stale", "initial"):
            row["red"][k] = None
        counts = main(batches)["red"]["Full"]
        self.assertEqual((counts["target"], counts["closed"], counts["targeted_closed"]), (39, 39, 38))

    def test_development_factor_means(self):
        groups = s.CUBE + ("Full",)
        samples = panels(groups)
        q = s.analyze(samples, ROOTS, groups, SEEDS, [])
        self.assertEqual((q["primary"], q["tests"], q["interaction"]), (None, {}, {}))
        f = q["factors"]
        self.assertEqual(f["feedback"]["pickup"]["delta"], .75)
        self.assertEqual(f["loss"]["event"]["delta"], .5)
        self.assertEqual(f["loss"]["miss65"]["delta"], -9.5)
        self.assertEqual(f["goal"]["miss65"]["delta"], -1.5)
        self.assertEqual(f["feedback"]["miss65"]["ci"], [20., 20.])
        self.assertEqual(f["loss"]["event"]["conditional"]["C100-C000"], 0.)
        self.assertEqual(f["loss"]["event"]["conditional"]["C101-C001"], 1.)
        self.assertEqual(f["loss"]["event"]["pairs"], 160)
        sample = np.random.default_rng(650617).integers(20, size=(20000, 20))
        ci = np.quantile(-sample.mean(1), [.025, .975])
        np.testing.assert_allclose(f["loss"]["miss65"]["ci"], ci)
        self.assertNotIn("p", f["loss"]["pickup"])
        self.assertEqual(q, json.loads(json.dumps(q, allow_nan=False)))
        single = s.analyze(panels(groups, SEEDS[:1]), ROOTS, groups, SEEDS[:1], [])
        self.assertEqual(single["factors"]["goal"]["miss65"]["delta"], -1.)
        with self.assertRaises(ValueError):
            s.analyze(samples, ROOTS, groups[1:], SEEDS, [])

    def test_missing_or_duplicate_shard_and_multiplicity(self):
        for records in (self.records[:-1], self.records + self.records[:1]):
            with self.assertRaises(ValueError):
                main(records)
        for tests in ((), s.TESTS[:-1], s.TESTS[:-1]+s.TESTS[:1]):
            with self.assertRaises(ValueError):
                main(self.records, tests)
        other = deepcopy(self.records)
        # All row IDs are present but the panel composition no longer matches.
        a, b = other[0]["rows"], other[1]["rows"]
        a[0], b[0] = b[0], a[0]
        with self.assertRaises(ValueError):
            main(other)

    def test_corrupt_rows(self):
        for path, value in ((("latency_ms",), [0.]*113), (("selected",), [570, 570]),
                            (("rows", 0, "seed"), 41), (("rows", 0, "task_edits"), 1),
                            (("rows", 0, "red", "pickup"), False),
                            (("rows", 0, "red", "confirmed"), 108),
                            (("rows", 0, "red", "ticks", "65", "miss"), np.nan)):
            with self.subTest(path=path), self.assertRaises(ValueError):
                samples = deepcopy(self.records)
                row = samples[0]
                for key in path[:-1]:
                    row = row[key]
                row[path[-1]] = value
                main(samples)


if __name__ == "__main__":
    unittest.main()
