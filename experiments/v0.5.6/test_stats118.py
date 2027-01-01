"""Offline fixtures for paired action and safety tests. No model or Isaac imports."""
from copy import deepcopy
from itertools import product
import json
import unittest

import numpy as np

import stats118 as s
from test_stats104 import panel


def sample(dev=False, n=20, interaction=False):
    groups, n, tests = (s.DEVGROUPS, 10, s.DEVTESTS) if dev else (s.MAIN, n, s.TESTS)
    records = panel(groups, n, s.SEEDS)
    for batch in records:
        batch["reference_coefficient"] = s.REFERENCE[batch["rows"][0]["group"]]
        for r in batch["rows"]:
            g, i, t = r["group"], r["seed"], r["training"]
            # The fourth root has opposing seed differences that cancel.
            ok = g == "Small" if dev else (
                (g == "I11" and (i in (0, 4) or i in (1, 3) and t == 3072))
                or (g == "I00" and i in (2, 3) and t == 3073))
            if interaction:
                # Includes net interaction votes of magnitude four per root.
                ok = (i < n-1) == (g in ("I00", "I11"))
            # A long near incident counts as one episode, not one per timestep.
            near = 54 if g == ("Robust" if dev else "R12") else int(g == "Clock" and i < 5 and t == 3072)
            r.update(passed=ok, event=ok, count=3 if ok else 0, overlap_steps=0,
                     same_hand_overlap=False, near=near, min_mm=104.99 if near else 105.)
            for c, piece in enumerate(r["pieces"].values()):
                start = 101+140*c
                piece.update(passed=ok, event=ok, evidence=False, bridge=False,
                             event_interval=[start, start+29] if ok else None,
                             event_steps=30 if ok else 0, progress_mm=20. if ok else 0.)
    return records, (list(range(n)), groups, s.SEEDS, tests)


class LayoutTests(unittest.TestCase):
    def test_development(self):
        records, args = sample(True)
        z = s.analyze(records, *args)
        self.assertEqual(z["family"], "exploratory_holm_6")
        self.assertEqual((z["episodes"], z["pairs"], z["layouts"]), (200, 20, 10))
        self.assertEqual(z["interaction"], {})
        for name in ("Small-Robust", "Zero-Small"):
            self.assertEqual(z["tests"][name]["p"], 2**-9)
            self.assertEqual(z["tests"][name]["holm"], 6*2**-9)
        self.assertEqual(z["near_tests"]["Small-Robust"]["holm"], 3*2**-9)
        self.assertNotIn("p", z["pickup_tests"]["Small-Robust"])
        self.assertEqual(z, json.loads(json.dumps(z, allow_nan=False)))
        self.assertEqual(s.verify(records, z, *args)["counts"], z["counts"])

    def test_interaction_descriptive(self):
        records, args = sample(interaction=True)
        z = s.analyze(records, *args)
        joint = z["interaction"]["event"]
        self.assertEqual(joint["delta"], 1.8)
        self.assertNotIn("p", joint)
        self.assertNotIn("holm", joint)
        self.assertEqual(joint["votes"], dict(wins=38, losses=2, ties=0))
        self.assertEqual((joint["wins"], joint["losses"]), (19, 1))
        self.assertEqual(joint["ci"], s.verify(records, z, *args)["interaction"]["event"]["ci"])
        joint["delta"] = 1.9
        with self.assertRaises(ValueError):
            s.verify(records, z, *args)

    def test_main_root_signs(self):
        records, args = sample()
        z = s.analyze(records, *args)
        self.assertEqual(z["family"], "primary_holm_12")
        self.assertEqual((z["episodes"], z["pairs"], z["layouts"]), (640, 40, 20))
        self.assertEqual([z["ops"][g]["reference_fraction"] for g in s.MAIN],
                         [.25, .25] + [.125]*6 + [.0625, 0., 0.] + [.125]*5)
        d = z["tests"]["I11-I00"]
        self.assertEqual(d["votes"], dict(wins=6, losses=2, ties=32))
        self.assertEqual((d["wins"], d["losses"], d["ties"]), (3, 1, 16))
        self.assertEqual(d["changed"], [0, 1, 2, 4])
        self.assertEqual(d["delta"], .1)
        self.assertEqual(d["p"], sum(abs(a*2+b-c+e*2) >= 4
                     for a, b, c, e in product((-1, 1), repeat=4))/16)
        diffs = np.array([1., .5, -.5, 0., 1.]+[0.]*15)
        boot = np.random.default_rng(650617).choice(diffs, (20000, 20))
        np.testing.assert_allclose(d["ci"], np.quantile(boot.mean(1), [.025, .975]))
        self.assertEqual(s.verify(records, z, *args)["counts"], z["counts"])
        self.assertEqual(z, s.analyze(records[::-1], *args))

    def test_near_direction_and_independent_holm(self):
        for n in (10, 20, 30):
            records, args = sample(n=n)
            z = s.analyze(records, *args)
            self.assertEqual(set(z["near_tests"]), set(s.NEARTESTS))
            self.assertEqual(z["episodes"], 32*n)
            d = z["near_tests"]["Robust-R12"]
            self.assertEqual(d["votes"], dict(wins=n*2, losses=0, ties=0))
            self.assertEqual((d["wins"], d["losses"], d["ties"]), (n, 0, 0))
            self.assertEqual(d["delta"], -1.)
            self.assertEqual(d["ci"], [-1., -1.])
            self.assertEqual((d["p"], d["holm"]), (2**(1-n), 4*2**(1-n)))
            self.assertEqual(z["ops"]["R12"]["near_episodes"], 2*n)
            self.assertEqual(z["groups"]["Clock"]["near"], 5/(2*n))
            self.assertEqual(z["counts"]["Robust"]["near"], 0)
            d = z["near_tests"]["Clock-Zero"]
            self.assertEqual(d["votes"], dict(wins=0, losses=5, ties=2*n-5))
            self.assertEqual((d["delta"], d["p"], d["holm"]), (5/(2*n), 2**-4, 3*2**-4))
            self.assertEqual(z["near_tests"]["Small-Robust"]["p"], 1.)
            self.assertEqual(z["by_training"]["3072"]["near"]["Clock-Zero"]["losses"], 5)
            self.assertEqual(s.verify(records, z, *args)["counts"], z["counts"])

    def test_invalid_near(self):
        records, args = sample()
        for n, gap in ((0, 104.99), (1, 105.), (591, 15.2), (-1, 34.), (1.5, 100.)):
            records[0]["rows"][0].update(near=n, min_mm=gap)
            with self.subTest(n=n, gap=gap), self.assertRaises(ValueError):
                s.analyze(records, *args)

    def test_bad_panels(self):
        records, args = sample()
        for batch in (records[:-1], records+records[:1]):
            with self.assertRaises(ValueError):
                s.analyze(batch, *args)
        for tests in (s.TESTS[:-1], s.DEVTESTS, s.TESTS[:3]+s.TESTS[:1]):
            with self.assertRaises(ValueError):
                s.analyze(records, *args[:3], tests)
        with self.assertRaises(ValueError):
            s.analyze(records, args[0], args[1], [3072, 3074], args[3])
        records[0]["reference_coefficient"] = .125
        with self.assertRaises(ValueError):
            s.analyze(records, *args)
        records[0]["reference_coefficient"] = .25
        records[0]["rows"][0]["task_edits"] = 1
        with self.assertRaises(ValueError):
            s.analyze(records, *args)

    def test_independent_rejection(self):
        records, args = sample()
        z = s.analyze(records, *args)
        for block, name in (("tests", "I11-I00"), ("near_tests", "Robust-R12")):
            for field, wrong in (("holm", -1), ("p", .01), ("wins", 42), ("ci", [1., 1.])):
                broken = deepcopy(z)
                broken[block][name][field] = wrong
                with self.subTest(block=block, field=field), self.assertRaises(ValueError):
                    s.verify(records, broken, *args)
        broken = deepcopy(z)
        broken["ops"]["R12"]["near_episodes"] = 54
        with self.assertRaises(ValueError):
            s.verify(records, broken, *args)
        broken = deepcopy(z)
        del broken["near_tests"]["Clock-Zero"]
        with self.assertRaises(ValueError):
            s.verify(records, broken, *args)
        failed = next(r for b in records for r in b["rows"] if r["event"])
        failed["pieces"]["green"]["progress_mm"] = 19.99
        with self.assertRaises(ValueError):
            s.verify(records, z, *args)
