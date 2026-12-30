"""Synthetic checks for layout-paired confirmation. No simulator or files."""
from copy import deepcopy
from itertools import product
import json
from statistics import variance
import unittest

import numpy as np

import stats82 as s


LAYOUTS = [100+i for i in range(8)]
SEEDS = list(range(721, 726))
GROUPS = ["BC", "Fwd", "I00", "Other"]
TESTS = ["Fwd-I00", "Fwd-BC"]


def panel():
    # Fwd-I00 net counts are [5, 4, -1, 0, 0, 0, 0, 0].
    # The fourth layout ties with a gain and a loss on different repeats.
    rows = []
    for i, j, g in product(range(8), range(5), GROUPS):
        bridge = {"Fwd": i == 0 or (i == 1 and j < 4) or (i == 3 and j == 3),
                  "I00": i in (2, 3) and j == 2,
                  "BC": False, "Other": True}[g]
        event = g == "I00" or (g == "BC" and i < 6)
        rows.append(dict(seed=LAYOUTS[i], training=SEEDS[j], group=g,
                         bridge=bridge, event=event, passed=True, native=i > 0))
    return rows


def analyze(rows):
    return s.analyze82(rows, LAYOUTS, SEEDS, GROUPS, TESTS)


class TestStats82(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = panel()
        cls.q = analyze(cls.rows)

    def test_layout_pairing(self):
        r = self.q["tests"]["Fwd-I00"]
        self.assertEqual(self.q["layouts"], 8)
        self.assertEqual(self.q["pairs"], 40)
        self.assertEqual(self.q["counts"]["Fwd"]["bridge"], 10)
        self.assertEqual(self.q["groups"]["Other"]["bridge"], 1.)
        self.assertEqual(r["delta"], 8/40)
        self.assertAlmostEqual(r["variance"], variance([1, .8, -.2, 0, 0, 0, 0, 0]))
        self.assertEqual(r["changed"], [100, 101, 102])
        self.assertEqual((r["wins"], r["losses"], r["ties"]), (2, 1, 5))
        self.assertEqual(r["votes"], dict(wins=10, losses=2, ties=28))
        self.assertEqual(self.q["by_layout"]["103"]["I00"], 1)
        self.assertEqual(self.q["by_training"]["723"]["bridge"]["Fwd-I00"]["losses"], 2)

    def test_exact_and_holm(self):
        for net in ([5, 4, -1, 0], [0, 0], [-5, 3, 2], [2, 3, 1, -5, 4], [-2]):
            signs = list(product((-1, 1), repeat=len(net)))
            extreme = sum(abs(sum(x*y for x, y in zip(net, flip))) >= abs(sum(net))
                          for flip in signs)
            self.assertEqual(s._exact(np.array(net)), extreme/len(signs))
        self.assertEqual(s._exact([5]*260), 2/2**260)
        main = self.q["tests"]
        self.assertEqual(list(main), TESTS)
        self.assertEqual(main["Fwd-BC"]["p"], .25)
        self.assertEqual(main["Fwd-BC"]["holm"], .5)
        self.assertEqual(main["Fwd-I00"]["p"], .5)
        self.assertEqual(main["Fwd-I00"]["holm"], .5)

    def test_secondary_event_family(self):
        secondary = self.q["descriptive"]
        self.assertEqual(secondary["event"]["Fwd-I00"]["delta"], -1.)
        self.assertEqual(secondary["event"]["Fwd-I00"]["p"], 2/2**8)
        self.assertEqual(secondary["event"]["Fwd-I00"]["holm"], 4/2**8)
        self.assertEqual(secondary["event"]["Fwd-BC"]["holm"], 2/2**6)
        self.assertNotIn("p", secondary["passed"]["Fwd-I00"])
        self.assertNotIn("p", secondary["native"]["Fwd-BC"])
        self.assertEqual(self.q["tests"]["Fwd-I00"]["holm"], .5)

    def test_bootstrap_and_replay(self):
        self.assertEqual(self.q["bootstrap"], dict(seed=650617, draws=20000, level=.95, unit="layout"))
        net = np.array([5, 4, -1, 0, 0, 0, 0, 0])
        samples = np.random.default_rng(650617).choice(net, size=(20_000, 8))
        expected = np.percentile(samples.sum(1)/40, [2.5, 97.5]).tolist()
        self.assertEqual(self.q["tests"]["Fwd-I00"]["ci"], expected)
        again = s.analyze82(reversed(self.rows), LAYOUTS[::-1], SEEDS[::-1], GROUPS, TESTS)
        self.assertEqual(self.q, again)
        self.assertEqual(self.q, json.loads(json.dumps(self.q, allow_nan=False)))

    def test_all_failures_preserved(self):
        rows = [dict(r, bridge=False, passed=False, event=False, native=False) for r in self.rows]
        q = analyze(rows)
        self.assertEqual(q["pairs"], 40)
        self.assertEqual(q["tests"]["Fwd-BC"]["holm"], 1.)
        self.assertEqual(q["tests"]["Fwd-BC"]["ci"], [0., 0.])
        with self.assertRaises(ValueError):
            s.plan82(q)

    def test_malformed_grid(self):
        for rows in [self.rows[:-1], self.rows + self.rows[:1], self.rows[20:]]:
            with self.assertRaises(ValueError):
                analyze(rows)
        for k, value in (("group", "extra"), ("seed", 100.), ("training", 720),
                         ("native", 1), ("event", None), ("passed", False)):
            rows = deepcopy(self.rows)
            target = next(x for x in rows if x["bridge"])
            target[k] = value
            with self.assertRaises(ValueError):
                analyze(rows)
        for i, replacement in enumerate((LAYOUTS*2, SEEDS+[True], GROUPS[:-1], ["Fwd-BC"])):
            args = [LAYOUTS, SEEDS, GROUPS, TESTS]
            args[i] = replacement
            with self.assertRaises(ValueError):
                s.analyze82(self.rows, *args)

    def test_power_planning(self):
        summary = dict(training=SEEDS, tests={"Fwd-I00": {"variance": .06675918367346939},
                                              "Fwd-BC": {"variance": .05755102040816327}})
        sizes = s.plan82(summary)
        self.assertEqual(sizes["0.05"], dict(required={"Fwd-I00": 254, "Fwd-BC": 219},
                           layouts=260, episodes=3900, four_gpu_minutes=490, gpu_hours=32.5))
        self.assertEqual(sizes["0.10"], dict(required={"Fwd-I00": 64, "Fwd-BC": 55},
                           layouts=70, episodes=1050, four_gpu_minutes=135, gpu_hours=8.75))


if __name__ == "__main__":
    unittest.main()
