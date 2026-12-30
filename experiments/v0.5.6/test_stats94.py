"""Synthetic crossed Robot92 panels. Never import Torch, Isaac or checkpoint data."""
import ast
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import unittest

import numpy as np
import stats94 as s


def panel():
    records = []
    for g, j, batch in product(s.ONLINE, range(2), range(2)):
        rows = []
        for i in range(10*batch, 10*(batch+1)):
            hand = i < 7 or (i, j) in ((7, 0), (8, 1))
            event = {"Direct2": True, "Copy2": False, "BC": False,
                     "Split": (i, j) == (7, 1) or i in (8, 9)}.get(g, hand)
            piece = dict(pickup=True, transport=True, event=event, passed=True,
                         empty=False, dip=False, slip=False, separated=False)
            rows.append(dict(group=g, seed=s.LAYOUTS[i], training=s.SEEDS[j],
                             bridge=i < 2, native=i != 15, event=event, passed=True,
                             pieces={c: piece for c in ("red", "yellow", "green")},
                             edits=2, edit_steps=1, edit_fifth=1, task_edits=0, total=7980,
                             strict=True, home=True, near=i == 19, min_mm=89. + i,
                             wrist_gap=4., change_mm=2., change_jaw=.06))
        mode = s.MODE.get(g, "one")
        records.append(dict(job=f"{g}_{batch}_{j}", rows=rows, use=mode,
                            selected=[1140, 0] if mode == "one" else [570, 570],
                            latency_ms=[200.] + [2.]*113, axes=70, actor=.00001))
    return records


class TestStats94(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = panel()
        cls.result = s.analyze(cls.records)

    def test_frozen_protocol(self):
        src = Path(__file__).with_name("robot92.py").read_text(encoding="utf8")
        assignments = {x.targets[0].id: x.value for x in ast.parse(src).body
                       if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Name)}
        for key in ("SEEDS", "MODE", "ONLINE", "TESTS"):
            self.assertEqual(getattr(s, key), ast.literal_eval(assignments[key]))

    def test_event_root_and_episode_counts(self):
        q = self.result
        self.assertEqual((q["layouts"], q["pairs"], q["episodes"]), (20, 40, 480))
        self.assertEqual(q["counts"]["Hand"], dict(bridge=4, event=16, native=38, passed=40))
        self.assertEqual(q["groups"]["Split"]["event"], 5/40)
        self.assertEqual(q["by_training"]["3072"]["counts"]["Split"]["event"], 2)
        self.assertEqual(q["by_layout"][str(s.LAYOUTS[7])]["Hand"], 1)
        r = q["tests"]["Hand-Split"]
        self.assertEqual((r["wins"], r["losses"], r["ties"]), (7, 2, 11))
        self.assertEqual(r["votes"], dict(wins=15, losses=4, ties=21))
        self.assertEqual(r["delta"], 11/40)
        self.assertNotIn(s.LAYOUTS[7], r["changed"])

    def test_two_sided_exact_and_family(self):
        tests = self.result["tests"]
        self.assertEqual(tuple(tests), s.TESTS)
        diff = [2]*7+[-1, -2]
        tail = sum(abs(sum(v*sign for v, sign in zip(diff, signs))) >= 11
                   for signs in product((-1, 1), repeat=len(diff)))
        self.assertEqual(tests["Hand-Split"]["p"], tail/2**len(diff))
        # Both seeds win on all 20 layouts. Treating 40 rows as independent
        # would yield 2 / 2**40 and the wrong multiplicity-adjusted result.
        self.assertEqual(tests["Direct2-Copy2"]["p"], 2/2**20)
        self.assertEqual(tests["Direct2-Copy2"]["holm"], 6*2/2**20)
        self.assertEqual(tests["Hand-BC"]["holm"], 5*2/2**9)
        self.assertEqual(tests["Hand-I00"]["holm"], 1.)

    def test_bootstrap_and_order(self):
        layout_diff = dict(zip(s.LAYOUTS, [2]*7+[0, -1, -2]+[0]*10))
        weights = [layout_diff[i] for i in sorted(layout_diff)]
        sample = np.random.default_rng(650617).choice(weights, size=(20_000, 20))
        ci = np.percentile(sample.sum(1)/40, [2.5, 97.5]).tolist()
        self.assertEqual(self.result["tests"]["Hand-Split"]["ci"], ci)
        self.assertEqual(self.result, json.loads(json.dumps(self.result, allow_nan=False)))
        rev = [dict(r, rows=r["rows"][::-1]) for r in reversed(self.records)]
        self.assertEqual(self.result, s.analyze(rev))

    def test_packets_and_latency(self):
        ops = self.result["ops"]
        self.assertEqual(ops["Direct2"]["selected"], [2280, 2280])
        self.assertEqual(ops["Copy2"]["selected"], [2280, 2280])
        self.assertEqual(ops["Hand"]["selected"], [4560, 0])
        m = ops["Abs"]
        self.assertEqual(m["reference"], "zero")
        self.assertEqual((m["total"], m["edits"], m["near_episodes"]), (319200, 80, 2))
        self.assertEqual(m["latency_ms"]["n"], 456)
        self.assertEqual(m["latency_ms"]["over_packet_period"], 4)
        self.assertEqual(m["latency_ms"]["p95"], 2.)

    def test_exclusions_and_malformed_cells(self):
        for rows in (self.records[1:], self.records+self.records[:1]):
            with self.assertRaises(ValueError):
                s.analyze(rows)
        for key, value in (("seed", 0), ("training", 0), ("group", "Unknown"), ("event", 0),
                           ("passed", False), ("task_edits", 1), ("total", 7979), ("edit_steps", 0)):
            records = deepcopy(self.records)
            records[0]["rows"][0][key] = value
            with self.assertRaises(ValueError):
                s.analyze(records)
        for key, value in (("use", "copy"), ("selected", [570, 570]), ("latency_ms", [np.nan]*114)):
            records = deepcopy(self.records)
            records[0][key] = value
            with self.assertRaises(ValueError):
                s.analyze(records)

    def test_no_success_is_a_result(self):
        rows = deepcopy(self.records)
        for r in rows:
            for v in r["rows"]:
                v.update(native=False, bridge=False, passed=False, event=False, strict=False)
        q = s.analyze(rows)
        self.assertEqual(q["episodes"], 480)
        self.assertTrue(all(t["holm"] == 1. and t["ci"] == [0., 0.] for t in q["tests"].values()))


if __name__ == "__main__":
    unittest.main()
