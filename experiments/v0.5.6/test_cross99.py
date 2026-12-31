"""Local publication-check regressions, with synthetic rows and no simulation."""
from copy import deepcopy
from itertools import product
import json
import unittest

import cross99 as c
from stats96 import analyze, CUBE, MAIN, TESTS
from test_stats96 import episode


def cohort(name, groups, seeds, roots, tests):
    batches = []
    for g, s, j in product(groups, seeds, range(0, len(roots), 10)):
        rows = []
        for i in range(j, j+10):
            row = episode(g, s, 40+i)
            row.update(seed=roots[i], count=3 if row["passed"] else 0,
                       overlap_steps=0, same_hand_overlap=False)
            for color, step in zip(("red", "yellow", "green"), (100, 240, 380)):
                row["pieces"][color] = dict(
                    row["pieces"][color], target=True,
                    event_interval=[step, step+29] if row["event"] else None,
                    progress_mm=20. if row["event"] else 0.,
                    event_steps=30 if row["event"] else 0)
            rows.append(row)
        batches.append(dict(job=f"{name}_{g}_{s}_{j//10}", rows=rows,
                            first=dict.fromkeys(c.FIRST, 0.), use="one", selected=[1140, 0],
                            latency_ms=[7.]*114, actor=0., axes=70))
    reported = analyze(batches, roots, groups, seeds, tests)
    return json.loads(json.dumps(dict(records=batches[::-1], statistics=reported)))


class CrossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = cohort("v056_dev98", CUBE+MAIN[:4], [3072], c.DEV_ROOTS, [])
        cls.main = cohort("v056_pair99", MAIN, [3072, 3073], c.MAIN_ROOTS, TESTS)

    def test_check_matches_frozen_shape_including_normal_failures(self):
        out = c.check(self.dev, self.main)
        self.assertEqual((out["dev"]["episodes"], out["main"]["episodes"]), (120, 280))
        self.assertEqual(out["main"]["event"]["Full"], 39)
        self.assertEqual(out["main"]["pickup"]["DropI"], 40)
        self.assertEqual(out["main"]["pickup"]["NoneAux"], 0)
        self.assertEqual(out["dev"]["tests"], {})
        t = out["main"]["tests"]
        self.assertEqual(len(t), 6)
        # Two of the 40 seed-pair votes cancel exactly on one root.
        self.assertEqual(t["Full-DropF"]["votes"], dict(wins=39, losses=1, ties=0))
        self.assertEqual(t["Full-DropF"]["ties"], 1)
        self.assertEqual(t["Full-DropF"]["p"], 2/2**19)
        self.assertEqual(t["Full-DropF"]["holm"], 4*2/2**19)
        self.assertEqual(t["Full-DropI"]["holm"], 6*2/2**20)

    def test_both_tails_against_literal_flip_enumeration(self):
        for net in ([0]*5, [-2, -1, 1, 2], [1, 2, 2, -1, 0], [-2, -2, -2, 1, 0]):
            tail = sum(abs(sum(x*y for x, y in zip(net, labels))) >= abs(sum(net))
                       for labels in product((-1, 1), repeat=len(net)))
            self.assertEqual(c._exact(net), tail/2**len(net))

    def test_unplanned_or_missing_episodes(self):
        for mutation in ("old", "new", "duplicate", "missing", "training", "slots"):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                main = deepcopy(self.main)
                b = main["records"][0]
                if mutation == "old":
                    b["rows"][0]["seed"] = c.DEV_ROOTS[0]
                elif mutation == "new":
                    b["rows"][0]["seed"] = 105000000
                elif mutation == "duplicate":
                    main["records"][1] = b
                elif mutation == "missing":
                    main["records"].pop()
                elif mutation == "training":
                    b["rows"][0]["training"] = 3072
                else:
                    b["rows"].reverse()
                c.check(self.dev, main)

    def test_start_and_authority(self):
        for field in (*c.FIRST, "initial", "task_edits", "selected"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                dev = deepcopy(self.dev)
                b = dev["records"][0]
                if field in c.FIRST:
                    b["first"][field] = 0.001
                elif field == "selected":
                    b[field] = [1139, 1]
                elif field == "initial":
                    b["rows"][0]["red"]["initial"] += 0.1
                else:
                    b["rows"][0][field] = 1
                c.check(dev, self.main)

    def test_whole_event_requires_transfer_withdrawal_and_separate_evidence(self):
        row = next(r for b in self.main["records"] for r in b["rows"] if r["event"])
        for field in ("progress", "overlap", "withdrawal", "duration"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                r = deepcopy(row)
                if field == "progress":
                    r["pieces"]["red"]["progress_mm"] = 19.99
                elif field == "overlap":
                    r["pieces"]["green"]["event_interval"] = [129, 158]
                elif field == "withdrawal":
                    r["home"] = False
                else:
                    r["pieces"]["red"].update(event_steps=29, event_interval=[100, 128])
                c._score(r)

    def test_pickup_labels_and_denominators(self):
        for cohort_name, field in product(("dev", "main"), ("n", "pickup", "event", "rate", "proof")):
            with self.subTest(cohort=cohort_name, field=field), self.assertRaises(ValueError):
                original = getattr(self, cohort_name)
                d = dict(original, statistics=deepcopy(original["statistics"]))
                stats = d["statistics"]
                if field in ("n", "pickup"):
                    stats["red"]["Full"][field] -= 1
                elif field == "event":
                    stats["counts"]["Full"]["event"] -= 1
                elif field == "rate":
                    stats["groups"]["Full"]["pickup"] = 0.
                else:
                    d["records"] = deepcopy(original["records"])
                    r = next(r for b in d["records"] for r in b["rows"] if r["red"]["pickup"])
                    r["red"]["confirmed"] -= 1
                if cohort_name == "dev":
                    c.check(d, self.main)
                else:
                    c.check(self.dev, d)

    def test_corrupted_comparison(self):
        for field in ("family", "missing", "p", "holm", "wins", "delta", "votes", "changed"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                main = dict(self.main, statistics=deepcopy(self.main["statistics"]))
                tests = main["statistics"]["tests"]
                if field == "family":
                    main["statistics"]["family"] = "descriptive"
                elif field == "missing":
                    del tests["Full-BC"]
                else:
                    tests["Full-BC"][field] = -1
                c.check(self.dev, main)


if __name__ == "__main__":
    unittest.main()
