"""Synthetic repeated-prefix panels under the frozen 100 + 20 design."""
import json
import unittest

import forkreport100 as f


def _row(name, train, layout):
    pieces = {c: dict(target=True, passed=False, pickup=False, slip=False, first_slip=None,
                      event_interval=None, event_steps=0, event=False, progress_mm=0.)
              for c in ("red", "yellow", "green")}
    return dict(group=name, training=train, seed=layout, task_edits=0, total=7980,
                count=0, home=False, passed=False, event=False, overlap_steps=0,
                same_hand_overlap=False, targets=[True]*3, pieces=pieces,
                red=dict(pickup=False, first_pickup=None, confirmed=None))


def _batch(job, group, seed):
    return dict(job=job, rows=[_row(group, seed, l) for l in f.DEV_ROOTS])


def panel():
    prior = dict(records=[])
    current = dict(records=[], forks={})
    for g in f.MODELS:
        prior["records"].append(_batch(f._continuous(g, 3072), g, 3072))
        current["records"].append(_batch(f._continuous(g, 3073), g, 3073))
    for q, t in f.CUTS:
        for p, s in (f.MODELS, f.MODELS[::-1]):
            job = f._cross(p, s, q, t)
            batch = _batch(job, f"{p}to{s}q{q}", t)
            current["records"].append(batch)
            current["forks"][job] = dict(job=job, control=f._continuous(p, t),
                switch_q=q, color=f.LABELS[q], prefix=p, suffix=s, training=t,
                n=10, state_exact=10, input_exact=10, exact=10,
                rows=[dict(seed=l, end=dict.fromkeys(f.ALL, 0.), peak=dict.fromkeys(f.ALL, 0.),
                           exact=True, state_exact=True, input_exact=True, first_step=None)
                      for l in f.DEV_ROOTS])
    return current, prior


class Publication(unittest.TestCase):
    def setUp(self):
        self.current, self.prior = panel()
        self.cross = f._cross("Full", "C101", 60, 3072)
        self.rows = next(b["rows"] for b in self.current["records"] if b["job"] == self.cross)
        self.report = self.current["forks"][self.cross]

    def summary(self):
        return f.summarize(self.current, self.prior)

    def test_normal_zero_scores_are_kept(self):
        info = self.summary()
        json.dumps(info, allow_nan=False)
        self.assertEqual(info["exact"], 80)
        self.assertEqual([len(s.splitlines()) for s in info["tables"]], [10, 14, 10, 10])
        self.assertEqual(len(info["captions"]), 4)
        for items in info["effects"].values():
            for item in items:
                self.assertEqual(item["all"], item["strict"])
                self.assertEqual(item["all"]["n"], 10)
                self.assertEqual(item["all"]["event"]["net"], 0)

    def test_sign_by_factor_and_strict_subset(self):
        self.rows[0]["pieces"]["green"]["pickup"] = True
        self.rows[1]["pieces"]["green"]["pickup"] = True
        first = self.report["rows"][0]
        first["peak"]["views"] = .01
        first.update(exact=False, first_step=50)
        self.report["exact"] -= 1
        result = self.summary()
        self.assertEqual(result["exact"], 79)
        for axis, sign in (("prefix", -1), ("suffix", 1)):
            item, = [e for e in result["effects"][axis] if e["mixed"] == self.cross]
            self.assertEqual(item["strict"]["n"], 9)
            self.assertEqual(item["strict"]["green"]["net"], sign)
            self.assertEqual(item["all"]["green"]["net"], 2*sign)

    def test_no_strict_matching_not_scored_as_zero(self):
        self.report["exact"] = 0
        for r in self.report["rows"]:
            r.update(exact=False, first_step=140)
            r["peak"]["joints"] = .002
        result = self.summary()
        self.assertIn("无严格配对", result["summary"])
        self.assertIn("0 / —", result["tables"][2])

    def test_new_and_prior_denominators(self):
        self.current["records"].pop()
        with self.assertRaises(ValueError):
            self.summary()
        self.current, self.prior = panel()
        self.prior["records"].append(self.prior["records"][0])
        with self.assertRaises(ValueError):
            self.summary()

    def test_invalid_early_event_and_fake_exact(self):
        self.rows[0]["pieces"]["yellow"]["pickup"] = True
        with self.assertRaises(ValueError):
            self.summary()
        self.rows[0]["pieces"]["yellow"]["pickup"] = False
        self.report["rows"][0]["peak"]["object_mps"] = 1.e-10
        with self.assertRaises(ValueError):
            self.summary()


if __name__ == "__main__":
    unittest.main()
