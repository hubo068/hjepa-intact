"""Synthetic, independent panels for the seven paired tests and 2 x 2 x 2 losses."""
from copy import deepcopy
from itertools import product
import json
import unittest

import numpy as np

import stats104 as s


def panel(groups, n, seeds, cube=False, mixed=False):
    def example(g, root, t):
        if cube:
            a = int(g in ("Full", "Swing", "NoAxis", "NoShape"))
            b = int(g in ("Full", "Axis", "NoSwing", "NoShape"))
            c = int(g in ("Full", "Shape", "NoSwing", "NoAxis"))
            event, pickup = bool(a and root < 5), bool(a or b)
            miss = 100. + (1-a)*root + b*20 + c
        else:
            event = g == "Stable"
            if mixed:
                i = t - 3072
                event = (g == "Stable" and (root == 0 or root == 1 and i < 2 or
                                            root == 3 and i == 0) or
                         g == "StableNoF" and (root == 2 and i == 0 or root == 3 and i == 2))
            pickup, miss = event, 20.
        piece = dict(target=True, pickup=pickup, passed=event, event=event,
                     transport=event, empty=not pickup, slip=False, separated=False, dip=False)
        close = 4. if pickup else None
        red = dict(pickup=pickup, target=True, initial=float(root), crossing=84 if pickup else None,
                   first_pickup=96 if pickup else None, confirmed=110 if pickup else None,
                   offset=close, miss=close, guard=close, track=close, vertical=close, stale=close,
                   ticks={k: dict(miss=miss, dz=-.4) for k in ("35","50","65","75","85")})
        return dict(seed=root, training=t, group=g, event=event, bridge=event, passed=event,
                    native=event, strict=event, home=True, near=False, min_mm=126., wrist_gap=.5,
                    change_mm=6., change_jaw=.08, total=7980, edits=1, edit_steps=1, edit_fifth=0,
                    task_edits=0, red=red, targets=[True]*3,
                    pieces={k: dict(piece) for k in ("red","yellow","green")})

    return [dict(job=f"job_{g}_{t}_{start}", rows=[example(g, l, t) for l in range(start, start+10)],
                 first={k: 0. for k in s.FIRST}, source={"restore.json":"1"*64}, actor=0.,
                 use="one", selected=[1140,0], axes=70, latency_ms=[117.]*114)
            for g, t, start in product(groups, seeds, range(0,n,10))]


def main(records):
    return s.analyze(records, range(30), s.MAIN, s.SEEDS, s.TESTS)


def dev(groups):
    return dict(records=panel(groups, 10, [3072], cube=True), statistics=dict(seeds=list(range(10))))


class Statistics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = panel(s.MAIN, 30, s.SEEDS)
        cls.current = dev(s.DEVGROUPS)
        cls.prior = dev(s.OLD_CUBE+s.OLD_MAIN[:4])

    def test_complete_pairing_and_multiplicity(self):
        d = main(self.records)
        self.assertEqual(d, json.loads(json.dumps(d, allow_nan=False)))
        self.assertEqual((d["episodes"],d["pairs"],d["layouts"]), (720,90,30))
        self.assertEqual(d["family"], "primary_holm_7")
        self.assertEqual(len(d["tests"]), 7)
        for name, r in d["tests"].items():
            self.assertEqual((r["wins"],r["votes"]["wins"]), (30,90))
            self.assertEqual(r["p"], 2**-29)
            self.assertEqual(r["holm"], 7*2**-29)
            self.assertNotIn("p", d["pickup_tests"][name])
        self.assertEqual(d["interaction"]["event"]["ci"], [1.,1.])
        self.assertNotIn("p", d["interaction"]["event"])
        self.assertEqual(d["counts"]["Stable"]["green_pickup"], 90)
        self.assertEqual(d["by_training"]["3074"]["counts"]["Stable"]["yellow_target"], 30)
        self.assertEqual(d["ops"]["BC"]["latency_ms"]["n"], 1026)

    def test_mixed_sign_flips_are_clustered_by_root(self):
        d = main(panel(s.MAIN, 30, s.SEEDS, mixed=True))
        v = d["tests"]["Stable-StableNoF"]
        diffs = (3, 2, -1)
        p = sum(abs(sum(a*b for a,b in zip(signs,diffs))) >= abs(sum(diffs))
                for signs in product((-1,1),repeat=3))/8
        self.assertEqual(v["p"], p)
        self.assertEqual(v["delta"], 4/90)
        self.assertEqual((v["wins"], v["losses"], v["ties"]), (2,1,27))
        self.assertEqual(v["votes"], dict(wins=6, losses=2, ties=82))

    def test_loss_contrasts_and_development(self):
        d = s.analyze(self.current["records"], range(10), s.DEVGROUPS, [3072], [])
        self.assertEqual((d["episodes"],d["pairs"],d["tests"],d["interaction"]), (80,10,{},{}))
        cube = s.loss_cube(self.current, self.prior)
        self.assertEqual(cube, json.loads(json.dumps(cube, allow_nan=False)))
        self.assertEqual((cube["prior_episodes"],cube["current_episodes"]), (20,60))
        f = cube["factors"]
        self.assertEqual(f["swing"]["event"]["delta"], .5)
        self.assertEqual(f["axis"]["event"]["delta"], 0.)
        self.assertEqual(f["shape"]["miss65"]["delta"], 1.)
        self.assertEqual(f["axis"]["miss65"]["delta"], 20.)
        self.assertEqual(f["swing"]["pickup"]["conditional"]["Full-NoSwing"], 0.)
        self.assertEqual((f["swing"]["event"]["pairs"],f["swing"]["event"]["roots"]), (40,10))
        draws = np.random.default_rng(650617).integers(10,size=(20000,10))
        expected = np.quantile((draws<5).mean(1), [.025,.975])
        np.testing.assert_array_equal(f["swing"]["event"]["ci"], expected)
        self.assertNotIn("p", f["swing"]["event"])

    def test_prefix_and_assignment_guards(self):
        for field in ("initial", "order", "views", "sha"):
            prior = deepcopy(self.prior)
            for b in prior["records"]:
                if field == "initial":
                    b["rows"][0]["red"]["initial"] += .1
                elif field == "order":
                    b["rows"].reverse()
                elif field == "views":
                    b["first"]["views"] = 1.
                else:
                    b["source"]["restore.json"] = "0"*64
            with self.subTest(field=field), self.assertRaises(ValueError):
                s.loss_cube(self.current, prior)
        for xs in (self.records[:-1], self.records+self.records[:1]):
            with self.assertRaises(ValueError):
                main(xs)
        for subset in (s.TESTS[:-1], (), s.TESTS+s.TESTS[:1]):
            with self.assertRaises(ValueError):
                s.analyze(self.records, range(30), s.MAIN, s.SEEDS, subset)
        with self.assertRaises(ValueError):
            s.analyze(self.records, range(30), s.MAIN, (3072,3073,3075), s.TESTS)
