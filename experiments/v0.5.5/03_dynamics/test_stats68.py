"""Synthetic tests for the preregistered paired screen, without Isaac or raw data."""
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import numpy as np

import pairs65
import stats68 as S


def panel(rule):
    return [dict(group=g, seed=81000000+i, training=t, bridge=bool(rule(g, i, j)),
                 event=False, passed=True, native=True)
            for g, i, (j, t) in product(S.GROUPS, range(40), enumerate(S.TRAINING))]


class ScreenChecks(unittest.TestCase):
    def test_exact_test_retains_magnitudes_and_ties(self):
        for counts in ([], [0]*40, [1, 2, -4, 3, 0, 4], [1, -1, 1, -2, 3], [4]*40):
            x = np.asarray(counts, dtype=np.int64)
            if counts == [4]*40:
                p = 2/2**40
            else:
                nz = x[x != 0]
                p = np.mean([abs(np.dot(nz, flip)) >= abs(nz.sum())
                             for flip in product((-1, 1), repeat=len(nz))])
            self.assertEqual(S._exact_p(x), p)
            self.assertEqual(S._exact_p(-x), p)
        with self.assertRaises(ValueError):
            S._exact_p([.5])

    def test_comparison_with_previous_statistical_protocol(self):
        data = panel(lambda g,i,j: i < 9 and (j+i) % 4 < S.GROUPS.index(g))
        old = pairs65.analyze([dict(r, strict=True, home=True) for r in data], S.CONTRASTS)
        result = S.analyze68(reversed(data), planned=reversed(old["seeds"]))
        self.assertEqual(result["tests"], old["tests"])
        for m in ("event", "passed", "native"):
            self.assertEqual(result["descriptive"][m], old["descriptive"][m])
            self.assertNotIn("p", result["descriptive"][m]["Split-BC"])
        self.assertEqual(result["bootstrap"], old["bootstrap"])
        self.assertEqual(result["keys"], old["keys"])
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))

    def test_balanced_panel_comparison_and_interaction(self):
        data = panel(lambda g,i,j: g=="Split" or (g=="Blind" and i<5))
        s = S.analyze68(data)
        self.assertEqual(s["layouts"], 40)
        self.assertEqual(s["pairs"], 160)
        self.assertEqual(s["counts"]["Split"]["bridge"], 160)
        self.assertEqual(s["by_layout"]["81000006"]["Blind"], 0)
        self.assertEqual(s["by_training"]["682"]["counts"]["Blind"]["bridge"], 5)
        self.assertEqual(s["by_training"]["683"]["bridge"]["Split-Blind"]["wins"], 35)
        self.assertEqual(s["tests"]["Split-BC"]["ci"], [1., 1.])
        self.assertEqual(s["tests"]["Split-BC"]["p"], 2/2**40)
        self.assertEqual(s["tests"]["Split-BC"]["holm"], 8*2/2**40)
        self.assertEqual(s["tests"]["Split-Blind"]["holm"], 4*2/2**35)
        self.assertEqual(s["tests"]["Split-Blind"]["method"], "exact")
        self.assertEqual(s["interaction"]["delta"], 1.)
        self.assertEqual(s["interaction"]["ci"], [1.,1.])
        self.assertNotIn("p", s["interaction"])

    def test_layout_mean_can_tie_with_nonzero_votes(self):
        data = panel(lambda g,i,j: (g=="Split" and j==0) or (g=="BC" and j==3))
        s = S.analyze68(data)
        comp = s["tests"]["Split-BC"]
        self.assertEqual(comp["ties"], 40)
        self.assertEqual(comp["votes"], dict(wins=40,losses=40,ties=80))
        self.assertEqual(comp["p"], 1.)
        self.assertEqual(comp["ci"], [0.,0.])
        self.assertEqual(s["interaction"]["delta"], .25)
        self.assertEqual(s["by_training"]["684"]["interaction"], 0.)

    def test_invalid_panel(self):
        data = panel(lambda *args: False)
        for invalid in (data[:-1], data+[data[0]], [r for r in data if r["training"] != 682],
                        [r for r in data if r["group"] != "Fwd"],
                        [r for r in data if r["seed"] != 81000000]):
            with self.assertRaises(ValueError):
                S.analyze68(invalid)
        for change in (dict(group="I11"), dict(seed=-1), dict(training=680),
                       dict(event="no"), dict(bridge=0), dict(passed=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                S.analyze68([dict(data[0], **change)] + data[1:])
        with self.assertRaises(ValueError):
            S.analyze68(data, planned=list(range(40)))

    def test_svg_contains_all_cells_and_contrasts(self):
        data = panel(lambda g,i,j: g=="Split")
        s = S.analyze68(data)
        with TemporaryDirectory() as d:
            S.render68(s, d)
            def labels(name):
                tree = ElementTree.parse(Path(d)/f"V055_dynamics_{name}.svg")
                return [e.text for e in tree.iter("{http://www.w3.org/2000/svg}text")]
            grid = labels("layouts")
            self.assertEqual([int(v) for v in grid if v in ("0","4")].count(4), 40)
            self.assertEqual(grid.count("0"), 200)
            for seed in s["seeds"]:
                self.assertEqual(grid.count(str(seed)), 1)
            effects = labels("pairs")
            self.assertIn("<0.001", effects)
            for g,ref in S.CONTRASTS:
                self.assertIn(f"{g} − {ref}", effects)


if __name__ == "__main__":
    unittest.main()
