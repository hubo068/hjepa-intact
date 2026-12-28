"""In-memory tests. No simulator, demonstration data or files are required."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

if __package__:
    from . import protocol60 as p
else:
    import protocol60 as p


PLAN = "42\n17\n"
DATA = ("group,seed,success,slot\n"
        "C,17,1,0\nD,17,1,0\nA,17,0,0\nB,17,1,0\n"
        "D,42,1,1\nB,42,0,1\nC,42,0,1\nA,42,0,1\n")


class InputTests(unittest.TestCase):
    def test_order_and_columns(self):
        self.assertEqual(p.parse_inputs(PLAN, DATA), [(0, 0, 0, 1), (0, 1, 1, 1)])

    def test_invalid_data(self):
        cases = [
            ("", DATA), ("42\n17\n17", DATA), ("42\n017\n17", DATA),
            ("42\n17\n25", DATA), ("42\nunknown", DATA),
            (PLAN, DATA.replace("D,42,1,1\n", "")),
            (PLAN, DATA + "B,42,0,1\n"), (PLAN, DATA + "B,99,1,1\n"),
            (PLAN, DATA.replace("C,17,1", "X,17,1")),
            (PLAN, DATA.replace("C,17,1", "C,17,1.0")),
            (PLAN, DATA.replace("C,17,1", "C,17,2")),
            (PLAN, DATA.replace("C,17,1", "C,17,")),
            (PLAN, DATA.replace("slot", "seed")), (PLAN, DATA.replace("seed", "id")),
            (PLAN, DATA.replace("C,17,1,0", "C,17,1")),
        ]
        for plan, data in cases:
            with self.subTest(plan=plan, data=data):
                with self.assertRaises(ValueError):
                    p.parse_inputs(plan, data)

    def test_cli_rejects_incomplete_or_mixed_arguments(self):
        for args in (["--csv", "e"], ["--seeds", "s"], ["--csv", "e", "--seeds", "s", "--alpha", ".5"]):
            with patch.object(sys, "argv", ["protocol60.py", *args]), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    p.main()
                self.assertEqual(exc.exception.code, 2)

    def test_cli_bom_and_default_bootstrap(self):
        output = io.StringIO()
        with patch.object(sys, "argv", ["protocol60.py", "--csv", "e", "--seeds", "s"]), \
                patch.object(Path, "read_bytes", side_effect=[s.encode("utf-8-sig") for s in (PLAN, DATA)]), \
                redirect_stdout(output):
            p.main()
        result = json.loads(output.getvalue())
        self.assertEqual(result["episodes"], 8)
        self.assertEqual(result["bootstrap"]["draws"], 50_000)
        self.assertEqual(result["successes"], {"A": 0, "B": 1, "C": 1, "D": 2})


class PowerTests(unittest.TestCase):
    def test_planning_examples(self):
        for n, q, expected in ((100, .10, .166722), (400, .10, .808658), (600, .15, .806094)):
            self.assertAlmostEqual(p.power(n, q), expected, places=6)

    def test_tails_and_boundary(self):
        # At alpha=1/32, exactly six identical signs suffice for rejection.
        self.assertEqual(p.power(5, 1., 1., 1/32), 0.)
        self.assertEqual(p.power(6, 1., 1., 1/32), 1.)
        self.assertAlmostEqual(p.power(6, 1., 0., 1/32), 1/32)
        self.assertAlmostEqual(p.power(6, .5, -.5, 1/32), .5**6)
        self.assertEqual(p.power(100, 0., 0.), 0.)
        self.assertEqual(p.power(30, .5, .2), p.power(30, .5, -.2))

    def test_invalid_power(self):
        for args in ((0, .1), (5, 1.1), (4, .1, -.2), (5, .5, 0., 0.), (5, float("nan"))):
            with self.assertRaises(ValueError):
                p.power(*args)


class StatisticsTests(unittest.TestCase):
    def test_exact_and_holm(self):
        self.assertEqual(p.mcnemar(0, 0), 1.)
        self.assertEqual(p.mcnemar(6, 0), .03125)
        self.assertEqual(p.mcnemar(4, 1), .375)
        self.assertEqual(p.holm({"x": .02, "y": .03}), {"x": .04, "y": .04})
        self.assertEqual(p.holm({"x": .3, "y": .02}), {"x": .3, "y": .04})
        r = p.analyze([(0, 0, 0, 1)] * 6 + [(0, 1, 0, 1)], draws=100)
        self.assertEqual(r["primary"]["D-C"]["wins"], 7)
        self.assertEqual(r["primary"]["D-B"]["wins"], 6)
        self.assertEqual(r["primary"]["D-C"]["p_holm"], .03125)
        self.assertTrue(r["primary"]["D-B"]["reject_holm"])

    def test_factorial_signs_and_denominator(self):
        r = p.analyze([(1, 0, 0, 1), (0, 1, 0, 1)], draws=400)
        self.assertEqual({k: v["pp"] for k, v in r["effects"].items()},
                         {"D-C": 100, "D-B": 50, "B-A": 0, "C-A": -50, "D-A": 50,
                          "H_main": 50, "I_main": 0, "interaction": 100})
        self.assertEqual(r["effects"]["interaction"]["ci95_pp"], [0., 200.])
        self.assertEqual(r, p.analyze([(1, 0, 0, 1), (0, 1, 0, 1)], draws=400))

    def test_bootstrap_never_breaks_pairs(self):
        r = p.analyze([(1, 1, 1, 1), (0, 0, 0, 0)] * 4, draws=400)
        self.assertTrue(all(v["ci95_pp"] == [0., 0.] for v in r["effects"].values()))
        self.assertEqual(r["primary"]["D-C"]["both_success"], 4)
        self.assertEqual(r["primary"]["D-B"]["both_failed"], 4)
        self.assertFalse(r["primary"]["D-B"]["reject_holm"])


if __name__ == "__main__":
    unittest.main()
