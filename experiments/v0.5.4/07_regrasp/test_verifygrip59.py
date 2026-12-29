"""CPU-only checks. Run from the project root with python -B src/test_verifygrip59.py.
Optional --history checks the old v53d development cache, never a test file.
"""
import json
from pathlib import Path
from collections import Counter
import sys
import unittest
import numpy as np
import cv2
from verifygrip59 import Grip59, _measure


COLORS = ((140, 32, 36), (160, 150, 50), (80, 145, 25))


def inputs(a, c, z_mm=60., mode="held", jaw=1.9):
    z = -.220 + z_mm * .001
    state = np.tile([.08, -.25, .05, 0., 1., 0., 4.5], 2)
    state[7*a:7*a+7] = [.09, -.25, z+.154, 0., np.pi/2, 0., jaw]
    front = np.full((360, 640, 3), 114, dtype=np.uint8)
    wrist = np.full((60, 80, 3), 112, dtype=np.uint8)
    other = wrist.copy()
    other[45:, 30:50] = COLORS[c]
    if mode != "occluded":
        x, y, h = .09+.23765, -.25+.25918, z-.287
        f = 686.209386 / (.57357379*x - .8191539*h)
        i = round((360-f*(.8191539*x+.57357379*h)) / 2)
        j = round((640-f*y) / 2)
        if mode in ("away", "blank", "conflict"):
            j += 62
        front[i-14:i+15, j-14:j+15] = COLORS[c]
        if mode in ("held", "conflict"):
            wrist[45:, 30:50] = COLORS[c]
        if mode == "blank":
            wrist.fill(0)
    return state, [front, wrist, other] if a == 0 else [front, other, wrist]


class Signals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def series(self, a, c, plan):
        observer = Grip59(a, c)
        rows = []
        for u in range(33):
            args = inputs(a, c, *plan(u))
            result = observer.step(u, *args)
            json.dumps(result, allow_nan=False)
            self.assertEqual(result["recover"], result["label"] in ("slip", "empty"))
            rows.append(result)
        self.assertFalse(any(r["recover"] for r in rows[:18]))
        return rows

    def test_held_then_dip_then_lift(self):
        for a, c in [(1, 0), (0, 1), (1, 2)]:
            with self.subTest(arm=a, color=c):
                series = self.series(a, c, lambda u: (10. if 21 <= u < 26 else 60., "held"))
                self.assertEqual(series[18]["label"], "held")
                self.assertEqual(series[23]["label"], "dip")
                self.assertEqual(series[30]["label"], "held")
                self.assertFalse(any(x["recover"] for x in series))

    def test_empty_no_prior_retention(self):
        for a, c in [(1, 0), (0, 1), (1, 2)]:
            rows = self.series(a, c, lambda u: (60., "away"))
            self.assertEqual(rows[23]["label"], "empty")
            self.assertFalse(rows[23]["evidence"]["prior_high"])
            self.assertTrue(rows[23]["recover"])

    def test_slip_requires_repeated_evidence(self):
        rows = self.series(1, 2, lambda u: (60., "held" if u < 24 else "away"))
        self.assertEqual(rows[23]["label"], "held")
        self.assertFalse(rows[24]["recover"])
        self.assertEqual(rows[25]["label"], "slip")
        self.assertTrue(rows[25]["recover"])

    def test_ambiguity_abstains(self):
        for mode in ("occluded", "blank", "conflict"):
            rows = self.series(0, 1, lambda u: (60., "held" if u < 22 else mode))
            self.assertEqual(rows[23]["label"], "unknown")
            self.assertFalse(any(r["recover"] for r in rows))
        rows = self.series(1, 0, lambda u: (60., "held" if u != 25 else "away"))
        self.assertFalse(any(r["recover"] for r in rows))

    def test_open_jaw_and_initial_low_are_not_holds(self):
        self.assertEqual(self.series(1, 0, lambda u: (55., "held", 4.5))[22]["label"], "unknown")
        self.assertEqual(self.series(1, 0, lambda u: (8., "held"))[22]["label"], "unknown")

    def test_order_and_attempt_isolation(self):
        args = inputs(1, 0)
        obs = Grip59(1, 0)
        with self.assertRaises(ValueError):
            obs.step(1, *args)
        obs.step(0, *args)
        with self.assertRaises(ValueError):
            obs.step(0, *args)
        self.assertEqual(Grip59(1, 0).step(0, *args)["label"], "unknown")
        with self.assertRaises(ValueError):
            Grip59(1, 2).step(0, np.full(14, np.nan), args[1])

    def test_matches_old_observable_channels(self):
        import verifier55 as old
        from scene_isaac04 import detect
        for c in (0, 2):
            state, views = inputs(1, c)
            frame = old.frame(state, detect(views[0]), views[0], views[2], c)
            expect = frame[[0, 1, 6, 7, 14, 17, 22, 25]]
            np.testing.assert_allclose(_measure(23, 1, c, state, views)[:8], expect, atol=1e-6)


def history():
    """Channel replay, not exact live RGB replay. Compare against historical
    final status, which is one packet later than our last observation. Do
    not use that packet for inference. Blackout flags were not archived.
    """
    rows = [json.loads(line) for line in Path("cache/v53d/dev.jsonl").open()]
    require = {r["split"] for r in rows}
    if require != {"train", "val"}:
        raise ValueError("Unexpected development split")
    for split in ("train", "val"):
        matrix, triggered, first_u = Counter(), Counter(), Counter()
        for r in rows:
            if r["split"] != split:
                continue
            attempt = r["first"]
            observer = Grip59(1, r["color"])
            events = []
            # Bring A=10 onto the 7-packet approach clock by dropping its
            # earliest 3 approach frames. The observer only uses u>=14.
            frames = attempt["frames"][r["A"] - 7:][:33]
            if len(frames) != 33:
                raise ValueError("Missing historical observations")
            for u, f in enumerate(frames):
                values = [float(f[k]) for k in (0, 1, 6, 7, 14, 17, 22, 25)]
                out = observer._update(u, *values, True)
                if out["recover"]:
                    events.append(u)
            truth = attempt["truth"]
            matrix[truth, out["label"]] += 1
            if events:
                triggered[truth] += 1
                first_u[events[0]] += 1
        print(split, "last observation", matrix)
        print(split, "any recovery request", triggered, "first u", first_u)


if __name__ == "__main__":
    if sys.argv[1:] == ["--history"]:
        history()
    else:
        unittest.main(verbosity=2)
