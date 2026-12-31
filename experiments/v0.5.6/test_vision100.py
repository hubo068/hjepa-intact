"""Pure observer tests. These fixtures carry no simulated task scores."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import vision100 as v


def _frame(seen=True, u=.08):
    # The synthetic camera below has an identity backprojection.
    x = np.zeros((3, 2, 3), np.float32)
    x[:, 1] = [.22, -.1, .9]
    if seen:
        x[:, 0] = [u, -.1, .9]
    return x


@contextmanager
def _fake():
    def signal(q):
        ids, skills = np.zeros(2, int), np.zeros(2, int)
        for c, t in enumerate(v.START):
            if 0 <= q-t < 54:
                a = int(c != 1)
                ids[a], skills[a] = 1+54*c+(q-t), 1
        return ids, skills

    class Native:
        def __init__(self):
            self.history = []
            self.papers = [None]*3
            self.targets = [False]*3
            self.pick = [None]*3

        def step(self, q, image):
            frame = image if any(0 <= t-q < 4 for t in v.START) else None
            self.history.append(frame)
            if q == 4:
                self.papers = [np.array([.22, -.1])]*3
            if q in v.START:
                c = v.START.index(q)
                if frame[c, 0, 2] >= .45:
                    self.targets[c] = True
                    self.pick[c] = frame[c, 0, :2]
            ids, skills = signal(q)
            goal = np.zeros((2, 4))
            for a, token in enumerate(ids):
                if token:
                    c = (token-1)//54
                    if self.targets[c]:
                        goal[a] = np.r_[self.pick[c], self.papers[c]]
                    else:
                        ids[a] = skills[a] = 0
            return ids, skills, goal

    sensor = SimpleNamespace(Vision=Native, SPAN=54, signal=signal, START=v.START,
                             detect=lambda f: f, backproject=lambda uv, z: uv.astype(float))
    closed = SimpleNamespace(Vision=Native)
    with patch.dict(sys.modules, {"sensor65": sensor, "closed65": closed}):
        yield closed


class Memory(unittest.TestCase):
    def test_guardrails(self):
        track = {q: (np.array([.1, -.25]), .9) for q in range(26, 29)}
        self.assertEqual(v.consensus(track, 32)[2], "consensus")
        self.assertIsNone(v.consensus(track, 35)[0])
        with self.assertRaises(ValueError):
            v.consensus(track, 27)
        track[29] = (np.array([.16, -.25]), .3)
        self.assertEqual(v.consensus(track, 32)[2], "conflict")
        track[29] = (np.array([.16, -.25]), .9)
        self.assertEqual(v.consensus(track, 32)[2], "unstable")
        for q in track:
            track[q] = (np.array([.21, -.25]), .9)
        self.assertEqual(v.consensus(track, 32)[2], "workspace")

    def test_same_rule_two_colors_and_no_future(self):
        with _fake():
            frames = {q: _frame(not (29 <= q <= 32 or 57 <= q <= 60)) for q in v.TICKS}
            for c in (1, 2):
                info = v._predict(frames, c)
                self.assertTrue(info["used"])
                self.assertFalse(info["direct"])
                self.assertLess(max(info["frames"]), v.START[c]-3)
            old = v._predict(frames, 1)
            for q in range(33, 61):
                frames[q] = _frame(True, .17)
            self.assertEqual(v._predict(frames, 1), old)
            direct = v._predict(frames, 2)
            self.assertFalse(direct["used"])
            self.assertAlmostEqual(direct["pick"][0], .17)

    def test_control_and_reset(self):
        with _fake():
            a, b, control = v.Vision(), v.Vision(), v.Vision(False)
            for q in range(33):
                x = _frame(q < 29)
                ids, _, goals = a.step(q, x)
                b.step(q, _frame(False))
                shadow, _, direct = control.step(q, x)
            self.assertTrue(ids[0] and ids[1] and not shadow[0] and shadow[1])
            np.testing.assert_array_equal(goals[1], direct[1])
            self.assertFalse(any(b.targets))
            self.assertTrue(control.decisions[1]["eligible"])
            self.assertFalse(control.decisions[1]["used"])
            with self.assertRaises(ValueError):
                a.step(32, _frame())

    def test_trace_replay_and_tampering(self):
        with _fake() as closed, tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            native = closed.Vision
            logs = []
            with v.installed(d):
                for i in range(10):
                    tracker = closed.Vision()
                    logs.append([tracker.step(q, _frame(i > 2 or not 29 <= q <= 32))
                                 for q in range(118)][4:])
            self.assertIs(closed.Vision, native)
            (d/"targets.json").write_text(json.dumps([[True]*3]*10))
            arrays = {name: np.asarray([[r[k] for r in row] for row in logs])
                      for k, name in enumerate(("ids", "skills", "goals"))}
            np.savez(d/"deployed.npz", **arrays)
            self.assertEqual(v.audit(d, True)["used"], [0, 3, 0])
            with self.assertRaises(ValueError):
                v.audit(d, False)
            arrays["goals"][0, 28, 0, 0] += .01
            np.savez(d/"deployed.npz", **arrays)
            with self.assertRaises(AssertionError):
                v.audit(d, True)

    def test_sources_and_denominator(self):
        paths = v.inputs()
        self.assertLess(len(paths), 500)
        self.assertEqual(len(paths), len(set(paths)))
        self.assertFalse(any("screen" in p or "pair" in p for p in paths))
        rows = [dict(color="yellow", clean=dict(direct=True, used=False, error_mm=2.),
                     masked=dict(direct=False, used=x is not None, error_mm=x)) for x in [None, 15., 25.]]
        self.assertEqual(v._summarize(rows)["yellow"]["masked"],
                         dict(n=3, direct=0, direct_good=0, used=2, good=1, over15=1, missing=1))


if __name__ == "__main__":
    unittest.main()
