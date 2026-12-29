"""CPU-only Guard60 tests. Run python -B src/test_guard60.py."""
import json
import unittest

import numpy as np
from guard60 import Guard60, _preview
from pick51 import project
from timing58 import tcp


def pose(x, y, z, grip=4.5):
    return np.array([x-.154, y, z, 0., 0., 0., grip])


def meta(c, k, gap=.06, n=70):
    return dict(active=[dict(c=c+1, stage="approach", pick=[.10, -.23, -.21])],
                retries=[dict(c=c, k=k, windows=[n, 25, 30],
                              target=dict(tip=[.10, -.23+gap]) if k>=4 else None)])


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.h = np.r_[pose(-.049,.007,-.047), pose(-.049,-.525,-.047)]
        self.guard = Guard60(self.h)
        self.cmd = np.tile(self.h, (5,1))

    def apply(self, q, last, cmd, log):
        p = cmd.copy()
        out, note = self.guard.apply(q, last, p, last, log)
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(out.shape, (5,14))
        np.testing.assert_array_equal(cmd, p)
        self.assertEqual(note["changed"], not np.array_equal(out,p))
        json.dumps(note, allow_nan=False)
        if note["changed"]:
            a = note["arm"]
            sl = slice(7*a, 7*a+7)
            np.testing.assert_array_equal(note["before"], cmd[:, sl])
            np.testing.assert_array_equal(out[:, :7] if a else out[:, 7:],
                                          cmd[:, :7] if a else cmd[:, 7:])
        return out, note

    def test_untouched_without_retry_and_green_only(self):
        self.cmd[:,7:] = self.cmd[:,:7]
        for q in range(118):
            _, n = self.apply(q, self.h, self.cmd, {"checks":[], "retries":[]})
            self.assertFalse(n["changed"])
        for q in (80, 105, 117):
            _, n = self.apply(q, self.h, self.cmd, meta(2, 6))
            self.assertFalse(n["changed"])

    def test_red_yields_until_green(self):
        old = np.r_[self.h[:7],pose(.1,-.17,-.16)]
        self.cmd[:,7:] = pose(.10,-.17,-.20)
        out, n = self.apply(35, old, self.cmd, meta(0, 4))
        self.assertTrue(n["aborted"])
        self.assertEqual(n["arm"], 1)
        self.assertGreater(tcp(out[-1,7:])[2], tcp(old[7:])[2])
        for q in range(36, 43):
            out, n = self.apply(q, out[-1], self.cmd, meta(0, q-31, gap=.22))
            self.assertEqual(n["abort_q"], 35)
        np.testing.assert_allclose(out[-1,7:], self.h[7:])
        _, n = self.apply(60, self.h, self.cmd, meta(0,29))
        self.assertFalse(n["changed"])

    def test_yellow_yields_to_green_after_late_trigger(self):
        old = np.r_[pose(.11,-.15,-.14),self.h[7:]]
        _, n = self.apply(67, old, self.cmd, meta(1, 5, n=55))
        self.assertTrue(n["aborted"])
        self.assertEqual(n["arm"], 0)
        _, n = self.apply(90, self.h, self.cmd, meta(1, 28, n=55))
        self.assertFalse(n["changed"])

    def test_no_veto_during_grasp_or_on_weak_evidence(self):
        flags = [meta(1, 3),meta(1, 10),meta(1, 6, gap=.12),meta(1, 7),meta(1, 8)]
        flags[3]["active"] = []
        flags[4]["active"][0]["stage"] = "no_target"
        for log in flags:
            _, n = self.apply(65, self.h, self.cmd, log)
            self.assertFalse(n["aborted"] or n["changed"])
        old = self.h.copy()
        old[6] = 1.9
        _, n = self.apply(65, old, self.cmd, meta(1, 8))
        self.assertFalse(n["aborted"])

    def test_closed_jaw_is_never_opened_by_evasion(self):
        last = np.r_[pose(.08,-.27,-.12,1.9),pose(.08,-.13,-.16)]
        self.cmd[:, :7] = pose(.08,-.22,-.15,1.9)
        self.cmd[:, 7:] = pose(.08,-.13,-.16)
        out, n = self.apply(74, last, self.cmd, meta(1, 17))
        self.assertIn(n["mode"], ("raise", "guard"))
        self.assertFalse(n["aborted"])
        np.testing.assert_array_equal(out[:,6], self.cmd[:,6])
        self.assertGreater(n["min_guarded_mm"], n["min_request_mm"])

    def test_preview_does_not_replace_safety_limits(self):
        old = np.r_[pose(.1,-.31,-.15),pose(.1,-.20,-.15)]
        p = np.tile(old, (5,1))
        p[:, 1] += .05
        p[:, 8] -= .03
        out, base, after = _preview(old, p, slice(0,7),slice(7,14))
        self.assertGreater(base, after)
        np.testing.assert_array_equal(out[:,7:], p[:,7:])
        sent, limits = project(old, out)
        self.assertEqual(after, sum("separation" in v or "boundary" in v for v in limits))
        self.assertTrue((np.linalg.norm(tcp(sent[:,:7])-tcp(sent[:,7:]),axis=1) >= .105).all())


if __name__ == "__main__":
    unittest.main()
