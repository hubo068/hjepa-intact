"""Synthetic boundary and provenance tests for the red pickup diagnostic."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import measure96 as m


class Timing(unittest.TestCase):
    def setUp(self):
        self.arm = np.zeros((590, 7))
        self.arm[:, 0] = -.154       # wrist origin for a TCP at (0,0,0)
        self.arm[:, 6] = 4.
        self.cmd = self.arm.copy()
        self.block = np.zeros((590, 3))
        self.raw = np.zeros((570, 7))
        self.goals = np.zeros((114, 2))

    def read(self, target=True):
        result = m._red(self.arm, self.cmd, self.block, self.raw, self.goals, target)
        json.dumps(result, allow_nan=False)
        return result

    def test_closure_and_action_history(self):
        for step in m.TICKS:
            self.arm[step-1, 1:3] = [step/1000, -.003]
        self.arm[83, 6] = 3.2
        self.arm[84, 6] = 3.1
        self.arm[99, 6] = 2.
        self.cmd[84, 1] = .025
        self.raw[64, 1] = .020       # step 85, fifth command of packet 13
        self.goals[12, 1] = .010
        result = self.read()
        self.assertEqual(result["crossing"], 85)
        for k in m.TICKS:
            self.assertAlmostEqual(result["ticks"][str(k)]["miss"], k)
            self.assertAlmostEqual(result["ticks"][str(k)]["dz"], -3)
        for k, v in dict(offset=10, stale=10, guard=5, track=60, miss=85, vertical=-3).items():
            self.assertAlmostEqual(result[k], v)
        self.assertFalse(result["pickup"])

    def test_physical_hold_is_contiguous_and_ends_by_135(self):
        self.arm[20:135, 2] = .020
        self.block[20:34, 2] = .020
        self.block[35:49, 2] = .020
        self.block[121:136, 2] = .020
        self.assertFalse(self.read()["pickup"])
        self.block[120, 2] = .020
        result = self.read()
        self.assertTrue(result["pickup"])
        self.assertEqual((result["first_pickup"], result["confirmed"]), (121, 135))
        self.block[34, 2] = .020
        self.assertEqual(self.read()["first_pickup"], 21)
        self.arm[20:135, 1] = .040   # proximity is strictly below 40 mm
        self.assertIsNone(self.read()["first_pickup"])

    def test_no_target_no_closure_and_dispatch_limits(self):
        self.arm[290, 6] = 3.
        result = self.read()
        self.assertIsNone(result["crossing"])
        self.assertIsNone(result["vertical"])
        self.assertIsNone(result["guard"])
        self.assertEqual(result["initial"], 0.)
        self.arm[289, 6] = 3.
        lost = self.read(False)
        self.assertEqual(lost["crossing"], 290)
        self.assertEqual(lost["miss"], 0.)
        for field in ("initial", "stale", "offset"):
            self.assertIsNone(lost[field])
        self.arm[20, 6] = 3.
        self.assertEqual(self.read()["crossing"], 21)
        self.arm[:20, 6] = 3.  # already closed at dispatch is not a fresh crossing
        self.assertEqual(self.read()["crossing"], 290)


def archive(**values):
    buffer = BytesIO()
    np.savez_compressed(buffer, **values)
    return buffer.getvalue()


class Shard(unittest.TestCase):
    def setUp(self):
        j = dict(run="synthetic", training=5, seeds=list(range(10)), policy="demo")
        arm = np.zeros((590, 10, 14))
        arm[:, :, 7] = -.154
        arm[:, :, 13] = 4.
        arm[45:, 3, 13] = 3.
        arm[34, :, 8] = np.arange(10)/1000
        ids = np.zeros((10, 114, 2), int)
        ids[:9, :54, 1] = np.arange(1, 55)
        self.data = {
            "config.json": json.dumps(dict(job=j, objects=["red_brick"])).encode(),
            "state.npz": archive(arm=arm, commands=arm, objects=np.zeros((590, 10, 1, 10))),
            "deployed.npz": archive(ids=ids, raw=np.zeros((10, 114, 5, 14)),
                                    goals=np.zeros((10, 114, 2, 4)))}
        self.rows = [dict(group="demo", training=5, seed=i, targets=[i < 9, True, True],
                          pieces=dict(red=dict(pickup=False))) for i in range(10)]
        self.record = dict(job=j["run"], rows=self.rows,
                           source={k:sha256(v).hexdigest() for k, v in self.data.items()})

    def replay(self):
        with patch.object(Path, "read_bytes", lambda path:self.data[path.name]), \
             patch.object(m, "_centers", lambda v:v[:, :3]):
            return m.enrich([self.record])

    def test_records_and_right_arm(self):
        self.assertIs(self.replay()[0], self.record)
        self.assertEqual(self.rows[3]["red"]["crossing"], 46)
        self.assertFalse(self.rows[9]["red"]["target"])
        for i, row in enumerate(self.rows):
            self.assertAlmostEqual(row["red"]["ticks"]["35"]["miss"], i)

    def test_bad_hash_wrong_order_score_and_partial_state(self):
        self.rows[-1]["pieces"]["red"]["pickup"] = True
        with self.assertRaisesRegex(ValueError, "pickup mismatch"):
            self.replay()
        self.assertFalse(any("red" in r for r in self.rows))
        self.rows.reverse()
        with self.assertRaisesRegex(ValueError, "row order"):
            self.replay()
        self.rows.reverse()
        self.data["state.npz"] += b"tamper"
        with self.assertRaisesRegex(ValueError, "digest"):
            self.replay()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            m.enrich([self.record, self.record])
