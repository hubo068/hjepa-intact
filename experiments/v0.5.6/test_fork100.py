"""Boundary, same-state, and actor-identity tests without Isaac or checkpoints."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import fork100 as f


def make_jobs(q=60):
    def spec(name):
        return dict(policy=name, training=3072, dir="v056_fit97", key=name+"_3072",
                    use="one", weights=name+"_hash")
    c, d = spec("Full"), spec("C101")
    common = dict(seeds=[56, 57], anchor="same", state_sha="s", tx_sha="t", fork_sha="f")
    control = dict(common, **c, run="continuous")
    job = dict(common, **d, switch_q=q, prefix=c, suffix=d, control="continuous", run="branch")
    job["policy"] = "FtoC"
    return control, job


def recorded(job):
    n = len(job["seeds"])
    cfg = dict(job=job, objects=["red", "green"], body=[], joint=[], home=[], task="sort_blocks")
    st = {k: np.zeros((590, n, 14)) for k in ("arm", "joints", "joint_target", "links",
                                              "commands", "request")}
    st["objects"] = np.zeros((590, n, 2, 10))
    st["objects"][..., 3] = 1.
    x = {k: np.zeros((n, 114, 3)) for k in f.INPUT}
    x["native"] = np.zeros((570, n, 16))
    x["raw"] = np.zeros((n, 114, 5, 14))
    x["affine"] = x["raw"].copy()
    return cfg, st, x


class Branches(unittest.TestCase):
    def setUp(self):
        self.control, self.job = make_jobs()
        self.a = recorded(self.control)
        self.b = recorded(self.job)

    def compare(self):
        r = f.compare(self.job, self.a, self.b)
        json.dumps(r, allow_nan=False)
        return r

    def test_one_boundary_switch_and_history(self):
        class Actor:
            def __init__(self, j, device):
                self.policy = j["policy"]
                self.traces = []

            def __call__(self, **x):
                self.traces.append(x["history"])
                return self.policy, x["history"]

        with patch.dict("sys.modules", {"live98": SimpleNamespace(Actor=Actor)}):
            for q in f.SWITCH:
                control, job = make_jobs(q)
                for j in (control, job):
                    actor = f.Actor(j, "cpu")
                    for i in range(4, 118):
                        out, _ = actor(history=i)
                        self.assertEqual(out, "Full" if j is control or i < q else "C101")
                        self.assertEqual(actor.reference(None, None), i)
                    self.assertEqual(actor.traces, list(range(4, 118)))
                    with self.assertRaises(ValueError):
                        actor(history=118)

    def test_two_replica_ranges(self):
        data = np.arange(4, 118)[None, :]
        for q in f.SWITCH:
            visits = []

            def replay(actor, mode, x, d, raw, base):
                self.assertEqual(mode, "one")
                ii = np.arange(4, q) if actor == "Full" else np.arange(q, 118)
                for col in (x["ids"], d["plan"], raw, base):
                    np.testing.assert_array_equal(col, ii[None, :])
                visits.append(actor)
                return {"actor": int(ii[0])}

            r = f._replica(replay, (q, "Full", "C101"), "one", dict(ids=data),
                           dict(plan=data), data, data)
            self.assertEqual(visits, ["Full", "C101"])
            self.assertEqual(r, {"actor": q})

    def test_ignore_suffix_but_check_switch_observation(self):
        for q in f.SWITCH:
            self.control, self.job = make_jobs(q)
            self.a, self.b = recorded(self.control), recorded(self.job)
            _, st, x = self.b
            st["arm"][q*5:] = 10.
            x["raw"][:, q-4:] = 30.
            x["native"][q*5-20:] = 40.
            x["views"][:, q-3:] = 2.
            self.assertEqual(self.compare()["exact"], 2)
            x["views"][1, q-4, 0] = 1.e-8
            r = self.compare()
            self.assertEqual((r["exact"], r["state_exact"], r["input_exact"]), (1, 2, 1))
            self.assertEqual(r["rows"][1]["first_step"], q*5)
            self.assertEqual(r["rows"][1]["first_fields"], ["views"])

    def test_velocity_is_not_pose(self):
        _, st, x = self.b
        st["arm"][298, 0, 7] = .001
        st["objects"][299, 1, 1, 8] = .15
        r = self.compare()
        self.assertEqual((r["exact"], r["state_exact"], r["input_exact"]), (0, 0, 2))
        self.assertEqual(r["rows"][0]["end"]["wrist_m"], 0.)
        self.assertEqual(r["rows"][0]["first_step"], 299)
        self.assertAlmostEqual(r["rows"][0]["end"]["wrist_mps"], .03)
        self.assertEqual(r["rows"][1]["end"]["object_mps"], .15)
        self.assertEqual(r["timeline"]["object_mps"], [[300, .15]])

    def test_prefix_divergence_then_reconvergence(self):
        _, st, x = self.b
        st["arm"][86, 1, 13] = 1.
        x["goals"][0, 1, 0] = 3.
        x["raw"][0, 55, 4, 13] = .5
        r = self.compare()
        self.assertEqual((r["exact"], r["state_exact"], r["input_exact"]), (0, 2, 2))
        self.assertEqual(r["rows"][0]["first_step"], 25)
        self.assertEqual(r["rows"][1]["first_step"], 87)
        self.assertEqual(r["rows"][0]["end"]["raw"], .5)

    def test_wrong_weight_order_and_cut_rejected(self):
        for key, bad in (("weights", "other"), ("switch_q", 61), ("control", "branch")):
            with self.assertRaises(ValueError):
                f.split(dict(self.job, **{key: bad}))
        job = deepcopy(self.job)
        del job["switch_q"]
        with self.assertRaises(ValueError):
            f.split(job)
        self.control["seeds"] = list(reversed(self.control["seeds"]))
        with self.assertRaises(ValueError):
            self.compare()

    def test_reuse_authenticated_old_control(self):
        records = [{"job": j["run"]} for j in (self.control, self.job)]
        old = SimpleNamespace(artifact=lambda run, stage: {"records": records[:1]})
        archive = {self.control["run"]: self.a, self.job["run"]: self.b}
        with patch.dict("sys.modules", {"confirm82": old}), \
             patch.object(f, "_read", lambda r: archive[r["job"]]):
            here = f.forks([self.control, self.job], records)
            old_control = f.forks([self.job], records[1:])
            self.assertEqual(here, old_control)
            self.assertEqual(here["branch"]["exact"], 2)
            with self.assertRaises(ValueError):
                f.forks([self.job, self.job], records[1:]*2)


if __name__ == "__main__":
    unittest.main()
