"""Synthetic paired-arm checks. No robot, GPU, data or simulation imports."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import calibrate65 as C


class Calibration(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6502)

    def test_packet_and_domain_roundtrip(self):
        src = self.rng.normal(size=(16, 14))
        dest = self.rng.normal(size=src.shape)
        poses = self.rng.normal(size=(16, 5, 14))
        poses[..., 6] = .05
        poses[..., 13] = 2.6
        world = C.transfer(poses, src, dest)
        np.testing.assert_allclose(world[..., 6], 4.5-(2.8-.05)*2.6/1.28)
        np.testing.assert_allclose(world[..., 13], 4.5-(2.8-2.6)*2.6/1.28)
        for k in [0,1,2,7,8,9]:
            np.testing.assert_allclose(world[..., k]-dest[:,None,k], poses[..., k]-src[:,None,k])
        restored = C.transfer(world, dest, src, "sim", "real")
        np.testing.assert_allclose(C._max_error(poses, restored), 0., atol=1.e-9)

    def test_open_close_angles_and_outliers(self):
        np.testing.assert_allclose(C.closure([4.5,1.9,.6,5.7]), [0.,1.,1.5,-1.2/2.6])
        np.testing.assert_allclose(C.closure([2.8,1.52],"real"), [0.,1.])
        self.assertGreater(C.closure(.1,"real"),C.closure(2.,"real"))
        with self.assertRaises(ValueError):
            C.closure([np.nan])
        with self.assertRaises(ValueError):
            C.jaw_value([1], "unknown")
        with self.assertRaises(ValueError):
            C.encode(np.zeros(14),np.zeros(56))

    def test_local_rotations_and_branch_cut(self):
        s = np.zeros(14)
        s[5] = np.pi/2
        y = s.copy()
        y[3] = .3
        np.testing.assert_allclose(C.encode(s,y)[3:6], [.3,0,0], atol=1.e-12)
        s[5] = np.deg2rad(179)
        y[5] = -s[5]
        got = C.decode(s,C.encode(s,y))
        self.assertAlmostEqual(np.rad2deg(got[5]), 181.)
        s[4] = 1.7
        y[4] = 1.8
        np.testing.assert_allclose(C.decode(s,C.encode(s,y))[[3,4]], [.3,1.8])

    def test_resample_plan_and_clock_limits(self):
        s = np.zeros(14)
        raw = np.zeros((5,14))
        raw[:,[0,6,13]] = np.arange(1,6)[:,None]
        s[5] = np.deg2rad(179)
        raw[:,5] = np.deg2rad(np.arange(-178,-163,3))
        result = C.resample_plan(s,raw)
        np.testing.assert_allclose(result[:,[0,6,13]], raw[:,[0,6,13]]*2/3)
        np.testing.assert_allclose(np.rad2deg(result[:,5]),np.arange(181,190,2))
        np.testing.assert_allclose(np.rad2deg(C.encode(s,result)[:,5]), np.arange(2,11,2))
        both = C.resample_plan(s,np.stack([raw,raw]))
        np.testing.assert_array_equal(both,np.stack([result,result]))
        with self.assertRaises(ValueError):
            C.resample_plan(s,raw,30,20)
        self.assertEqual(C.resample_plan(s,raw,30,20,3).shape,(3,14))

    def test_history_no_lookahead(self):
        t = np.arange(7)/20
        ix, valid = C.history_indices(t,.0)
        np.testing.assert_array_equal(valid,[False]*4+[True])
        np.testing.assert_array_equal(ix,0)
        ix, valid = C.history_indices(t, .16)
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(ix,[0,1,1,2,3])
        ix, _ = C.history_indices(t, np.nextafter(.1,0.))
        self.assertEqual(ix[-1],1)
        ix, _ = C.history_indices(np.arange(7)/30, 5/30)
        np.testing.assert_array_equal(ix,np.arange(1,6))
        with self.assertRaises(ValueError):
            C.history_indices([.02,.04,.03],.05)

    def test_real_held_observations_and_interpolated_targets(self):
        states = np.zeros((15,14))
        states[:,0] = np.arange(len(states))*.002
        cmd = states[1:].copy()
        x = C.packets(states,cmd,"real")
        np.testing.assert_array_equal(x["history_index"][0], [-1,-1,-1,-1,0])
        np.testing.assert_array_equal(x["history_index"][1], [0,1,2,2,3])
        np.testing.assert_allclose(x["action_seconds"][1],np.arange(6,11)/30)
        out = C.decode(x["history"][:,-1],x["label"],"real")
        np.testing.assert_allclose(out[...,0],x["action_seconds"]*.04)
        states[4:,0] += .1
        y = C.packets(states,states[1:],"real")
        np.testing.assert_array_equal(x["history"][:2],y["history"][:2])
        self.assertFalse(np.array_equal(x["label"][1],y["label"][1]))

    def test_sim_emitted_and_measured_distinct(self):
        s = self.rng.normal(size=(591,14))
        c = self.rng.normal(size=(590,14))
        p = C.packets(s,c,"sim")
        self.assertEqual(p["label"].shape,(118,5,14))
        np.testing.assert_array_equal(p["history"][:,-1],s[:-1:5])
        with TemporaryDirectory() as tmp:
            stats = C.summarize([("sim_0",s,c)],"sim",Path(tmp))
            self.assertEqual(stats["native_steps"],590)
            self.assertEqual(stats["repeated_history_slots"],0)
            self.assertGreater(stats["hands"]["right"]["mean_abs_closure_gap"],0)
            with np.load(Path(tmp)/"sim_0.npz") as z:
                np.testing.assert_array_equal(z["history"],p["history"])
            json.dumps(stats,allow_nan=False)

    def test_wrist_candidates(self):
        g = np.array([.2,.1,2.,.8,1.9])
        self.assertEqual(C._crossings(g),[(0,2),(1,2)])
        self.assertEqual(C._crossings(np.r_[.2,np.ones(20),1.9]),[])
        self.assertEqual(C._crossings(np.zeros(20)),[])


if __name__ == "__main__":
    unittest.main()
