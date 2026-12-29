"""Pure NumPy scoring checks on synthetic trajectories."""
import json
import unittest

import numpy as np

import metrics62 as M
from windows62 import encode


def fixture(n):
    s = np.zeros((n,14),np.float32)
    s[:,[6,13]] = [4.,1.]
    return dict(task=np.zeros(n,int),ep=np.ones(n,int),s0=s,
                raw=np.repeat(s[:,None,:],5,axis=1))


def predictor(data,norm):
    return (encode(data["s0"],data["raw"])-norm["am"])/norm["astd"]


class TestScores(unittest.TestCase):
    def setUp(self):
        self.norm = dict(am=np.arange(14)*.13,astd=np.linspace(.002,.8,14))

    def test_per_hand_thresholds_and_drift(self):
        d = fixture(1)
        # Left moves out and back, right is just inside the idle subset.
        d["raw"][0,0,0] = .010
        d["raw"][0,:,8] = .002
        d["raw"][0,4,6] = 3.5
        pred = predictor(d,self.norm)
        row, = M.scores(d,self.norm,pred)
        self.assertEqual((row["moving_n"],row["idle_n"],row["jaw_change_n"]),(1,1,1))
        self.assertAlmostEqual(row["idle_mm"],2.,places=5)
        self.assertAlmostEqual(row["xyz_mm"],0.)
        hold = M.hold({"s0":d["s0"]},self.norm)
        self.assertEqual(hold.shape,(1,5,14))
        row, = M.scores(d,self.norm,hold)
        self.assertAlmostEqual(row["moving_mm"],2.,places=4)
        self.assertAlmostEqual(row["idle_mm"],0.,places=4)
        self.assertAlmostEqual(row["jaw"],.05,places=5)
        self.assertAlmostEqual(row["jaw_change"],.1,places=5)
        self.assertAlmostEqual(row["end_mm"],1.,places=4)

    def test_3d_norm_and_last_control(self):
        d = fixture(1)
        d["raw"][0,-1,:2] = [.003,.004]
        d["raw"][0,:,7] = .006
        row, = M.scores(d,self.norm,M.hold(d,self.norm))
        self.assertAlmostEqual(row["xyz_mm"],3.5,places=4)
        self.assertAlmostEqual(row["end_mm"],5.5,places=4)
        for k in ("moving_mm","idle_mm","jaw_change"):
            self.assertIsNone(row[k])
        json.dumps(row,allow_nan=False)

    def test_rotation_shortest_arc_and_turns(self):
        d = fixture(1)
        d["s0"][0,5] = np.deg2rad(179.)
        d["raw"][0,:,5] = np.deg2rad(-179.)
        d["raw"][0,:,10] = np.deg2rad(90.)
        row, = M.scores(d,self.norm,M.hold(d,self.norm))
        self.assertAlmostEqual(row["angle_deg"],46.,places=4)
        pred = predictor(d,self.norm)
        pred[0,:,10] += 2*np.pi/self.norm["astd"][10]
        row, = M.scores(d,self.norm,pred)
        self.assertAlmostEqual(row["angle_deg"],0.)

    def test_same_episode_across_tasks_and_disordered_rows(self):
        d = fixture(5)
        d["task"][:] = [1,0,2,0,1]
        d["ep"][-1] = 2
        d["raw"][1,:,2] = .02
        rows = M.scores(d,self.norm,M.hold(d,self.norm))
        self.assertEqual([(r["task"],r["ep"],r["n"]) for r in rows],
                         [(0,1,2),(1,1,1),(1,2,1),(2,1,1)])
        self.assertAlmostEqual(rows[0]["xyz_mm"],5.,places=4)
        self.assertEqual(rows[0]["moving_n"],1)
        self.assertEqual(rows[0]["idle_n"],3)
        self.assertTrue(all(r["moving_mm"] is None for r in rows[1:]))
        json.dumps(rows,allow_nan=False)

    def test_r1_absolute_hold_and_oracle(self):
        d = fixture(2)
        d["s0"][:,0] = .19
        d["s0"][:,4] = .65
        d["raw"][:] = d["s0"][:,None]
        norm = dict(self.norm,rep="R1")
        pred = M.hold(d,norm)
        hold, = M.scores(d,norm,pred)
        self.assertAlmostEqual(hold["idle_mm"],0.,places=4)
        self.assertAlmostEqual(hold["angle_deg"],0.,places=4)
        d["raw"][0,-1,7] += .06
        oracle = (d["raw"]-norm["am"])/norm["astd"]
        got, = M.scores(d,norm,oracle)
        self.assertAlmostEqual(got["moving_mm"],0.)

    def test_invalid(self):
        d = fixture(2)
        pred = M.hold(d,self.norm)
        with self.assertRaises(ValueError):
            M.scores(d,self.norm,pred[:,:4])
        pred[0,0,1] = np.nan
        with self.assertRaises(ValueError):
            M.scores(d,self.norm,pred)
        with self.assertRaises(ValueError):
            M.hold(d,dict(am=self.norm["am"],astd=np.zeros(14)))


if __name__ == "__main__":
    unittest.main()
