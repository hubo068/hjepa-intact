"""Synthetic contract checks independent of simulator and sealed episodes."""
import unittest
import numpy as np

from condition51 import Stream
from skillfit50 import windows, condition


class Condition51(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(51)
        self.norm = {k: dict(mean=self.rng.random(14), std=.2+self.rng.random(14))
                     for k in ("state", "action")}
        self.state = self.rng.random((90,14), dtype=np.float32)
        self.sig = self.rng.random((90,40), dtype=np.float32)
        self.sig[:,24:36] = 0
        for i in range(80):
            self.sig[i,24+(i//7)%7] = 1.
            self.sig[i,31+i%3] = 1.
            self.sig[i,34+(i//13)%2] = 1.

    def test_reference(self):
        m = Stream(self.norm)
        z = (self.state-m.sm)/m.ss
        grip = (z*m.ss+m.sm)[:,[6,13]]
        w = windows(241,np.arange(len(z))*5,self.sig,z,grip)
        expected = condition(w)
        outputs = [m.step(s,g,i/4.) for i,(s,g) in enumerate(zip(self.state,self.sig))]
        np.testing.assert_array_equal(np.stack([r["x"] for r in outputs]),expected)
        np.testing.assert_array_equal(np.stack([r["zstate"] for r in outputs]),z)
        a = (z*m.ss+m.sm-m.am)/m.std
        np.testing.assert_array_equal(np.stack([r["anchor"] for r in outputs]),a)
        prev = np.concatenate([a[:1],a[:-1]])
        f = np.linspace(.2,1.,5)[None,:,None]
        np.testing.assert_allclose(np.stack([r["prev"] for r in outputs]),
                                   prev[:,None]*(1.-f)+a[:,None]*f,atol=1e-6)

    def test_override(self):
        m = Stream(self.norm)
        row = m.step(self.state[0], self.sig[0], 0, arm=0,color=0,skill=0)
        x = m.override(color="green",arm="right",skill="grasp")["x"]
        np.testing.assert_array_equal(x[:116],row["x"][:116])
        np.testing.assert_array_equal(x[116:121],[0,0,1,0,1])
        np.testing.assert_array_equal(x[125:131], self.sig[0,12:18])
        self.assertEqual(x[139],1)
        self.assertEqual(x[147],1)
        self.assertEqual(x[148],0)
        np.testing.assert_array_equal(m.override()["x"], row["x"])
        r = m.step(self.state[1],self.sig[1],.25,arm=0,color=2,skill=0)
        self.assertAlmostEqual(r["x"][148],.05)
        self.assertEqual(m.override(skill="grasp")["x"][148],0.)
        self.assertEqual(m.override(arm="right")["x"][148],0.)

    def test_time_resampling(self):
        m = Stream(self.norm)
        for j in range(31):
            obs = np.ones(14,dtype=np.float32)*j/6
            row = m.step(obs, self.sig[j], j/6, arm=0,skill=2 if j>=29 else 1)
            if j == 1:
                np.testing.assert_array_equal(row["prev"],np.tile(row["anchor"],(5,1)))
                self.assertEqual(row["x"][24:116].sum(),0.)
        h = row["x"][24:84].reshape(4,15)
        np.testing.assert_array_equal(h[:,-1],np.ones(4))
        np.testing.assert_allclose(h[:,:14], np.array([-1.,-.75,-.5,-.25])[:,None]/m.ss,atol=3e-6)
        # At 4.75 s the most recent label is q=28, i.e. grasp, not the one at q=29.
        np.testing.assert_array_equal(row["x"][84:116].reshape(4,8)[:,1],np.ones(4))
        self.assertAlmostEqual(row["x"][148],1/30)
        self.assertLessEqual(len(m.rows),9)

    def test_episodes_and_invalid(self):
        m = Stream(self.norm)
        with self.assertRaises(ValueError): m.override()
        r0 = m.step(self.state[0],self.sig[0],0.)
        with self.assertRaises(ValueError): m.step(self.state[0],self.sig[0],0.)
        with self.assertRaises(ValueError): m.step(self.state[0],self.sig[0],1.,arm=2)
        with self.assertRaises(ValueError): m.step(self.state[0],self.sig[0],np.nan)
        with self.assertRaises(ValueError): m.step(self.state[0],self.sig[0,:38],1.)
        for i in range(1,90): m.step(self.state[i],self.sig[i],i/4.)
        m.reset()
        r1 = m.step(self.state[0],self.sig[0],0.)
        for k in r0: np.testing.assert_array_equal(r0[k],r1[k])


if __name__ == "__main__":
    unittest.main()
