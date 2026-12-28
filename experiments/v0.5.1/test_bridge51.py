"""Integration guardrails for the simulation bridge (no simulator or real robot)."""
import unittest
import numpy as np
from bridge51 import to_world,to_real,resample51
from scipy.spatial.transform import Rotation

class Bridge(unittest.TestCase):
    def test_physical_roundtrip(self):
        g=np.random.default_rng(5151)
        for _ in range(5):
            obs=g.uniform(-2,2,size=(16,14))
            obs[:,[6,13]]=g.random((16,2))*4.5
            home=g.random(14)
            recon=to_world(to_real(obs,home),home)
            for off in (0,7):
                np.testing.assert_allclose(recon[:,off:off+3],obs[:,off:off+3],atol=2e-6)
                np.testing.assert_allclose(recon[:,off+6],obs[:,off+6],atol=2e-6)
                def r(p):return Rotation.from_euler('xyz',p[:,off+3:off+6])
                self.assertLess((r(recon)*r(obs).inv()).magnitude().max(),2e-6)
    def test_resample(self):
        s=np.zeros(14)
        raw=np.tile(np.arange(1,6)[:,None],(1,14))
        raw[:,[3,4,5,10,11,12]]=0
        y=resample51(s,raw)
        np.testing.assert_allclose(y[:,[0,6,8,13]],raw[:,[0,6,8,13]]*2/3)
    def test_velocity_projection(self):
        from actor43 import DIMS
        from execute50 import bounded
        start=np.arange(14)*.1
        v=np.zeros(8)
        ref=np.tile(start,(5,1))
        ref[-1,7]+=.024
        line=bounded(start[DIMS],v,ref[-1,DIMS],1)
        out=bounded(start[DIMS],v,ref[-1,DIMS],1,ref[:,DIMS])
        self.assertEqual(out.shape,(5,8))
        np.testing.assert_array_equal(out[-1],line[-1])
    def test_free_uses_network(self):
        from pick51 import Pick
        p=Pick(dict(mode='free',arm=1,color=0),0)
        p.last=np.array([[-.2,0,-.04,0,0,0,4.5],[-.2,-.52,-.04,0,0,0,4.5]])
        y=np.tile(p.last.flatten(),(5,1))
        y[:,:6]+=.001
        y[:,10:13]-=.002
        y[:,13]-=.1
        out=p.project(y,y*0,{})
        np.testing.assert_allclose(y,out)
    def test_trajectory_clock(self):
        from pick51 import Pick,CLOCK
        from unittest.mock import patch
        for mode in ('geometry','free','active','xyz','pose','jaw','screen'):
            p=Pick(dict(mode=mode,arm=1,color=0),0)
            state=np.array([-.2,0,-.04,0,0,0,0,-.2,-.52,-.04,0,0,0,0])
            with patch('pick51.detect',return_value=np.ones((3,2,3))*0.5):
                for q in range(5 if mode=='screen' else 28):
                    stage,cmd=p.step([None],state)
                    self.assertEqual(cmd.shape,(5,14))
                    p.last=cmd[-1].reshape(2,7)
                    if q>=4 and mode!='screen':self.assertEqual(stage,CLOCK[q-4])
