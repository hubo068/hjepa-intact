import unittest
import numpy as np
from unittest.mock import patch
from control43 import feedback,CrossController,wrist_fraction
from moves43 import pose
from scipy.spatial.transform import Rotation

class ControlChecks(unittest.TestCase):
    def test_tip_offset(self):
        for a,b in [(52,0),(90,105),(65,0)]:
            x=pose([.061,-.402],-.216,4.5,a,b)
            tip=x[:3]+Rotation.from_euler('xyz',x[3:6]).apply([.154,0.,0.])
            np.testing.assert_allclose(tip,[.061,-.402,-.216],atol=1e-8)

    def test_empty_or_wrong(self):
        self.assertEqual(feedback(.00026,[0.,0.,0.],0),'empty')
        self.assertEqual(feedback(.00051,[0.,0.,0.],0),'uncertain')
        self.assertEqual(feedback(.00095,[.96,.01,0.],1),'wrong_color')
        self.assertEqual(feedback(.00108,[0.,.03,0.],1),'loaded')
        red=np.full((480,640,3),[200,5,3],np.uint8)
        np.testing.assert_allclose(wrist_fraction(red),[1,0,0])

    def test_grasp_abort(self):
        ctrl=CrossController('tilt')
        red=np.full((480,640,3),[200,5,3],np.uint8)
        home=np.array([-.203,.0068,-.047,0,0,0,0,-.203,-.525,-.047,0,0,0,0])
        goals=np.array([[[.06,-.458],[.24,-.525]],[[.067,-.414],[.24,.03]],[[.103,-.375],[.245,-.25]]])
        with patch('control43.locate',return_value=goals),patch('control43.detect',return_value=np.zeros((3,2,3))):
            events=[]
            for i in range(36):
                stage,x=ctrl.step([red]*3,home)
                self.assertNotEqual(stage,'close')
                events.extend(ctrl.events)
            self.assertIn('out_of_reach',[e['kind'] for e in events])

    def test_reobserve_unstable(self):
        c=CrossController()
        c.det=[np.zeros((3,2,3)) for _ in range(3)]
        self.assertIsNone(c.observe(0))
        for x in c.det:x[0,0]=[.6,.55,.95]
        self.assertIsNotNone(c.observe(0))
        c.det[0][0,0,0]+=.10
        self.assertIsNone(c.observe(0))

if __name__=='__main__': unittest.main()
