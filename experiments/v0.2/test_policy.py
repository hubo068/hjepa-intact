import unittest
import torch

from policy import BC, indices, history, errors, Frames


class PolicyTests(unittest.TestCase):
    def test_motion_without_expert_actions(self):
        from observe import Observations
        data = Observations.__new__(Observations)
        data.anchor = torch.arange(87.).view(-1,1).expand(-1,14)
        data.raw_zero = torch.full((14,),-9.)
        _,data.clock = indices([40,47],35,"cpu")
        hist = data.prev(torch.tensor([0,4,5,40,44,45]))
        self.assertTrue((hist[[0,1,3,4]]==-9).all())
        self.assertEqual(hist[2,:,0].tolist(),[1,2,3,4,5])
        self.assertEqual(hist[5,:,0].tolist(),[41,42,43,44,45])

    def test_no_crossing_and_history(self):
        data = Frames.__new__(Frames)
        data.action = torch.arange(87.).view(-1,1).expand(-1,14)
        data.raw_zero = torch.full((14,),-9.)
        data.obs = torch.arange(0,36,5)
        data.steps = torch.arange(5)
        start,data.clock = indices([40,47],35,"cpu")
        self.assertEqual(start.tolist(),[*range(5),*range(40,52)])
        obs,actions,prev = data.clip(torch.tensor([0,3,40,51]))
        self.assertEqual(obs[-1].tolist(),list(range(51,87,5)))
        self.assertEqual(actions[-1,-1,:,0].tolist(),list(range(81,86)))
        self.assertTrue((prev[[0,2],0]==-9).all())
        self.assertEqual(prev[1,0,:,0].tolist(),[-9,-9,0,1,2])
        self.assertEqual(prev[3,0,:,0].tolist(),list(range(46,51)))
        torch.testing.assert_close(prev[:,1:],actions[:,:-1])
        with self.assertRaises(ValueError):
            indices([35],35,"cpu")

    def test_evaluation_units(self):
        y = torch.zeros(3,5,14)
        p = torch.ones_like(y)
        p[:,:,[3,4,5,10,11,12]] *= 2*torch.pi
        m = errors(p,y,torch.ones(14))
        self.assertEqual(m["xyz_mae"],1.)
        self.assertLess(m["rpy_mae"],1e-6)
        self.assertEqual(m["grip_mae"],1.)

    def test_fusion_independent_in_time(self):
        net = BC().eval()
        with torch.no_grad():
            v = torch.randn(2,8,3,384)
            s = torch.randn(2,8,14)
            z = net.encoder(v,s)
            v[:,3:] = torch.randn_like(v[:,3:])
            torch.testing.assert_close(net.encoder(v,s)[:,:3],z[:,:3])
            self.assertEqual(net(v[:,0],s[:,0],s[:,0]).shape,(2,5,14))
