import unittest
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from margin67 import axis, features
from assess67 import native_error, earliest


class TransferChecks(unittest.TestCase):
    def test_axis_at_identity_and_pi(self):
        r = torch.tensor([[0.,0.,0.],[3.141592,0.,0.],[0.,.85,-.13]],requires_grad=True)
        v = axis(r)
        np.testing.assert_allclose(v.detach(),Rotation.from_rotvec(r.detach()).as_matrix()[:,:,0],atol=1.e-6)
        v.sum().backward()
        self.assertTrue(torch.isfinite(r.grad).all())

    def test_symmetric_shoulder_frames(self):
        t = torch.tensor([[.1,.4,-.1,.1,.7,.4],[.1,-.2,-.1,.1,.7,.4]])
        bases = torch.tensor([[-.3,.3,-.1],[-.3,-.3,-.1]])
        left,right = features(t,bases)
        torch.testing.assert_close(left,right)

    def test_native_layout(self):
        cmd = np.random.default_rng(121).normal(size=(10,3,5,14))
        root = np.array([-.32,-.26,-.23])*np.ones((15,10,3))
        n = np.zeros((15,10,2,8))
        s = cmd.transpose(1,2,0,3).reshape(15,10,2,7)
        n[...,:3] = s[...,:3]-root[:,:,None,:]
        n[...,3:7] = Rotation.from_euler("xyz",s[...,3:6].reshape(-1,3)).as_quat().reshape(15,10,2,4)
        n[...,7] = s[...,6]
        np.testing.assert_allclose(native_error(n,cmd,root),0.,atol=1.e-8)
        n[13,5,1,2] += .008
        self.assertAlmostEqual(native_error(n,cmd,root)[0],8.)
        self.assertEqual(earliest([False,True,False],371),372)


if __name__=="__main__":
    unittest.main()
