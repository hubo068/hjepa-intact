import unittest
from unittest.mock import patch
import torch
import policy112 as p
from fit112 import margin


class TestSpatial(unittest.TestCase):
    def test_physical_affine(self):
        x={"prev":torch.randn(4,5,14),"robot":torch.randn(4,5,28),
           "ids":torch.zeros(4,2,dtype=torch.long),"goals":torch.randn(4,2,4)}
        o=p.origin(x).expand(-1,5,-1)
        with patch.object(p.ds,"hand25",side_effect=AssertionError):
            torch.testing.assert_close(p.reference(x,0.,None),o)
        beta=torch.randn(2,163,5,35)
        torch.testing.assert_close(p.reference(x,.125,beta),.5*(p.ds.hand25(x,beta)+o))

    def test_causal_relative(self):
        head=p.Spatial().eval()
        a=torch.tensor([[0,1]])
        g=torch.randn(1,2,4)
        h=torch.randn(1,2,7)
        self.assertEqual(head(a,a,g,h,True).shape,(1,5,14))
        self.assertTrue((head(a,a,g,h,True)==0).all())
        with torch.no_grad():head.net[-1].bias.view(5,21)[:,14:16]=1
        y=head(a,a,g,h,True)
        h[:,:,:2]+=.1
        torch.testing.assert_close(y,head(a,a,g+.1,h,True))
        self.assertTrue((y[:,:,:7]==0).all())
        self.assertFalse(torch.equal(y,head(a,a,g,h,False)))

    def test_margin_direction_and_crossing(self):
        y=torch.zeros(1,5,14)
        y[:,:,7]=.1
        y.requires_grad_(True)
        h=y[:,0].detach().view(1,2,7)
        gap=margin(y,h)
        gap.backward()
        self.assertTrue((y.grad[:,:,0]>0).all() and (y.grad[:,:,7]<0).all())
        far=y.detach()*2
        self.assertEqual(float(margin(far,far[:,0].reshape(1,2,7))),0.)
        far[:,2,7]=-.2
        self.assertGreater(float(margin(far,far[:,0].reshape(1,2,7))),0.)

    def test_no_future(self):
        self.assertRaises(ValueError,p.Relative.predict_packet,None,{"object_future":1})
