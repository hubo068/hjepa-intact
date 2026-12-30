import unittest
import torch
from policy72 import Feedback,VAR,LOSSES,GROUPS
from net65 import INPUT


class FeedbackTest(unittest.TestCase):
    def test_measured(self):
        d=dict(robot=torch.randn(2,5,28),prev=torch.randn(2,5,14),views=torch.randn(2,3,384),
               ids=torch.ones(2,2,dtype=torch.long),skills=torch.ones(2,2,dtype=torch.long),
               goals=torch.zeros(2,2,4))
        for k,(mix,measured) in VAR.items():
            net=Feedback(k,"Split")
            net.beta.fill_(.1)
            y,raw,z,h,ref=net(**d)
            x=d["prev"][:,-1:]*net.scale
            if measured:
                for a in [0,7]:
                    x[:,:,a:a+3]=d["robot"][:,-1:,a:a+3]*net.scale[a:a+3]
            expected=mix*.1+(1-mix)*x.expand(-1,5,-1)
            torch.testing.assert_close(ref,expected)
            torch.testing.assert_close(y,expected+raw*net.unit)
            self.assertEqual(y.shape,(2,5,14))

    def test_masks(self):
        for key in GROUPS:
            m=Feedback("Hand25",key)
            self.assertEqual(tuple(map(int,LOSSES[key])),(m.forward_term,m.objects,m.inverse_term))
