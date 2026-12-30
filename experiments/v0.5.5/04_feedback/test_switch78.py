import unittest
import torch
from switch74 import Observer,SPAN
from switch78 import Switch78


class SwitchTest(unittest.TestCase):
    def test_dispatch_and_no_clock(self):
        torch.manual_seed(7801)
        a=Switch78.__new__(Switch78)
        b=Switch78.__new__(Switch78)
        a.net=b.net=Observer().eval()
        a.reset()
        b.reset()
        a.net.sd.fill_(1.)
        prev=torch.randn(3,5,14)
        robot=torch.randn(3,5,28)
        goal=torch.randn(3,2,4)
        for i in range(5):
            raw=torch.tensor([[55,1],[0,109],[55,0]])
            altered=torch.where(raw>0,raw+52-i,raw)
            p,u=a.update(robot,prev,raw,goal)
            q,s=b.update(robot,prev,altered,goal)
            self.assertTrue(torch.equal(p,q) and torch.equal(u,s))
            if not i:
                self.assertTrue(torch.equal(p,raw))
                self.assertTrue(torch.equal(u,(raw>0).long()))
        new=torch.tensor([[55,109],[0,1],[0,0]])
        idx,skill=a.update(robot,prev,new,goal)
        self.assertEqual(idx[0,1].item(),109)
        self.assertEqual(skill[0,1].item(),1)
