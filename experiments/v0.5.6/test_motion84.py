import unittest
import torch
from policy84 import Motion,observed,tokens


class TestMotion84(unittest.TestCase):
    @staticmethod
    def batch():
        torch.manual_seed(27)
        return dict(robot=torch.randn(4,5,28),prev=torch.randn(4,5,14),views=torch.randn(4,3,384),
                    goals=torch.randn(4,2,4),ids=torch.tensor([[55,1],[57,113],[0,0],[0,4]]),
                    skills=torch.tensor([[1,1],[1,1],[0,0],[0,1]]))

    def test_clock_blind_and_no_reference(self):
        x=self.batch()
        for name in ("Event0","PriorEvent","Event25"):
            m=Motion(name).eval()
            m.beta.normal_()
            y=m(**x)[0]
            if name!="Event25":m.beta.zero_()
            changed=dict(x,ids=x["ids"]+20*(x["ids"]>0),skills=4*(x["ids"]>0).long())
            torch.testing.assert_close(y,m(**changed)[0],rtol=0,atol=0)
            self.assertEqual(tuple(y.shape),(4,5,14))

    def test_motion_observations(self):
        x=self.batch()
        m=Motion("Hand").eval()
        y=m(**x)[4]
        prev=x["prev"][:,-1]*m.scale
        actual=x["robot"][:,-1,:14]*m.scale
        target=torch.where(m.xyz_only.bool(),actual,prev)
        torch.testing.assert_close(y,target[:,None].expand(-1,5,-1))
        torch.testing.assert_close(Motion("Command")(**x)[4],prev[:,None].expand(-1,5,-1))

    def test_no_dispatch_identity_in_progress(self):
        x=self.batch()
        m=Motion("Event25").eval()
        index,u,_=m.condition84(**x)
        j,k,_=m.condition84(**dict(x,ids=torch.where(x["ids"]>0,1,x["ids"])))
        self.assertTrue(torch.equal((index-1)%54,(j-1)%54))
        self.assertTrue(torch.equal(u,k))
        self.assertTrue(torch.equal(u>0,x["ids"]>0))
