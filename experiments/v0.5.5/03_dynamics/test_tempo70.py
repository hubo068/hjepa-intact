import unittest
import torch
from tempo70 import Progress


class Causality(unittest.TestCase):
    def test_color_only(self):
        for mode in ("Observe","Filter"):
            a,b=Progress(mode),Progress(mode)
            for u in (0,4,3,9):
                v=torch.randn(2,2,54)
                x=torch.tensor([[55,109],[0,1]])
                y=torch.where(x>0,x+u,x)
                first=a.update(x,v)
                second=b.update(y,v)
                for p,q in zip(first,second):
                    torch.testing.assert_close(p,q)
                self.assertEqual(first[0][1,0],0)

    def test_hold_skip_reset(self):
        f=Progress("Filter")
        def obs(token,phase):
            logits=torch.zeros(1,1,54)
            logits[0,0,phase]=15.
            return int(f.update(torch.tensor([[token]]),logits)[0][0,0])
        self.assertEqual(obs(7,9),1)
        self.assertEqual(obs(8,0),1)
        self.assertEqual(obs(9,2),3)
        self.assertEqual(obs(10,2),3)
        self.assertEqual(obs(11,0),4)
        self.assertEqual(obs(109,6),109)
        self.assertEqual(obs(0,3),0)


if __name__=="__main__":
    unittest.main()
