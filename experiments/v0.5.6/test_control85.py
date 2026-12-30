import unittest
import torch
from live85 import choose
from control85 import ROUTES,GROUPS
from audit85 import MATCHES


class TestPair(unittest.TestCase):
    def test_active_hand(self):
        labels=torch.tensor([[60,42],[0,115],[60,0]])
        script=torch.tensor([[2,4],[0,1],[1,0]])
        learned=torch.tensor([[3,2],[0,2],[3,0]])
        for route in ROUTES:
            _,sk=choose(route,labels,(labels,script),(labels,learned))
            self.assertEqual(sk[0].tolist(),[3 if route[1]=="S" else 2,2 if route[0]=="S" else 4])
            self.assertEqual(sk[1].tolist(),[0,2 if route[2]=="S" else 1])

    def test_only_one_color_changes(self):
        self.assertEqual(len(set(GROUPS)),20)
        for a,b,s,color in MATCHES:
            idx=1 if color=="yellow" else 2
            self.assertEqual([i for i in range(3) if a[i]!=b[i]],[idx])
            self.assertEqual(s,(4+28*idx)*5)
