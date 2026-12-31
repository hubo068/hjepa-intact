import unittest
try:
    import torch
except ModuleNotFoundError:
    torch=None


@unittest.skipIf(torch is None,"A10 torch")
class Reference(unittest.TestCase):
    def test_policy(self):
        from policy107 import origin,attenuate,ds,key
        x=dict(prev=torch.rand(3,5,14),robot=torch.rand(3,5,28))
        ref=torch.rand(3,5,14)
        y=origin(x)
        for j in range(14):
            old=x["prev"] if j%7>2 else x["robot"]
            torch.testing.assert_close(y[:,0,j],old[:,-1,j]*ds.SCALE[j])
        for n,w in (("G6",1.),("G6Half",.5),("G6Zero",0.)):
            self.assertEqual(key(n,3072),"G6_3072")
            torch.testing.assert_close(attenuate(x,ref,n),w*ref+(1-w)*y)
