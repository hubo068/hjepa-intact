import unittest
import branch120


class TestBranch(unittest.TestCase):
    def test_partition(self):
        self.assertEqual([q+j for q,skip in branch120.starts() for j in range(skip,7)],list(range(113)))

    def test_condition(self):
        import torch
        x=torch.arange(70).reshape(10,7,1)
        out=branch120.exchange(x)
        self.assertTrue(torch.equal(out%7,x%7))
        self.assertFalse((x==out).any())
        self.assertTrue(torch.equal(out[0],x[-1]))
        self.assertRaises(AssertionError,branch120.exchange,x[1:])
