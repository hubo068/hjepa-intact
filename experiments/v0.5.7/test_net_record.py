"""Guards for single-slot inference, evidence timing and dispatch logging."""
import unittest

import numpy as np
import net_record as net


class NetworkRecording(unittest.TestCase):
    def test_fixed(self):
        self.assertEqual(net.base.JOB["variant"], "C")
        self.assertEqual(net.JOB["seeds"], [182507980])
        for k in ("seeds","packets","task","camera"):
            self.assertEqual(net.JOB[k],net.base.JOB[k])
        self.assertEqual(net.JOB["key"], "R12_3072")
        self.assertEqual(set(net.FIELDS), {"ids","skills","goals","prev","views","robot"})

    def test_wrist_timing(self):
        names = [net.wrist_name(q,i) for q in range(4,118) for i in (1,2)]
        self.assertEqual(len(set(names)),228)
        self.assertEqual((names[0],names[-1]),("wrist/0020_1.jpg","wrist/0585_2.jpg"))
        for q,i in ((3,1),(118,1),(4,0)):
            with self.assertRaises(ValueError):
                net.wrist_name(q,i)

    def test_dispatch(self):
        xy = np.arange(8).reshape(2,4)
        flags = [True,False,True]
        self.assertNotIn("dispatch",net.metadata(3,flags,xy))
        log = net.metadata(4,flags,xy)
        flags[0] = False
        self.assertTrue(log["targets"][0])
        self.assertEqual(log["dispatch"]["pick"],[4,5])
        self.assertIsNone(net.metadata(32,flags,xy)["dispatch"]["paper"])
        self.assertEqual(net.metadata(32,[True]*3,xy)["dispatch"]["paper"],[2,3])
        self.assertEqual(net.metadata(60,flags,xy)["dispatch"]["color"],2)
