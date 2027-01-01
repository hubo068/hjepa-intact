"""Guard the one-slot schedule and the recording's step-to-file mapping."""
import unittest
from unittest.mock import patch
import numpy as np

import hl_record as rec
import hl_score


class Recording(unittest.TestCase):
    def test_each_post_step(self):
        self.assertEqual(rec.JOB["seeds"], [182507980])
        self.assertEqual(rec.JOB["variant"], "C")
        actual = [rec.frame_name(q*5+h+1) for q in range(rec.JOB["packets"]) for h in range(5)]
        self.assertEqual(actual, [f"front/{n:04d}.jpg" for n in range(1,591)])
        for n in (0,591):
            with self.assertRaises(ValueError):
                rec.frame_name(n)

    def test_single_slot_conversion(self):
        native = np.zeros((590,1,16))
        native[:,:,[6,14]] = 1.
        cmd = np.zeros((590,1,14))
        base = np.zeros((590,1,3))
        with patch.object(hl_score,"N",1):
            np.testing.assert_array_equal(hl_score._native(native,cmd,base),np.zeros((1,3)))
            native[-1,0,15] = .1
            with self.assertRaises(ValueError):
                hl_score._native(native,cmd,base)
        self.assertEqual(hl_score.N,10)
