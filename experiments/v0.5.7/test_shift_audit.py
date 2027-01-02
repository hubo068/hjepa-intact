"""A correct pose write does not imply a specific displacement after dynamics."""
import unittest

import numpy as np

from shift_audit import movement
from shift_record import EVENT


class Movement(unittest.TestCase):
    def setUp(self):
        self.block = np.zeros((26,10),np.float32)
        self.block[:,6] = 1.
        self.event = dict(EVENT,before=self.block[24,:7].tolist(),requested=[0.,.03,0.,0.,0.,0.,1.])

    def test_post_step_failure_preserved(self):
        self.block[25,1] = .029529
        d = movement(self.event,self.block)
        self.assertFalse(d["post_step_within_tolerance"])
        self.assertAlmostEqual(d["command_mm"][1],30.)
        self.assertAlmostEqual(d["jump_mm"][1],29.529,places=4)

    def test_exact_displacement(self):
        self.block[25,1] = .03
        self.assertTrue(movement(self.event,self.block)["post_step_within_tolerance"])
        self.event["requested"][1] = .029529
        with self.assertRaises(AssertionError):
            movement(self.event,self.block)
