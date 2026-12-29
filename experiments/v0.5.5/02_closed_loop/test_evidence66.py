import unittest
import numpy as np
from evidence66 import uninterrupted


class HoldTests(unittest.TestCase):
    def test_proof_timestamp_end_inclusive(self):
        self.assertTrue(uninterrupted(95, 91, np.ones(30, bool)))
        self.assertFalse(uninterrupted(96, 91, np.ones(30, bool)))
        self.assertFalse(uninterrupted(None, 91, np.ones(90, bool)))
        with self.assertRaises(ValueError):
            uninterrupted(94, 91, np.ones(90, bool))

    def test_early_loss_cannot_be_erased(self):
        s = np.ones(90, bool)
        s[20] = False
        self.assertFalse(uninterrupted(95, 91, s))
        self.assertTrue(uninterrupted(120, 91, s))
        s[89] = False
        self.assertFalse(uninterrupted(120, 91, s))


if __name__ == "__main__":
    unittest.main()
