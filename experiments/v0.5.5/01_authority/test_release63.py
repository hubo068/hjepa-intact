"""Coordinate and pairing tests without Isaac Sim or GPU imports."""
import unittest
import numpy as np
from compare63 import paired
from release63 import apply
from auditbase62 import packets, changed


class TestRelease(unittest.TestCase):
    def test_only_prescribed_right_pickup_cells(self):
        x = np.arange(70, dtype=float).reshape(5,14)
        for name,count,steps,axes in [
            ("xyz",15,range(5),range(7,10)), ("rot",15,range(5),range(10,13)),
            ("fifth",6,[4],range(7,13)), ("pose",30,range(5),range(7,13))]:
            raw = -(x[:,7:]+1)
            rec = dict(c=2,u=22,normalized=[],raw=raw.tolist())
            got = apply(name, x, [dict(c=1),rec])
            self.assertEqual(int(changed(got,x).sum()), count)
            expected = x.copy()
            for t in steps:
                for j in axes:
                    expected[t,j] = raw[t,j-7]
            np.testing.assert_array_equal(rec["before_release"], x[:,7:])
            np.testing.assert_array_equal(got, expected)
            np.testing.assert_array_equal(got[:,13], x[:,13])
            np.testing.assert_array_equal(x, np.arange(70).reshape(5,14))

    def test_no_active_actor_and_ambiguous_actor(self):
        x = np.ones((5,14))
        np.testing.assert_array_equal(apply("pose", x, [dict(c=1)]), x)
        with self.assertRaises(RuntimeError):
            apply("xyz", x, [dict(normalized=[])]*2)
        with self.assertRaises(KeyError):
            apply("jaw", x, [])

    def test_packets_preserve_slots(self):
        x = np.arange(10*3*14).reshape(10,3,14)
        out = packets(x)
        self.assertEqual(out.shape, (3,2,5,14))
        for i in range(3):
            np.testing.assert_array_equal(out[i].reshape(10,14), x[:,i])

    def test_layout_is_the_unit(self):
        p = paired([1,0,0,1], [0,1,1,1])
        self.assertEqual((p["wins"],p["losses"],p["ties"]), (2,1,1))
        self.assertEqual(p["changed"], [0,1,2])
        self.assertEqual(p["delta"], .25)
        self.assertEqual(paired([True], [True])["ci"], [0.,0.])
        with self.assertRaises(ValueError):
            paired([1], [1,1])


if __name__ == "__main__":
    unittest.main()
