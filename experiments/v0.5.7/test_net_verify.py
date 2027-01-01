"""Reproduce promotion when warmup precision differs from the live last-command buffer."""
import unittest
import numpy as np

import net_verify
import pick51


class ExactProjection(unittest.TestCase):
    def test_buffer(self):
        baseline = pick51.project
        last = np.array([-.17,0.,0.,0.,0.,0.,4.5, -.17,-.35,0.,0.,0.,0.,4.5])
        request = np.tile(last,(5,1))
        request[:,6] = 4.497150242398493
        sent = baseline(last.astype(np.float32),request)[0]
        self.assertGreater(abs(baseline(last,request)[0]-sent).max(),1.e-7)
        with net_verify.runtime_projection():
            np.testing.assert_array_equal(pick51.project(last,request)[0],sent)
        self.assertIs(pick51.project,baseline)

    def test_changed_command_rejected(self):
        last = np.array([-.17,0.,0.,0.,0.,0.,4.5, -.17,-.35,0.,0.,0.,0.,4.5])
        request = np.tile(last,(590,1))
        sent = request.astype(np.float32).astype(float)
        self.assertEqual(net_verify.compare(request,sent)["after"],0.)
        sent[-1,6] += 1.e-7
        with self.assertRaises(AssertionError):
            net_verify.compare(request,sent)
