import unittest
import numpy as np
from opening79 import during_open


class TestOpening(unittest.TestCase):
    def test_disjoint(self):
        r=dict(requested="open",kind="no_failure_evidence",usable=False,
               observation=dict(separated=True,slip=False,first_separation=126,first_proof=105))
        jaw=np.minimum(np.arange(30)*.3+2,4.5)
        gap=np.full(30,60.)
        sent=np.full(30,4.5)
        self.assertTrue(during_open(r,sent,jaw,gap))
        self.assertFalse(during_open(r,sent,jaw.clip(max=3.9),gap))
        self.assertFalse(during_open(r,sent,np.full(30,4.5),gap))
        self.assertFalse(during_open(r,sent,jaw,gap*0))
        self.assertFalse(during_open(r,sent*0,jaw,gap))
        self.assertFalse(during_open(dict(r,kind="wide_open"),sent,jaw,gap))
        self.assertFalse(during_open(dict(r,requested="none"),sent,jaw,gap))
        for k,v in (("first_proof",None),("first_separation",118),("first_separation",131),
                    ("slip",True),("separated",False)):
            self.assertFalse(during_open(dict(r,observation={**r["observation"],k:v}),sent,jaw,gap))
