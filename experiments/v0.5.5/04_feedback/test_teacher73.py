"""Isolated synthetic checks. No training layout or test sample accessed."""
import json
import unittest
from importlib.util import find_spec

import numpy as np

from teacher73 import conditions,instruction,distort,CLEAR,RETRY,END,START
from collect73 import diagnose,teach_mask,decisions,load


class CorrectionTests(unittest.TestCase):
    def test_conditions(self):
        for i in range(8):
            cases=conditions(i)
            self.assertEqual(len(cases),10)
            self.assertEqual(set(c for c,k in cases),{0,1,2})
            self.assertEqual([k for c,k in cases].count("none"),1)
        with self.assertRaises(ValueError):
            conditions(8)
        with self.assertRaises(AssertionError):
            load(["screen0"])

    def test_causal_reset(self):
        for c in range(3):
            rows=[]
            a=int(c!=1)
            for q in range(118):
                ids,skills=instruction(q,c,True)
                rows.append(dict(q=q,meta=dict(ids=ids.tolist(),skills=skills.tolist(),
                        goals=np.zeros((2,4)).tolist(),c=c,case="none",injected=False)))
            ids,s,g=decisions(rows,(c,"none"))
            self.assertEqual(ids[0,a],ids[RETRY-START,a])
            self.assertEqual(s[CLEAR-START,a],4)
            np.testing.assert_array_equal(ids[RETRY-START:END-START,a],np.arange(1,55)+54*c)
            self.assertFalse(ids[:,1-a].any())
            self.assertFalse(ids[END-START:].any())
            rows[41]["meta"]["ids"][a]+=1
            with self.assertRaises(AssertionError):
                decisions(rows,(c,"none"))

    def scene(self,mode,recovered=True):
        # identity orientation + 154 mm offset => hand exactly over the block
        arm=np.zeros((590,14))
        arm[:,7]=-.154
        arm[:,9]=.020
        arm[:,13]=4.5
        obj=np.zeros((590,13))
        obj[:,6]=1.
        paper=np.zeros((590,13))
        paper[:,0]=.2
        arm[90:150,9]=.08
        arm[90:150,13]=1.9
        if mode!="high":
            obj[90:120,2]=.06
        if mode=="open":
            arm[120:150,13]=4.5
        elif mode=="weak":
            arm[120:150,13]=3.06
        if recovered:
            arm[270:330,13]=1.9
            arm[270:330,9]=.08
            obj[270:330,2]=.06
            obj[270:330,0]=np.linspace(0,.2,60)
            arm[270:330,7]=obj[270:330,0]-.154
        return diagnose(arm,obj,paper,arm,0,mode,True,True)

    def test_single_recovered_transfer(self):
        for case,kind in (("high","empty"),("weak","closed_slip"),("open","wide_open")):
            row=self.scene(case)
            self.assertEqual(row["kind"],kind)
            self.assertTrue(row["realized"])
            self.assertTrue(row["independent"]["event"])
            row.update(home=True,placed=True,near=0)
            json.dumps(row,allow_nan=False)
            good=teach_mask(row,0)
            self.assertFalse(good[:CLEAR-START].any())
            self.assertTrue(good[CLEAR-START:END-START,1].all())
            self.assertFalse(good[END-START:].any())
            self.assertFalse(good[:,0].any())
            self.assertFalse(teach_mask(dict(row,visible_retry=False),0).any())
            self.assertFalse(teach_mask(dict(row,near=1),0).any())
            # Never let a transfer from attempt 1 certify attempt 2.
            self.assertFalse(self.scene(case,False)["independent"]["event"])

    def test_command_boundary(self):
        cmd=np.zeros((5,7))
        self.assertFalse(distort(cmd,23,"weak"))
        self.assertTrue(distort(cmd,24,"weak"))
        self.assertTrue((cmd[:,6]==3.06).all())
        self.assertFalse(distort(cmd,CLEAR,"open"))

    @unittest.skipUnless(find_spec("scipy") and find_spec("cv2"),"A10-only visual geometry stack")
    def test_packet_geometry(self):
        from teacher73 import program,lift_clear
        home=np.array([-.2,-.5,.1,0.,0.,0.,4.5])
        for c in range(3):
            hand=home.copy()
            if c==1:
                hand[1]=.02
            pick=np.array([.08,hand[1]])
            paper=np.array([.226,hand[1]])
            motion=program(hand,hand,c,pick,paper,[])
            self.assertEqual(motion.shape,(54,5,7))
            self.assertEqual(lift_clear(motion[22,-1],hand).shape,(10,5,7))
            self.assertTrue(distort(motion[12],START+12,"high"))
            self.assertTrue(np.isfinite(motion).all())


if __name__=="__main__":
    unittest.main()
