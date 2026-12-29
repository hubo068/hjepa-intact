"""CPU-only supplement tests. Run on A10 with the project PYTHONPATH."""
import unittest
import numpy as np
from unittest.mock import patch
from clearance58 import Controller,Standard,raise_mm
from report58 import pair,holm,label
from score58 import layer
from timing58 import tcp

class StudyChecks(unittest.TestCase):
    def test_pairs(self):
        a=dict(enumerate([1,1,1,1,0,0]))
        b=dict(enumerate([0,0,0,0,0,0]))
        v=pair(a,b)
        self.assertEqual((v['wins'],v['losses'],v['p']),(4,0,.125))
        self.assertEqual(pair(b,a)['difference'],-v['difference'])
        self.assertEqual(pair(a,a)['p'],1)
        with self.assertRaises(AssertionError):pair(a,{1:1})

    def test_step_down(self):
        p=[dict(p=t) for t in [.5,.01,.013,.75]]
        holm(p)
        np.testing.assert_allclose([d['holm'] for d in p],[1,.04,.04,1])

    def test_no_group_alias(self):
        j=dict(source='Full',time='base',fix='both',edge=True)
        self.assertEqual(label(j),'Wrist')
        self.assertEqual(label(dict(j,clearance=True)),'Clear')
        self.assertEqual(label(dict(j,time='risk')),'Full')
        self.assertEqual(label(dict(j,time='risk',edge=False)),'NoEdge')

    def test_rise(self):
        z=raise_mm(np.arange(51))
        self.assertEqual(z[0],0)
        self.assertEqual(z[-1],0)
        np.testing.assert_allclose(z[20:36],115)
        self.assertLess(abs(np.diff(z)).max(),12.1)
        self.assertTrue((np.diff(z[:21])>=0).all() and (np.diff(z[35:])<=0).all())

    def test_clearance_right_and_left(self):
        obj=object.__new__(Controller)
        obj.j=dict(time='base',fix='both')
        for c in range(3):
            a=int(c!=1)
            for u in range(39,49):
                meta=[dict(active=[dict(c=c,a=a,stage='clear' if u<41 else 'retreat',u=u),
                                   dict(c=(c+1)%3,a=1-a,stage='lift',u=15)])]
                with patch.object(Standard,'act',return_value=(np.zeros((1,5,14)),meta)):
                    out,_=Controller.act(obj,0,None,None)
                ref=np.zeros_like(out)
                if c!=2:ref[0,:,7*a+2]=.001*raise_mm(5*(u-39)+np.arange(1,6))
                np.testing.assert_allclose(out,ref)

    def test_height_decomposition(self):
        prev=np.zeros(14);prev[13]=4.5
        state=prev.copy();state[9]=-.06
        packet=np.tile(state[7:],(5,1));packet[:,2]+=.003
        request=packet.copy();request[:,2]=0.
        raw=np.zeros((5,7));raw[:,2]=.2
        r=dict(raw=packet,after_edge=packet,normalized=raw,origin=tcp(state[7:]),
               edge=dict(profile_mm=np.zeros((5,3))),u=18)
        v=layer(r,request,prev,request,dict(source='Full',edge=True,fix='both'),state,dict(angles=prev[10:13]))
        np.testing.assert_allclose([v[k+'_mm'] for k in ['residual','inherited','correction','projection','down']],
                                   [3,-60,57,0,0],atol=1e-8)

if __name__=='__main__':unittest.main()
