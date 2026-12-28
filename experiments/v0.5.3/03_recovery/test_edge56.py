"""Synthetic feedback checks and optional replay of old observer-only arrays."""
from pathlib import Path
from io import BytesIO
import csv,json,unittest,zipfile
import numpy as np
from edge56 import EdgeCorrector, RETENTION, DOWN_LIMIT, UP_LIMIT, XY_LIMIT
from score51 import _tcp


def pose(tip,angle,op=4.5):
    roll,pitch,yaw=angle
    axis=np.array([np.cos(pitch)*np.cos(yaw),np.cos(pitch)*np.sin(yaw),-np.sin(pitch)])
    return np.r_[tip-.154*axis,roll,pitch,yaw,op]


def command(target,k,angle=(0,np.pi/2,0)):
    # Synthetic, fixed five-step model packet. No simulated labels or raw
    # applied offsets are passed to the feedback module.
    t=np.arange(1,6)+5*k
    ramp=lambda x,n:(1-np.cos(np.pi*np.clip(x/n,0.,1.)))/2
    height=.062-.058*ramp(t,15)+.058*ramp(t-35,20)
    opening=4.5-2.6*ramp(t-20,10)
    return np.stack([pose(target+[0.,0.,z],angle,g) for z,g in zip(height,opening)])


def synthetic(offset,A=7,angle=(0,np.pi/2,0),decay=RETENTION,ctrl=None):
    """Causal toy actuator used for unit tests only."""
    target=np.array([.09,-.275,-.220])
    tip=target+np.array([.005,-.002,.062])
    if ctrl is None:ctrl=EdgeCorrector()
    archive=[]
    jaw=4.5
    for k in range(16):
        state=np.r_[np.zeros(7),pose(tip,angle,jaw)]
        src=command(target,k,angle)
        before=src.copy()
        out,meta=ctrl.step(state,target,src,A+k,A)
        np.testing.assert_array_equal(before,src)
        np.testing.assert_array_equal(src[:,3:],out[:,3:])
        np.testing.assert_allclose((out[:,:3]-src[:,:3])*1e3,meta['profile_mm'],atol=1.e-10)
        json.dumps(meta,allow_nan=False)
        for j,p in enumerate(_tcp(out)):
            # The synthetic intervention is applied outside the module.
            f=min(1.,(5*k+j+1)/15.) if k<11 else 0.
            tip=decay*tip+(1.-decay)*(p+np.asarray(offset)*.001*f)
            jaw=decay*jaw+(1.-decay)*out[j,6]
        archive.append((meta,(tip-target)*1000))
    return archive


class TestEdge56(unittest.TestCase):
    def test_nominal_trajectory_does_not_trigger(self):
        for A in (7,10):
            for orient in ((0,np.pi/2,0),(.14,1.1,-.86)):
                r=synthetic([0,0,0],A,orient)
                self.assertTrue(all(not d['applied'] for d,v in r))
                self.assertEqual([d['active'] for d,v in r],[False]+[True]*10+[False]*5)

    def test_bias_reduction_at_closure(self):
        # This tests sign, scale and temporal alignment on a toy plant only.
        for A in (7,10):
            for delta in ([17,0,9],[0,-17,9],[-26,0,14],[4,0,23],[10,-12,0]):
                for alpha in (.68,.72,.76):
                    run=synthetic(delta,A,(0.,1.19,-1.225),alpha)
                    pos=run[5][1]
                    self.assertLess(np.linalg.norm(pos[:2]),6.)
                    self.assertTrue(0.<pos[2]<10.)
                    self.assertLess(np.linalg.norm(pos-[0,0,4]),np.linalg.norm(delta))

    def test_capped_smooth_and_frozen(self):
        run=synthetic([-26,11,23])
        p=np.array([d['profile_mm'] for d,v in run])
        self.assertLessEqual(np.linalg.norm(p[:,:,:2],axis=-1).max(),XY_LIMIT+1.e-10)
        self.assertLessEqual(p[:,:,2].max(),UP_LIMIT)
        self.assertGreaterEqual(p[:,:,2].min(),-DOWN_LIMIT)
        self.assertLess(np.linalg.norm(np.diff(p[:11].reshape(-1,3),axis=0),axis=1).max(),4.1)
        np.testing.assert_allclose(p[5:11],np.tile(p[4,-1],(6,5,1)))
        np.testing.assert_array_equal(p[11:],0.)

    def test_reset_and_no_shared_mutable_state(self):
        ctrl=EdgeCorrector()
        synthetic([17,0,9],ctrl=ctrl)
        r=synthetic([0,0,0],A=10,ctrl=ctrl)
        self.assertFalse(any(d['applied'] for d,v in r))
        ctrl=EdgeCorrector()
        other=EdgeCorrector()
        t=np.array([.103,-.20,-.22])
        state=np.r_[np.zeros(7),pose(t+[0.,0.,.062],(0.,np.pi/2,0.))]
        left=np.arange(35).reshape(5,7)/1.e3
        for k in range(4):
            cmd=np.hstack((left,command(t,k)))
            a,da=ctrl.step(state,t,cmd,7+k,7)
            b,db=other.step(state,t,cmd[:,7:],7+k,7)
            np.testing.assert_array_equal(a[:,:7],left)
            np.testing.assert_array_equal(a[:,7:],b)
            self.assertEqual(da,db)
            # External mutations simulate injection after decision.
            cmd[:]=10.;a[:]=12.
        self.assertTrue(da['applied'])
        _,diag=ctrl.step(state,t,command(t,0),0,7)
        self.assertFalse(diag['applied'])

    def test_bad_inputs_and_stale_history(self):
        ctrl=EdgeCorrector()
        t=np.array([.103,-.20,-.22])
        s=np.r_[np.zeros(7),pose(t+[0.,0.,.062],(0.,np.pi/2,0.))]
        cmd=command(t,0)
        for args in [(s,t,cmd,9,7),(s,t,cmd,1,9),(s,t,cmd[:4],7,7),
                     (s,t*np.nan,cmd,7,7),(s[:7],t,cmd,7,7)]:
            with self.assertRaises(ValueError):ctrl.step(*args)
        ctrl.step(s,t,cmd,7,7)
        _,d=ctrl.step(s,t+[0.,.066,0.],cmd,8,7)
        self.assertEqual(d['reason'],'outside_capture')
        self.assertFalse(d['applied'])
        s[-1]=1.9
        _,d=ctrl.step(s,t,cmd,9,7)
        self.assertEqual(d['reason'],'frozen')
        self.assertFalse(d['applied'])

    def test_prior_observer_coordinates(self):
        # This is only a units/interface test on existing training observations.
        # The target detector and original learned commands are not in this
        # archive, so it cannot be used to infer a corrected success rate.
        root=next((Path(b)/'runs/v53b_dev_report' for b in ('.','results') if
                   (Path(b)/'runs/v53b_dev_report/events_train.zip').is_file()),None)
        if root is None:self.skipTest('historical observer archive not installed')
        with (root/'bank.csv').open(encoding='utf8') as f:
            rows=[r for r in csv.DictReader(f) if r['split']=='train']
        seen=[]
        with zipfile.ZipFile(root/'events_train.zip') as store:
            for r in rows:
                with np.load(BytesIO(store.read(r['folder']+'/observer.npz')),allow_pickle=False) as data:
                    measured=data['measured_before']
                    tcp=_tcp(measured[:,7:])*1000
                    obs=data['features']
                    np.testing.assert_allclose(tcp[:,2]+220,obs[:,0],atol=.01)
                    np.testing.assert_allclose(tcp[:,:2],obs[:,27:29],atol=.01)
                    k=int(r['A'])
                    seen.append(tcp[k:k+5,2])
        self.assertEqual(len(seen),28)
        median=np.median(seen,axis=0)
        self.assertTrue(-161<median[0]<-154)
        self.assertTrue(-217<median[-1]<-200)
        self.assertTrue(np.all(np.diff(median)<0))


if __name__=='__main__':unittest.main()
