"""Offline resampling and a bounded open-loop clock check on different random scenes."""
import numpy as np,json
from pathlib import Path
from scipy.spatial.transform import Rotation,Slerp

def build():
    import replay57 as old
    from study51 import digest,save
    root=Path('cache/v054_bridge')
    root.mkdir()
    for task,key in zip(old.TASKS,['fruit','button']):
        ids=old.load(old.SPLIT)[task]['dev'][:6]
        paths=[];stats=[]
        for i in ids:
            s,a,t=old.data(task,i)
            assert np.max(abs(a[:-1]-s[1:]))<1e-6
            assert np.allclose(np.diff(t),.05,atol=2e-5)
            x=np.concatenate([s[:1,:14],a[:-1,:14]])
            # First recorded pose = t0, 19 seconds max. The last unpaired action is excluded.
            tt=np.minimum(np.arange(1,571)/30.,(len(x)-1)*.05)
            grid=np.arange(len(x))*.05
            y=np.stack([np.interp(tt,grid,v) for v in x.T],1)
            for k in (3,10):
                rot=Rotation.from_euler('xyz',x[:,k:k+3])
                y[:,k:k+3]=Slerp(grid,rot)(tt).as_euler('xyz')
            paths.append(y)
            stats.append(dict(episode=i,source_frames=len(x),sampled_s=float(tt[-1]),source_sha=digest(old.files(task,i)[0])))
        np.save(root/(key+'.npy'),np.stack(paths))
        save(root/(key+'.json'),dict(task=task,ids=ids,stats=stats,split=digest(old.SPLIT),sha=digest(root/(key+'.npy'))))
        print(key,ids,[r['sampled_s'] for r in stats])
class Controller:
    def __init__(self,d,j,home,dt,gpu):
        root=d.parent.parent/'cache/v054_bridge'
        k=j['key']
        assert abs(dt-1/30.)<1.e-8
        self.x=np.load(root/(k+'.npy'))
        self.info=json.loads((root/(k+'.json')).read_text())
        self.home=home
        assert self.x.shape==(len(home),570,14)
        for i in range(len(home)):
            for a in (0,7):
                self.x[i,:,a:a+3]+=home[i,a:a+3]
                sl=slice(a+3,a+6)
                self.x[i,:,sl]=(Rotation.from_euler('xyz',self.x[i,:,sl])*Rotation.from_euler('xyz',home[i,sl])).as_euler('xyz')
        np.save(d/'requested.npy',self.x)
    def act(self,q,readings,last):
        u=np.clip(q-4,0,113)
        return self.x[:,5*u:5*u+5], [dict(episode=i,stage='replay') for i in self.info['ids']]
if __name__=='__main__':build()
