"""Additional negative controls for fixed-clock and target-relative priors.
No access to simulation test outputs. Same camera point and safety filters.
"""
from pathlib import Path
import numpy as np
import json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from space53 import action_label,decode
from study51 import save,digest
from study53 import done
import subprocess

TAG='v052p_ref'

def train():
    d=np.load('cache/v052p/train.npz')
    ref=Path('weights/v052p/reference.npz')
    if ref.exists():raise FileExistsError(ref)
    assert digest('cache/v052p/train.npz')==json.loads(Path('cache/v052p/metadata.json').read_text())['files']['train.npz']
    ids=d['seed']
    assert np.array_equal(d['q'].reshape(-1,24),np.tile(np.arange(4,28),(len(ids)//24,1)))
    y=action_label(d['y'],d['target']).reshape(-1,24,5,7)
    np.savez(ref,mean=y.mean(0),trajectories=y,color=d['color'][::24],target=d['target'][::24],seed=ids[::24])
    plan=json.loads(Path('logs/v052p_plan.json').read_text())
    jobs=[]
    assert set(ids).isdisjoint(plan['split']['test'])
    for label in ('Mean','Nearest'):
        for j in plan['jobs']:
            if j['split']=='test' and j['label']=='Full':
                jobs.append(dict(j,name=j['name'].replace('v052p_test_Full',TAG+'_test_'+label),
                    label=label,method=label))
    save(Path('logs')/(TAG+'_start.json'),dict(split=plan['split'],jobs=jobs,sha=digest(ref),
        original=digest('logs/v052p_plan.json'),time=time.ctime(),
        description='Mean is a single unconditioned target-relative motion template, Nearest replays the same-colour trajectory nearest to the locked visual estimate. No live pose prediction. Added supplemental comparisons, excluded from the primary family.'))

class Replay:
    def __init__(self,device,out):
        self.key=os.environ['MODEL53']
        root=Path(os.environ['PROJECT'])
        cfg=json.loads((root/'logs'/(TAG+'_start.json')).read_text())
        path=root/'weights/v052p/reference.npz'
        self.sha=digest(path)
        assert self.sha==cfg['sha'] and self.key in ('Mean','Nearest')
        self.w=dict(np.load(path,allow_pickle=False))
    def batch(self,batch):
        raw=[]
        for r in batch:
            q=r['q']-4
            if self.key=='Mean':cmd=self.w['mean'][q]
            else:
                mask=np.flatnonzero(self.w['color']==r['color'])
                dist=np.linalg.norm(self.w['target'][mask,:2]-np.array(r['target'])[:2],axis=1)
                j=mask[dist.argmin()]
                cmd=self.w['trajectories'][j,q]
            raw.append(cmd)
        return dict(raw=np.stack(raw).tolist(),arm_cmd=decode(np.stack(raw),np.array([r['target'] for r in batch])).tolist())
    def close(self):pass

def lane(g):
    time.sleep(13*g)
    name=TAG+'_lane'+str(g)
    with (Path('logs')/(name+'.launcher')).open('x') as f:
        subprocess.run(['bash','src/templates53.sh'],env=dict(os.environ,STUDY_TAG=TAG,GPU43=str(g),RUN=name),
                       stdout=f,stderr=subprocess.STDOUT,check=True)

def dispatch():
    for _ in range(1200):
        flag=Path('logs/v052p_run.exit')
        if flag.is_file():
            assert flag.read_text().strip()=='0'
            break
        if Path('logs/v052p_stop').exists():raise RuntimeError('primary run failed')
        time.sleep(4)
    else:raise TimeoutError()
    time.sleep(8)
    jobs=json.loads(Path('logs',TAG+'_start.json').read_text())['jobs']
    with ThreadPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
    assert all(done(j) for j in jobs)
    print('REFERENCES_OK',time.ctime())
if __name__=='__main__':
    if sys.argv[1]=='prepare':train()
    elif sys.argv[1]=='run':dispatch()
    else:raise ValueError(sys.argv[1])
