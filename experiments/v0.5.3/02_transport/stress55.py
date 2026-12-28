"""Additional developmental support only. Passive separation after a weak closure.
Run separate first attempts. No airborne opening command or mid-flight teleport.
"""
from pathlib import Path
import time,json,sys
import numpy as np
from study51 import save,digest
from audit54 import measure,save_rows
from audit55 import loss_metrics
from score51 import _tcp
from verifier55 import predict
W=[2.255,2.270,2.280,2.295,2.310]
PLAN=Path('logs/v53w_plan.json')
def read(p):return json.loads(Path(p).read_text())

def make():
    plan=read('logs/v53b_plan.json')
    jobs=[]
    for j in plan['jobs']:
        if j['split']!='dev':continue
        assert not set(j['seeds'])&set(plan['split']['test'])
        panel=int(j['name'].split('_')[-2])
        bias=[[0,0,0] if i<5 else [0,0,7] for i in range(10)]
        jobs.append(dict(j,name=j['name'].replace('v53b_dev','v53w_dev'),
            cases=['weak']*10,bias=bias,deltas=[[0.,0.]]*10,packets=4+j['A']+26,
            grip=[W[(i+panel)%5] for i in range(10)]))
    assert len(jobs)==20
    save(PLAN,dict(start=time.ctime(),jobs=jobs,root=digest('logs/v53b_plan.json'),
        reason='Sparse passive separations in initial development episodes. Additional first attempts only, 80 train and 20 validation layouts with same two approach speeds. Grip floors fixed before first weak attempts; secondary only. Main held-out jobs unchanged.',
        grip=W,split={k:plan['split'][k] for k in ('train','val')},
        criterion='Cap closing travel at the assigned raw setting and keep it unchanged after closure. No airborne release. Mark as induced weak grip, never pool with clean incidence.',
        calibration=digest('runs/v044_grip/grip.npz')))

def rollout(env,policy,out,j):
    # Only temporarily patch the two injection hooks while the isolated
    # collection batch runs. Restore and assert originals before the main panel.
    import trial55 as trial
    project,decide=trial.project,trial.decide
    assert j['name'].startswith('v53w_dev_') and j['split']=='dev'
    n=10
    steps=[0]
    def constrained(last,cmd):
        i=steps[0]%n
        q=4+steps[0]//n
        steps[0]+=1
        cmd=cmd.copy()
        if q>=4+j['A']+4:cmd[:,13]=np.maximum(cmd[:,13],j['grip'][i])
        if q>=4+j['A']+6:cmd[:,13]=j['grip'][i]
        return project(last,cmd)
    def observe(*args):return 'accept',None
    try:
        trial.project,trial.decide=constrained,observe
        trial.rollout(env,policy,out,dict(j,packets=4+2*(j['A']+26)+14))
    finally:trial.project,trial.decide=project,decide
    assert project is trial.project and decide is trial.decide and steps[0]==n*(j['packets']-4)
    save(out/'collection.json',dict(policy='first attempt only, accept field denotes forced stop for data collection',
            code=digest(Path(__file__)),plan=digest(out.parent.parent/PLAN),actual_packets=j['packets']))

def audited(j):
    root=Path('runs',j['name'])
    meta=read(root/'collection.json')
    assert meta['actual_packets']==j['packets'] and meta['plan']==digest(PLAN)
    poses=np.load(root/'measured.npy')
    centers=np.load(root/'centers.npy')
    setups=read(root/'config.json')
    assert setups['weights']==digest('weights/v053/Full_601.pt') and setups['verifier']==digest('weights/v53b/verifier.json')
    assert len(poses)==len(centers)==j['packets']*5
    rows=read(root/'results.json')
    model=read('weights/v53b/verifier.json')
    seq=[[] for _ in rows]
    with (root/'trace.jsonl').open() as f:
        for x in map(json.loads,f):seq[x['i']].append(x)
    for i,r in enumerate(rows):
        assert r['seed']==j['seeds'][i] and r['color']==j['colors'][i]
        a,=r['attempts'];s,e=a['start'],a['end'];c=r['color']
        assert (s,e)==(4,j['packets'])
        sent=np.array([x['sent'] for x in seq[i]]).reshape(-1,14)
        np.testing.assert_allclose(sent[5*(s+j['A']+6):,13],j['grip'][i],atol=1.e-6)
        assert np.all(sent[5*(s+j['A']+4):,13]>=j['grip'][i]-1.e-6)
        panel=measure(poses[:,i],centers[:,i],c,s,e)
        assert panel['proxy']==a['truth'] and panel['strict']==a['ok']
        np.testing.assert_allclose(list(predict(model,a['frames']).values()),list(a['prob'].values()))
        info=loss_metrics(poses[:,i],centers[:,i],c,sent,s,e)
        before=measure(poses[:,i],centers[:,i],c,s,e-10)['strict']
        yield r,dict(run=j['name'],slot=i,seed=r['seed'],color=c,A=j['A'],grip=j['grip'][i],z_mm=j['bias'][i][2],
            held_before=before,transfer_loss=before and info['unforced_loss'],truth=a['truth'],pred=a['pred'],
            att_ok=a['ok'],**info)
if __name__=='__main__':make()
