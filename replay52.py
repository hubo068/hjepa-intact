"""Supplementary teacher-forced, one-packet check at the actual 30 Hz clock.
Use only held-out successful segments from the old geometric policy.
No simulation, tuning or checkpoint selection. Compare with that policy's recorded
commands, not its next measured robot positions. No future actions are inputs.
"""
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import json
from train import seed
from policy import Agent,restore
from fit04 import BASE
from audit import ROOT,OUT,load
from train52 import simulation,verify_cache,sha,load52
from skillfit50 import predict,masked
from bridge51 import to_world,resample51
from score51 import _tcp
from audit51 import table,save
from scipy.spatial.transform import Rotation

@torch.inference_mode()
def main():
    seed()
    fit=load(ROOT/'runs/v052_fit/summary.json')
    sims=simulation(ROOT/'cache/v052_sim')
    verify_cache(ROOT/'cache/v052_sim',sims,load(ROOT/'runs/v050_skill/skillfit.json'))
    val=sims['val']
    src=np.load(ROOT/'cache/v052_sim/val.npz')
    norm=load(OUT/'norm.json')['action']
    traces={}
    for job in sorted(set(s.split('/')[0] for s in src['source'])):
        traces[job]={(r['i'],5*r['q']):r for r in map(json.loads,(ROOT/'runs'/job/'trace.jsonl').open())}
    homes=[]
    starts=[]
    ref=[]
    for i,name in enumerate(src['source']):
        job,slot=name.split('/')
        rec=traces[job][int(slot),int(src['frame'][i])]
        assert rec['arm']==src['arm'][i] and rec['color']==src['color'][i]
        homes.append(traces[job][int(slot),0]['obs'])
        starts.append(rec['obs'])
        ref.append(rec['sent'])
    n=len(ref)
    ix=np.arange(n)
    arm=src['arm'].astype(int)
    def active(arr):
        return np.asarray(arr).reshape(n,-1,2,7)[ix,-1,arm,:]
    ref=active(ref)
    init=active(starts)
    def diff(a,b):
        return np.linalg.norm(a-b,axis=1)*1000
    def point_err(a,b):return diff(_tcp(a),_tcp(b))
    def orientation(a,b):
        return np.rad2deg((Rotation.from_euler('xyz',a[:,3:6])*Rotation.from_euler('xyz',b[:,3:6]).inv()).magnitude())
    baseline=point_err(init,ref)
    model=restore(Agent,BASE/'intact').eval()
    z,p,q,x=[torch.as_tensor(val[k],device='cuda') for k in ('z','anchor','prev','x')]
    stage=src['stage']
    age=np.rint(src['x'][:,148]*30).astype(int)
    masks={'all':np.ones(n,dtype=bool),'approach':stage==0,'first':(stage==0)&(age==0),
           'grasp':stage==1,'lift':stage==2,'right_red_first':(stage==0)&(age==0)&(arm==1)&(src['color']==0),
           'right_green_first':(stage==0)&(age==0)&(arm==1)&(src['color']==2)}
    first=np.zeros(n,dtype=bool)
    for s in np.unique(src['seed']):
        idx=np.flatnonzero(src['seed']==s)
        first[idx[np.argmin(src['frame'][idx])]]=True
    masks['first_available']=first
    masks['opening_q4']=(src['frame']==20)&(arm==1)&(stage==0)
    masks['approach_age_ge2']=(stage==0)&(age>=2)
    answer=[]
    for g in ['label_resampling','T0','T1','T2','T3','T4','BC0','BC',
              'T0_history','T0_task','T3_history','T3_task','BC_history','BC_task']:
        if g=='label_resampling':
            mu=src['y']
        else:
            k=g.split('_')[0]+'_601'
            path=ROOT/'weights/v052_fit'/(k+'.pt')
            assert sha(path)==fit['metrics'][k]['sha256']
            net,method=load52(model.control,path)
            net.eval()
            inp=torch.as_tensor(masked(val['x'],g.split('_')[1]),device='cuda') if '_' in g else x
            mu=predict(net,method,model.control,z,p,q,inp).float().cpu().numpy()
        raw=[to_world(cmd,h) for cmd,h in zip(mu*norm['std']+norm['mean'],homes)]
        world=np.array([resample51(v,cmd) for cmd,v in zip(raw,starts)])
        no_resample=point_err(active(raw),ref)
        out=active(world)
        wrist=diff(out[:,:3],ref[:,:3])
        tcp=point_err(out,ref)
        err=orientation(out,ref)
        jaw=np.abs(out[:,6]-ref[:,6])
        for key,sel in masks.items():
            if not sel.any():continue
            mean=lambda a:float(np.mean(a[sel]))
            item=dict(model=g,segment=key,n=int(sel.sum()),tcp_mm=mean(tcp),wrist_mm=mean(wrist),
                      rotation_deg=mean(err),jaw_mae=mean(jaw),hold_tcp_mm=mean(baseline),unretimed_tcp_mm=mean(no_resample),
                      predicted_travel_mm=mean(point_err(init,out)),
                      p90_tcp_mm=float(np.percentile(tcp[sel],90)),better_than_hold=mean(tcp<baseline))
            answer.append(item)
            if key=='all':print(g,'tcp',round(item['tcp_mm'],3),'vs hold',round(item['hold_tcp_mm'],3),flush=True)
    assert len(answer)>40
    table('replay30',answer)
    save('replay30.json',answer)
if __name__=='__main__':main()
