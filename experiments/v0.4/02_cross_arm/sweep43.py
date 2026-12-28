"""Parallel, given-point diagnostics. Cloned settled poses only here, never in scored runs."""
import json,os
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from moves43 import grab,place,path
from pathlib import Path

def run(env,policy,out):
    core=env.unwrapped
    origins=core.scene.env_origins
    n=len(origins)
    seed=43
    obs,_=env.reset(seed=seed)
    home=np.stack([obs['policy'][k][0].cpu().numpy() for k in ['follow1_pos','follow2_pos']]).astype(float)
    root=(core.scene['robot'].data.root_pos_w-origins)[0].cpu().numpy()
    assert np.max(np.abs(core.scene['robot'].data.root_quat_w[0].cpu().numpy()-[0,0,0,1]))<1e-4
    source=json.loads((Path(os.environ['PROJECT'])/'runs/views04_20261227_01/seed_43.json').read_text())['20']
    variants=[]
    # Remove only already sorted neighbours from the pick site for approach tests.
    for pitch,yaw in [(90,0),(52,0),(56,0),(55,-5),(55,-15),(60,-75),(55,-75),(58,-60),(52,-45),(60,-90),(56,-90),(48,12)]:
        for clear in (1,2):
            variants.append(('yellow',0,pitch,yaw,clear,-.216,4.5))
    for yaw in (90,100,107,115):
        for z in (-.216,-.212):
            variants.append(('red',1,90,yaw,0,z,4.5))
    for yaw in (0,90,110,135):
        variants.append(('green',1,90,yaw,0,-.215,4.5))
    for yaw in (0,15,90,105):
        variants.append(('yellow',1,90,yaw,2,-.216,4.5))
    assert n==len(variants)
    print('SWEEP',n,'home',home,'root',root,flush=True)
    for name,body in core.scene.rigid_objects.items():
        x=np.tile(source[name][:7],(n,1))
        for i,(_,_,_,_,clear,_,_) in enumerate(variants):
            if clear and name=='red_brick' or clear==2 and name=='green_brick':
                paper='pink_paper' if name=='red_brick' else 'green_paper'
                x[i,:3]=[*source[paper][:2],-.232]
        v=torch.as_tensor(x,dtype=torch.float32,device=core.device)
        v[:,:3]+=origins
        body.write_root_pose_to_sim(v)
        body.write_root_velocity_to_sim(torch.zeros((n,6),device=core.device))
    tracks=[]
    for color,arm,pitch,yaw,clear,z,op in variants:
        p=np.array(source[color+'_brick'][:2])
        if arm==0 and yaw>-20:p[0]-=.003
        d=dict(yellow=[.207,.02] if not arm else [.00,-.259],green=[.208,-.30],red=[.208,-.52])[color]
        a=home[arm].copy()
        a[6]=op
        seq=[('settle',15,a)]+grab(p,pitch,yaw,z,op)+place(d,tilt=90 if arm and color=='yellow' else 65,carry=40)
        tr=path(home[arm],seq)
        x=np.tile(home,(len(tr),1,1))
        x[:,arm]=np.array([v for k,v in tr])
        tracks.append(x)
    cmds=np.stack(tracks,axis=1)
    action=np.concatenate([cmds[:,:,:,:3]-root,R.from_euler('xyz',cmds[:,:,:,3:6].reshape(-1,3)).as_quat().reshape(len(tr),n,2,4),cmds[:,:,:,6:7]],axis=3)
    action=torch.as_tensor(action,dtype=torch.float32,device=core.device).reshape(len(tr),n,16)
    hands=[]; objects=[]; terms=[]
    for j,a in enumerate(action):
        obs,_,done,timed,_=env.step(a)
        terms.append((done|timed).cpu().numpy().copy())
        hands.append(np.stack([obs['policy'][k].cpu().numpy().copy() for k in ['follow1_pos','follow2_pos']],axis=1))
        objects.append(np.stack([(core.scene[c+'_brick'].data.root_pos_w-origins).cpu().numpy() for c in ('red','yellow','green')],1))
        if (j+1)%5:continue
        stage=tr[j][0]
        if j<len(tr)-1 and tr[j+1][0]==stage:continue
        print('PHASE',j+1,stage,'resets',np.sum(terms),flush=True)
        if stage in ['align','check','free','clear']:
            for i,(color,arm,pitch,yaw,clear,z,op) in enumerate(variants):
                k=['red','yellow','green'].index(color)
                p=objects[-1][i,k]
                err=np.linalg.norm(hands[-1][i,arm,:3]-cmds[j,i,arm,:3])
                print('CASE',stage,i,color,pitch,yaw,clear,round(z*1e3),'err',round(err*1e3,2),'xyz',np.round(1000*p,1).tolist())
        np.savez_compressed(out/'sweep.npz',cmd=cmds[:j+1],ee=hands,xyz=objects,done=terms,stages=[t[0] for t in tr[:j+1]])
        (out/'cases.json').write_text(json.dumps(variants))
