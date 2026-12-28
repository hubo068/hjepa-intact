"""Controlled contact trials. No force impulse or forced release during lifting or carrying."""
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from moves43 import path,grab,place

def run(env,policy,out):
    core=env.unwrapped
    cases=[(z,g) for z in [-.216,-.205,-.200,-.198,-.196,-.194,-.192,-.19] for g in [1.9,2.1,2.2,2.25,2.28,2.30,2.31,2.32,2.33,2.34,2.36,2.4]]
    n=len(cases)
    assert core.num_envs==n
    obs,_=env.reset(seed=43)
    orig=core.scene.env_origins
    home=np.stack([obs['policy'][k][0].cpu().numpy() for k in ['follow1_pos','follow2_pos']]).astype(float)
    src=json.loads((out.parent/'views04_20261227_01/seed_43.json').read_text())['20']
    for name,b in core.scene.rigid_objects.items():
        x=torch.as_tensor(np.tile(src[name][:7],(n,1)),dtype=torch.float32,device=core.device)
        x[:,:3]+=orig
        b.write_root_pose_to_sim(x)
        b.write_root_velocity_to_sim(torch.zeros((n,6),device=core.device))
    root=(core.scene['robot'].data.root_pos_w-orig)[0].cpu().numpy()
    print('SLIP TEST',n)
    seq=[]
    for z,g in cases:
        p=home[1].copy()
        p[-1]=4.5
        steps=grab([.060,-.459],90,105,z,4.5,g,25)
        steps+=place([.211,-.525],close=g,carry=20)[:2]
        times=[25,15,5,10,5,15,5,20,5]
        tr=path(home[1],[('settle',20,p)]+[(s,t,v) for (s,_,v),t in zip(steps,times)])
        ref=np.tile(home,(len(tr),1,1))
        ref[:,1]=[x for _,x in tr]
        seq.append(ref)
    cmds=np.stack(seq,1)
    a=np.concatenate([cmds[:,:,:,:3]-root,Rotation.from_euler('xyz',cmds[:,:,:,3:6].reshape(-1,3)).as_quat().reshape(len(tr),n,2,4),cmds[:,:,:,6:7]],3)
    h=[];ee=[];done=[]
    for j,action in enumerate(torch.as_tensor(a,dtype=torch.float32,device=core.device).reshape(len(tr),n,16)):
        obs,_,d,t,_=env.step(action)
        done.append((d|t).cpu().numpy())
        ee.append(obs['policy']['follow2_pos'].cpu().numpy().copy())
        h.append((core.scene['red_brick'].data.root_pos_w-orig).cpu().numpy())
    x=np.array(h)
    z=(x[:,:,2]-x[19,:,2])*1000
    np.savez_compressed(out/'grip.npz',cases=cases,xyz=x,ee=ee,done=done,stages=[s for s,_ in tr],cmd=cmds)
    tokens=[]
    for i,(height,g) in enumerate(cases):
        rise=z[79:120,i].max()
        if rise>=20 and np.min(z[79+np.argmax(z[79:120,i]):,i])<12:
            tokens.append([height,g,round(float(rise),1),int(np.argmax(z[:,i]))+1])
    print('DROPPED',tokens)
    print('COMPLETE',np.sum(done))
