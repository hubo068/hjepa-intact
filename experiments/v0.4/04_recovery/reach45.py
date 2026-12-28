"""Offline-only grasp sweep: clone previous settled poses. No scored episode."""
import json,torch
import numpy as np
from scipy.spatial.transform import Rotation
from moves43 import path,grab,place
from control44 import profile

def run(env,policy,out):
    core=env.unwrapped
    orig=core.scene.env_origins
    sources={}
    for seed,run,i in [(49270,'waypoint',6),(58570,'waypoint',9),(69676,'rules',11)]:
        sources[seed]=next(x['objects'] for x in map(json.loads,(out.parent/('v044_fixed_'+run)/'trace.jsonl').read_text().splitlines()) if x['i']==i and x['q']==4)
    jobs=[(49270,'red',1),(49270,'red',0),(49270,'yellow',0),(49270,'green',1),
          (58570,'red',1),(58570,'yellow',0),(58570,'green',1),(69676,'red',1),(69676,'green',1),(69676,'yellow',0)]
    poses=[(90,0),(90,90),(90,105),(85,90),(75,90),(68,90),(60,90),(55,90),(50,90),(45,90),(52,75),(52,60),
           (52,45),(52,25),(52,0),(45,25),(45,40),(45,50),(45,60),(45,0),(65,0),(60,0),(55,-25),(90,-15)]
    variants=[(*job,pitch,yaw if job[2] else -yaw) for job in jobs for pitch,yaw in poses]
    n=len(variants)
    assert n==core.num_envs
    obs,_=env.reset(seed=49270)
    home=np.stack([obs['policy'][k][0].cpu().numpy() for k in ['follow1_pos','follow2_pos']]).astype(float)
    root=(core.scene['robot'].data.root_pos_w-orig)[0].cpu().numpy()
    for name,b in core.scene.rigid_objects.items():
        v=torch.as_tensor([sources[s][name][:7] for s,*_ in variants],device=core.device,dtype=torch.float32)
        v[:,:3]+=orig
        b.write_root_pose_to_sim(v)
        b.write_root_velocity_to_sim(torch.zeros((n,6),device=core.device))
    tracks=[]
    for seed,c,a,pitch,yaw in variants:
        p=np.array(sources[seed][c+'_brick'][:2])
        p[0]-=.003 if pitch<80 else 0
        relay=c=='red' and a==0
        dest=[.0,-.225] if relay else dict(red=[.21,-.523],yellow=[.21,.023],green=[.208,-.302])[c]
        at=home[a].copy()
        at[6]=4.5
        seq=[('settle',20,at)]+profile(grab(p,pitch,yaw),[35,15,5,10,5,15,5])
        seq+=profile(place(dest,tilt=90 if relay else 65,z=-.203 if relay else -.18),[40,5,5,10,5,10])
        tr=path(home[a],seq)
        v=np.tile(home,(len(tr),1,1))
        v[:,a]=[x for _,x in tr]
        v[:,1-a,-1]=4.5
        tracks.append(v)
    cmds=np.stack(tracks,1)
    act=np.concatenate([cmds[:,:,:,:3]-root,Rotation.from_euler('xyz',cmds[:,:,:,3:6].reshape(-1,3)).as_quat().reshape(len(tr),n,2,4),cmds[:,:,:,6:7]],3)
    xyz=[];hands=[];terms=[]
    (out/'cases.json').write_text(json.dumps(variants))
    for j,action in enumerate(torch.as_tensor(act,dtype=torch.float32,device=core.device).reshape(len(tr),n,16)):
        obs,_,d,t,_=env.step(action)
        terms.append((d|t).cpu().numpy().copy())
        xyz.append(np.stack([(core.scene[k+'_brick'].data.root_pos_w-orig).cpu().numpy() for k in ['red','yellow','green']],1))
        hands.append(np.stack([obs['policy'][k].cpu().numpy().copy() for k in ['follow1_pos','follow2_pos']],1))
        if (j+1)%25==0:print('REACH',j+1)
    np.savez_compressed(out/'reach.npz',cmd=cmds,xyz=xyz,ee=hands,done=terms,stages=[s for s,v in tr])
    print('DONE',len(tr),n,np.sum(terms))
