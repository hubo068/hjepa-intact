"""V0.5.2 held-out trials. No calls to the geometric pick planner.
The policy reads only camera views and current robot states. Physical object
poses are written for offline auditing and do not enter inference.
"""
import os,base64,json,cv2,time
from pathlib import Path
import torch
import numpy as np
from bench44 import snapshot,observation
from bench51 import center_sample,Client,sha
from pick51 import project,CLOCK
from sort04 import detect,interpolate
from features53 import Stream53
from space53 import guard,tools

class Infer(Client):
    program='worker53.py'

def rollout(env,policy,out,j,inference=Infer):
    cv2.setNumThreads(1)
    root=out.parent.parent
    core=env.unwrapped
    tag=j['label']
    assert j['split']=='test' and tag not in ('Old','Geo')
    n=len(j['seeds'])
    assert n==10 and core.num_envs==n and j['packets']==28 and j['arm']==1
    req_color=j['color']
    actual=2-req_color if tag=='Swap' else req_color
    device=str(core.device).split(':')[-1]
    os.environ['MODEL53']='Full' if tag=='Hold' else tag
    start=time.monotonic()
    child=inference(device,out)
    cfg=dict(**j,hashes={p.name:sha(p) for p in (root/'src').glob('*53.py')},
       norm_sha=sha(root/'artifacts/v01/norm.json'),weights=child.sha,requested=req_color,
       executed_goal=actual,model='Full' if tag in ('Guard','Swap','Hold') else tag)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    norm=json.loads((root/'artifacts/v01/norm.json').read_text())
    trackers=[Stream53(norm) for _ in range(n)]
    warm={}
    last={}
    latch=[False]*n
    pins={}
    env.reset()
    for i,s in enumerate(j['seeds']):
        obs,_=core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    init=snapshot(core)
    (out/'initial.json').write_text(json.dumps({k:v.tolist() for k,v in init.items()}))
    samples=[]
    action=torch.zeros((5,n,16),device=core.device)
    try:
        with (out/'trace.jsonl').open('x') as trace:
            for q in range(28):
                stage='settle' if q<4 else CLOCK[q-4]
                metas=snapshot(core)
                batch=[]
                ids=[]
                records=[]
                for i,t in enumerate(trackers):
                    req=policy.build_model_input(observation(obs,i))
                    views=[req['views'][k] for k in ('camera_front','camera_left','camera_right')]
                    jpg=[base64.b64decode(v) for v in views]
                    ims=[cv2.imdecode(np.frombuffer(v,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1] for v in jpg]
                    if q in (0,4) or q%3==0 or i==0:
                        for cam,data in enumerate(jpg):(out/f'{i}_{q:03}_{cam}.jpg').write_bytes(data)
                    state=np.concatenate([req['state'][k] for k in ('follow1_pos','follow2_pos')]).astype(float)
                    det=detect(ims[0])
                    vals=t.read(q,state,ims,det,stage,actual)
                    row=dict(q=q,i=i,stage=stage,obs=state.tolist(),color=actual,arm=1,requested_color=req_color,
                             det=det.tolist(),events=[],objects={k:v[i].tolist() for k,v in metas.items()})
                    if q==0:
                        b=state.reshape(2,7).copy()
                        end=b.copy()
                        end[:,6]=4.5
                        warm[i]=np.hstack([interpolate(x,y,20) for x,y in zip(b,end)])
                    if q<4:cmd=warm[i][5*q:5*q+5].copy()
                    else:
                        cmd=np.tile(last[i],(5,1))
                        if vals['target'] is not None:
                            payload={k:v.tolist() for k,v in vals.items()}
                            row.update(target=payload['target'],x=payload['x'])
                            batch.append(dict(**payload,state=state.tolist(),rgb=views,q=q,color=actual))
                            ids.append(i)
                        else:row['events'].append(dict(kind='not_visible'))
                    records.append((state,row,cmd))
                if batch:
                    outdata=child.batch(batch)
                    for b,i in enumerate(ids):
                        state,row,cmd=records[i]
                        cmd[:,7:]=outdata['arm_cmd'][b]
                        row.update(raw=outdata['raw'][b],pre_guard=cmd.tolist())
                        if tag=='Guard':
                            cmd,latch[i],gap,nedit=guard(cmd,state,np.asarray(row['target']),latch[i])
                            row.update(guarded=nedit,latched=latch[i],visual_gap=gap)
                        if tag=='Hold' and q>=23:
                            hand=tools(state[7:])
                            t0=np.asarray(row['target'])
                            if q==23 and np.linalg.norm(hand[:2]-t0[:2])<=.030 and hand[2]-t0[2]>=.030 and state[13]<=2.45:
                                # Hold measured pose, retaining the last commanded jaw, only during the check interval.
                                pins[i]=np.r_[state[7:13],last[i][13]]
                            row['pinned']=i in pins
                            if i in pins:cmd[:,7:]=pins[i]
                        row['requested']=cmd.tolist()
                        cmd,why=project(last[i],cmd)
                        row['safety']=why
                        records[i]=(state,row,cmd)
                for i,(_,row,cmd) in enumerate(records):
                    assert cmd.shape==(5,14) and np.isfinite(cmd).all()
                    last[i]=cmd[-1].copy()
                    action[:,i]=policy._response_to_action_chunk({'follow1_pos':cmd[:,:7],'follow2_pos':cmd[:,7:]},core,core.device)
                    print(json.dumps(dict(**row,sent=cmd.tolist()),allow_nan=False,separators=(',',':')),file=trace)
                trace.flush()
                if q%10==0:print('PACKET',q,round(time.monotonic()-start,1),len(batch),flush=True)
                for act in action:
                    obs,_,done,timed,_=env.step(act)
                    if (done|timed).any().item():raise RuntimeError('Unexpected reset before scoring')
                    samples.append(center_sample(core).cpu().numpy())
    finally:child.close()
    data=np.stack(samples)
    np.save(out/'brick_xyz.npy',data[:,:,:,:3])
    np.save(out/'centers.npy',data[:,:,:,:3]+data[:,:,:,3:])
    results=[dict(seed=s,i=i,steps=len(data),arm=1,probe=True,target=req_color) for i,s in enumerate(j['seeds'])]
    (out/'results.json').write_text(json.dumps(results,indent=2))
    print('COMPLETE',tag,time.monotonic()-start,flush=True)
