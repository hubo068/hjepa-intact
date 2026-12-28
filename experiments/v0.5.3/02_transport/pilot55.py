"""Re-run all 40 v053 Full pairs with only the independent verifier changed."""
from trial54 import Client54,shift,assess,visual,demo_path,retreat
import os,time,base64,json,cv2
import torch,numpy as np
from bench44 import snapshot,observation
from bench51 import center_sample,Client,sha
from sort04 import detect,interpolate
from features53 import Stream53,acquire
from pick51 import project,CLOCK
from control44 import profile
from moves43 import grab,path
from plan50 import choose_pose
from score51 import _tcp
import verifier55 as ver

def rollout(env,policy,out,j):
    root=out.parent.parent
    read=lambda p:json.loads((root/p).read_text())
    core=env.unwrapped
    n=core.num_envs
    cv2.setNumThreads(1)
    assert n==10 and len(j['seeds'])==n
    v=read('weights/v53b/verifier.json')
    A=j['A']
    L=A+16
    starts=[4,4+L+14]
    ends=[s+L for s in starts]
    assert ends[-1]==j['packets']
    timeline=['approach']*A+CLOCK[8:]
    demo=j['split']=='demo'
    norm=read('artifacts/v01/norm.json')
    os.environ['MODEL54']=j['label']
    child=None if demo else Client54(str(core.device).split(':')[-1],out)
    cfg=dict(**j,hashes={k:sha(root/'src'/k) for k in ('pilot55.py','verifier55.py','trial54.py','study55.py','features53.py','probe54.py')},
        weights=getattr(child,'sha',None),verifier=sha(root/'weights/v53b/verifier.json'),norm_sha=sha(root/'artifacts/v01/norm.json'))
    (out/'config.json').write_text(json.dumps(cfg,indent=1))
    start=time.time()
    tracks=[Stream53(norm) for _ in range(n)]
    frames=[[] for _ in range(n)]
    last,home,warm,teacher,back,base,tgt,seen={},{},{},{},{},{},{},{}
    again=[False]*n
    records=[dict(i=i,seed=s,color=j['colors'][i],case=j['cases'][i],attempts=[]) for i,s in enumerate(j['seeds'])]
    env.reset()
    for i,s in enumerate(j['seeds']):
        obs,_=core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    (out/'initial.json').write_text(json.dumps({k:x.tolist() for k,x in snapshot(core).items()}))
    samples=[]
    action=torch.zeros((5,n,16),device=core.device)
    try:
        with (out/'trace.jsonl').open('x') as trace:
            for q in range(ends[-1]+1):
                meta=snapshot(core)
                batch,slots,logs,cmds=[],[],[],[]
                retry=int(q>=starts[1])
                u=q-starts[retry]
                for i,track in enumerate(tracks):
                    c=j['colors'][i]
                    req=policy.build_model_input(observation(obs,i))
                    vs=[req['views'][k] for k in ('camera_front','camera_left','camera_right')]
                    blobs=[base64.b64decode(z) for z in vs]
                    ims=[cv2.imdecode(np.frombuffer(z,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1] for z in blobs]
                    state=np.concatenate([req['state'][k] for k in ('follow1_pos','follow2_pos')]).astype(float)
                    det=detect(ims[0])
                    frames[i].append(ver.frame(state,det,ims[0],ims[2],c))
                    if demo or i==0 or q%3==0 or q in ends or any(q in (k-3,k-6,k-9) for k in ends):
                        for k,data in enumerate(blobs):(out/f'{i}_{q:03}_{k}.jpg').write_bytes(data)
                    if q in ends and (q==ends[0] or again[i]):
                        scores=ver.predict(v,frames[i][-L-1:])
                        pred=max(scores,key=scores.get)
                        first=q==ends[0]
                        if first:
                            # All demonstrations teach a second pickup. Test retries are verifier-only.
                            again[i]=demo or pred!='held'
                            if again[i]:back[i]=retreat(last[i],home[i])
                        records[i]['attempts'].append(dict(start=q-L,end=q,prob=scores,pred=pred,
                             inject=bool(first and j['cases'][i]=='release'),frames=np.asarray(frames[i][-L-1:]).tolist()))
                    if q==ends[-1]:continue
                    if q==0:
                        h=state.copy();h[[6,13]]=4.5
                        home[i]=h
                        warm[i]=np.hstack([interpolate(x,y,20) for x,y in zip(state.reshape(2,7),h.reshape(2,7))])
                    active=0<=u<L and (not retry or again[i])
                    stage=timeline[u] if active else ('settle' if q<4 else 'back' if again[i] else 'check')
                    data=track.read(q,state,ims,det,stage,c)
                    row=dict(q=q,i=i,stage=stage,obs=state.tolist(),color=c,arm=1,det=det.tolist(),
                             objects={k:z[i].tolist() for k,z in meta.items()},events=[])
                    cmd=warm[i][q*5:(q+1)*5].copy() if q<4 else np.tile(last[i],(5,1))
                    if q>=ends[0] and q<starts[1] and again[i]:
                        cmd[:,7:]=back[i][q-ends[0]]
                    if active:
                        if u in (0,3):
                            new=visual(track,c,u)
                            seen[i]=int(new is not None)
                            if u==0 and not retry:
                                base[i]=new if new is not None else np.array([.09,-.26,-.22])
                                tgt[i]=None
                            if new is not None and (u==0 or tgt[i] is None or np.linalg.norm(new-tgt[i])<=.080):
                                tgt[i]=new
                            elif new is not None:seen[i]=0
                            if demo and tgt[i] is not None:
                                teacher[i]=(u,demo_path(track.det,c,tgt[i],last[i],A-u))
                        if tgt[i] is not None:
                            inp={k:np.asarray(data[k]).tolist() for k in ('zstate','anchor','prev','x')}
                            inp.update(q=q,u=u,retry=retry,A=A,color=c,state=state.tolist(),base=base[i].tolist(),
                                       visible=seen[i],target=tgt[i].tolist())
                            row['input']=inp
                            if demo:
                                off,traj=teacher[i]
                                cmd[:,7:]=traj[u-off]
                            else:
                                slots.append(i);batch.append(dict(**inp,rgb=vs))
                        else:row['events'].append('unseen')
                    cmds.append(cmd)
                    logs.append(row)
                if q==ends[-1]:break
                if batch:
                    pred=child.batch(batch)
                    for k,i in enumerate(slots):
                        cmds[i][:,7:]=pred['arm_cmd'][k]
                        for key in ('origin','raw','unclipped_origin'):
                            if key in pred:logs[i][key]=pred[key][k]
                for i,(cmd,row) in enumerate(zip(cmds,logs)):
                    row['policy_cmd']=cmd.tolist()
                    if not retry and A+12<=u<A+16 and j['cases'][i]=='release':
                        cmd[:,13]=4.5
                        row['events'].append('forced_release')
                    if q>=4:
                        row['requested']=cmd.tolist()
                        cmd,effects=project(last[i],cmd)
                        row['safety']=effects
                    assert np.isfinite(cmd).all()
                    last[i]=cmd[-1].copy()
                    action[:,i]=policy._response_to_action_chunk({'follow1_pos':cmd[:,:7],'follow2_pos':cmd[:,7:]},core,core.device)
                    print(json.dumps(dict(**row,sent=cmd.tolist()),allow_nan=False,separators=(',',':')),file=trace)
                trace.flush()
                if q%10==0 or q==ends[0]:print('PACKET',q,round(time.time()-start,1),'retry',sum(again),flush=True)
                shift(core,j,q)
                for act in action:
                    obs,_,term,timed,_=env.step(act)
                    if (term|timed).any().item():raise RuntimeError(('unexpected automatic reset',q,(term|timed).tolist()))
                    samples.append(center_sample(core).cpu().numpy())
    finally:
        if child:child.close()
    x=np.stack(samples)
    centers=x[:,:,:,:3]+x[:,:,:,3:]
    measured=np.stack(env.actual)
    assert len(measured)==len(x)==ends[-1]*5
    np.save(out/'brick_xyz.npy',x[:,:,:,:3])
    np.save(out/'centers.npy',centers)
    np.save(out/'measured.npy',measured)
    for i,r in enumerate(records):
        for att in r['attempts']:
            att.update(assess(centers[:,i],r['color'],att['start'],att['end'],measured[:,i]))
    (out/'results.json').write_text(json.dumps(records,indent=1,allow_nan=False))
    print('DONE',time.time()-start,flush=True)
