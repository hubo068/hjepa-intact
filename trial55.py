"""Official sort_blocks carry experiment. Decision path never reads physics labels."""
import time,json,base64,os,cv2
import torch
import numpy as np
from bench51 import Client,center_sample,sha
from bench44 import snapshot,observation
from sort04 import detect,interpolate
from pick51 import CLOCK,project
from trial54 import shift,assess,visual,retreat
from features53 import Stream53,acquire
from score51 import _tcp
import verifier55 as V
import recovery55 as R

class Client55(Client):
    program='worker55.py'

def relift(cmd):
    a=cmd[7:].copy()
    b=a.copy()
    b[2]+=np.clip(-.154-_tcp(a[None])[0,2],0,.079)
    return np.vstack([interpolate(a,b,20),np.tile(b,(30,1))]).reshape(10,5,7)

def reset_move(cmd,home,action):
    if action=='relocate':return retreat(cmd,home)
    # High retreat clears the front view earlier, allowing a six-frame search.
    assert action=='search'
    a=cmd[7:].copy()
    b=a.copy();b[6]=4.5
    h=b.copy();h[2]+=.086
    return np.vstack([interpolate(a,b,10),interpolate(b,h,10),interpolate(h,home[7:],25),
                      np.tile(home[7:],(25,1))]).reshape(14,5,7)

def transit(last,lower):
    """Matched transport stimulus in all arms. Keep the last chosen jaw command."""
    a=last[7:].copy()
    x,y,z=_tcp(a[None])[0]
    side=1 if y<-.34 else -1
    # Lower reach load on the outward segment. Approximately 20 cm in 40 steps.
    b=a.copy();b[:2]+=[-.078,side*.060]
    c=a.copy();c[:2]+=[-.012,side*.12]
    if lower:c[2]+=np.clip(-.210-z,-.086,0.)
    return np.vstack([interpolate(a,b,20),interpolate(b,c,20),np.tile(c,(10,1))]).reshape(10,5,7)

def relocalize(track,c,u,A,current,search):
    if u==A:
        # Only this observation is after a possible final-approach shift.
        p=acquire(track.det[-1:],c)
        if p is None or current is None or not .025<=np.linalg.norm(p-current)<=.080:return None
    elif search and u==0:
        seen=[acquire([d],c) for d in track.det[-6:]]
        good=[v for v in seen if v is not None and .008<v[0]<.18 and -.61<v[1]<.08]
        p=np.median(good,axis=0) if good else None
    else:p=visual(track,c,u)
    if p is None or not (.008<p[0]<.18 and -.61<p[1]<.08):return None
    if u==3 and current is not None and np.linalg.norm(p-current)>.08:return None
    return p

def decide(j,net,attempt,h):
    prob,seq=attempt['prob'],attempt['frames']
    kind=attempt['pred']
    if j['label']=='Develop':
        # No physics labels in demonstration collection. The teacher acts on predictions.
        return dict(held='accept',descent='lift',miss='relocate',slip='search')[kind],None
    if j['label']=='Fixed':return ('accept' if kind=='held' else 'relocate'),None
    scores=R.predict(net,prob,seq,h)
    return max(scores,key=scores.get),scores

def input_row(q,u,A,r,c,state,data,base,goal,seen):
    d={k:np.asarray(data[k]).tolist() for k in ('zstate','anchor','prev','x')}
    d.update(q=q,u=u,retry=r,A=A,color=c,state=state.tolist(),base=base.tolist(),visible=seen,target=goal.tolist())
    return d

def rollout(env,policy,out,j):
    root=out.parent.parent
    read=lambda p:json.loads((root/p).read_text())
    core=env.unwrapped
    n=core.num_envs
    cv2.setNumThreads(1)
    assert n==len(j['seeds'])==10
    test=j['split']=='test'
    vf='weights/v53b/'+('adapted' if test else 'verifier')+'.json'
    model=read(vf)
    g=j['label']
    name='Obs' if g=='Obs' else 'Joint'
    rf=f"weights/v53b/{name}_{j['sd']}.json"
    net=read(rf) if test and g!='Fixed' else None
    A=j['A']
    L=A+26
    end=4+L
    retry_start=end+14
    total=retry_start+L
    assert total==j['packets']
    timeline=['approach']*A+CLOCK[8:]+['carry']*10
    norm=read('artifacts/v01/norm.json')
    os.environ.update(GROUP55=g,SD55=str(j['sd']))
    child=Client55(str(core.device).split(':')[-1],out)
    cfg=dict(**j,hashes={k:sha(root/'src'/k) for k in ('trial55.py','verifier55.py','worker55.py','study55.py',
            'recovery55.py','trial54.py','net54.py','features53.py')},weights=child.sha,verifier=sha(root/vf),
            recovery=sha(root/rf) if net else None,norm_sha=sha(root/'artifacts/v01/norm.json'))
    (out/'config.json').write_text(json.dumps(cfg,indent=1))
    tracks=[Stream53(norm) for _ in range(n)]
    frames=[[] for _ in range(n)]
    last,home,warm,back,base,tgt,seen,carry={},{},{},{},{},{},{},{}
    records=[dict(i=i,seed=s,color=j['colors'][i],case=j['cases'][i],attempts=[],action=None) for i,s in enumerate(j['seeds'])]
    env.reset()
    for i,s in enumerate(j['seeds']):
        obs,_=core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    (out/'initial.json').write_text(json.dumps({k:x.tolist() for k,x in snapshot(core).items()}))
    samples=[]
    action=torch.zeros((5,n,16),device=core.device)
    tic=time.monotonic()
    try:
        with (out/'trace.jsonl').open('x') as trace:
            for q in range(total+1):
                if q==4:
                    (out/'settled.json').write_text(json.dumps({k:x.tolist() for k,x in snapshot(core).items()}))
                batch,slots,logs,cmds,shadow=[],[],[],[],[]
                retry=int(q>=retry_start)
                u=q-(retry_start if retry else 4)
                stop=(q==total)
                for i,track in enumerate(tracks):
                    rc=records[i]
                    c=rc['color'];act=rc['action']
                    done=q>end and (act=='accept' or (act=='lift' and q>end+10))
                    cmd=np.tile(last[i],(5,1)) if q else None
                    if done:
                        logs.append(dict(q=q,i=i,stage='finished',color=c,events=[]))
                        cmds.append(cmd)
                        continue
                    req=policy.build_model_input(observation(obs,i))
                    vs=[req['views'][k] for k in ('camera_front','camera_left','camera_right')]
                    blobs=[base64.b64decode(z) for z in vs]
                    ims=[cv2.imdecode(np.frombuffer(z,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1] for z in blobs]
                    state=np.concatenate([req['state'][k] for k in ('follow1_pos','follow2_pos')]).astype(float)
                    det=detect(ims[0])
                    frames[i].append(V.frame(state,det,ims[0],ims[2],c).tolist())
                    observed_end=q in (end,total) or (act=='lift' and q==end+10)
                    if not test or observed_end or q%4==0 or u in (A,A+4,A+11,A+16):
                        for k,data in enumerate(blobs):
                            if not test or k!=1:(out/f'{i}_{q:03}_{k}.jpg').write_bytes(data)
                    if observed_end:
                        start=4 if q==end else end if act=='lift' else retry_start
                        hist=frames[i][start:q+1]
                        assert len(hist)==q-start+1
                        scores=V.predict(model,hist)
                        rc['attempts'].append(dict(start=start,end=q,prob=scores,pred=max(scores,key=scores.get),frames=hist))
                    if q==total:continue
                    if q==0:
                        h=state.copy();h[[6,13]]=4.5
                        home[i]=h
                        warm[i]=np.hstack([interpolate(x,y,20) for x,y in zip(state.reshape(2,7),h.reshape(2,7))])
                    if q<4:cmd=warm[i][q*5:(q+1)*5].copy()
                    active=0<=u<L
                    stage=timeline[u] if active else ('settle' if q<4 else 'check' if q==end else 'lift' if act=='lift' else 'back')
                    data=track.read(q,state,ims,det,stage,c)
                    row=dict(q=q,i=i,stage=stage,obs=state.tolist(),color=c,det=det.tolist(),events=[])
                    if q==end:
                        inp=input_row(q,A+15,A,0,c,state,data,base[i],tgt[i],seen[i])
                        shadow.append(dict(**inp,rgb=vs,shadow=True))
                        row['shadow_input']=inp
                    elif end<q<retry_start and act in ('relocate','search','lift') and not observed_end:
                        cmd[:,7:]=back[i][q-end]
                    elif active and u<A+16:
                        if u in (0,3,A):
                            fresh=relocalize(track,c,u,A,tgt.get(i),act=='search')
                            if u==0 and not retry:
                                base[i]=fresh if fresh is not None else np.array([.09,-.26,-.22])
                                tgt[i]=base[i].copy()
                            if u!=A:seen[i]=int(fresh is not None)
                            if fresh is not None:
                                if u==A:row['events'].append('visual_recheck')
                                tgt[i]=fresh
                                seen[i]=1
                        inp=input_row(q,u,A,retry,c,state,data,base[i],tgt[i],seen[i])
                        row['input']=inp
                        slots.append(i);batch.append(dict(**inp,rgb=vs))
                    elif active:
                        if u==A+16:carry[i]=transit(last[i],not retry and rc['case']=='low')
                        cmd[:,7:]=carry[i][u-A-16]
                    cmds.append(cmd);logs.append(row)
                if stop:break
                if shadow:
                    obsref=child.batch(shadow)
                    assert len(shadow)==n and obsref['refsha']==sha(root/'weights/v053/Full_601.pt')
                    for i,rc in enumerate(records):
                        h=obsref['hidden'][i]
                        act,p=decide(j,net,rc['attempts'][0],h)
                        rc.update(action=act,policy=p,hidden=h)
                        if act=='lift':back[i]=relift(last[i])
                        elif act!='accept':back[i]=reset_move(last[i],home[i],act)
                        if act!='accept':cmds[i][:,7:]=back[i][0]
                    if all(r['action']=='accept' for r in records):break
                if q==end+10 and not any(r['action'] in ('relocate','search') for r in records):break
                if batch:
                    pred=child.batch(batch)
                    for k,i in enumerate(slots):
                        cmd=cmds[i]
                        cmd[:,7:]=pred['arm_cmd'][k]
                        for key in ('origin','raw','unclipped_origin'):logs[i][key]=pred[key][k]
                        if not retry and A<=u<A+11:
                            # Simulator-side grasp offset, ramped during descent. No second-attempt bias.
                            f=np.minimum(1.,(np.arange(1,6)+5*(u-A))/15.)[:,None]
                            cmd[:,7:10]+=f*np.array(j['bias'][i])*.001
                            logs[i]['bias_mm']=j['bias'][i]
                for i,(cmd,row) in enumerate(zip(cmds,logs)):
                    row['requested']=cmd.tolist()
                    if q>=4:
                        cmd,effects=project(last[i],cmd)
                        row['safety']=effects
                    assert np.isfinite(cmd).all()
                    last[i]=cmd[-1].copy()
                    action[:,i]=policy._response_to_action_chunk({'follow1_pos':cmd[:,:7],'follow2_pos':cmd[:,7:]},core,core.device)
                    print(json.dumps(dict(**row,sent=cmd.tolist()),allow_nan=False,separators=(',',':')),file=trace)
                trace.flush()
                if q%10==0 or q==end:print('PACKET',q,round(time.monotonic()-tic,1),[r['action'] for r in records] if q==end else '',flush=True)
                shift(core,j,q)
                for cmd in action:
                    obs,_,term,timed,_=env.step(cmd)
                    if (term|timed).any().item():raise RuntimeError(('unexpected automatic reset',q,(term|timed).tolist()))
                    samples.append(center_sample(core).cpu().numpy())
    finally:child.close()
    x=np.stack(samples)
    centers=x[:,:,:,:3]+x[:,:,:,3:]
    measured=np.stack(env.actual)
    assert len(measured)==len(x)
    np.save(out/'brick_xyz.npy',x[:,:,:,:3])
    np.save(out/'centers.npy',centers)
    np.save(out/'measured.npy',measured)
    for i,r in enumerate(records):
        for att in r['attempts']:
            att.update(assess(centers[:,i],r['color'],att['start'],att['end'],measured[:,i]))
    (out/'results.json').write_text(json.dumps(records,indent=1,allow_nan=False))
    print('DONE',time.monotonic()-tic,flush=True)
