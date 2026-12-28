"""Follow just one frozen decision online, without restoring or rewinding."""
from trial56 import (Client55,center_sample,sha,snapshot,observation,detect,interpolate,project,
    CLOCK,shift,assess,Stream53,_tcp,V,relift,reset_move,transit,relocalize,input_row,EdgeCorrector,
    os,time,base64,cv2,np,json,torch,write)
from vote56 import Selector
def rollout(env,policy,out,j):
    root=out.parent.parent
    read=lambda p:json.loads((root/p).read_text())
    core=env.unwrapped
    n=core.num_envs
    cv2.setNumThreads(1)
    assert n==len(j['seeds'])==10
    test=True
    vf='weights/v53b/adapted.json'
    model=read(vf)
    select=Selector(root)
    ctrls=[EdgeCorrector() for _ in range(n)]
    g='Joint'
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
    cfg=dict(**j,hashes={k:sha(root/'src'/k) for k in ('live56.py','edge56.py','trial56.py','verifier55.py','worker55.py','warm56.py','vote56.py','value56.py',
            'recovery55.py','trial54.py','net54.py','features53.py')},weights=child.sha,verifier=sha(root/vf),
            recovery=sha(root/'runs/v53d_fit/summary.json'),norm_sha=sha(root/'artifacts/v01/norm.json'))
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
                        pred=select(rc['attempts'][0],h,A)
                        pick=next(p for p in pred[j['system']] if p['sd']==601)
                        act=pick['action']
                        rc.update(action=act,policy=pick,hidden=h,votes=pred)
                        if act=='lift':back[i]=relift(last[i])
                        elif act!='accept':back[i]=reset_move(last[i],home[i],act)
                        if act!='accept':cmds[i][:,7:]=back[i][0]
                    write(out/'decisions.json',records)
                    if all(r['action']=='accept' for r in records):break
                if q==end+10 and not any(r['action'] in ('relocate','search') for r in records):break
                if batch:
                    pred=child.batch(batch)
                    for k,i in enumerate(slots):
                        cmd=cmds[i]
                        cmd[:,7:]=pred['arm_cmd'][k]
                        for key in ('origin','raw','unclipped_origin'):logs[i][key]=pred[key][k]
                        cmds[i],logs[i]['edge']=ctrls[i].step(np.array(logs[i]['obs']),tgt[i].copy(),cmd,u,A)
                        cmd=cmds[i]
                        if not retry and A<=u<A+11:
                            # Simulator-side grasp offset, ramped during descent. No second-attempt bias.
                            f=np.minimum(1.,(np.arange(1,6)+5*(u-A))/15.)[:,None]
                            cmd[:,7:10]+=f*np.array(j['bias'][i])*.001
                            logs[i]['bias_mm']=j['bias'][i]
                for i,(cmd,row) in enumerate(zip(cmds,logs)):
                    if not retry and A+4<=u<L and j['grip'][i]:
                        floor=j['grip'][i]
                        cmd[:,13]=np.maximum(cmd[:,13],floor) if u<A+6 else floor
                        row['grip_floor']=floor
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
        start=end*5
        stop=r['attempts'][-1]['end']*5
        h=_tcp(measured[start-1:stop,i,7:])
        r.update(steps=stop-start,mm=float(1000*np.linalg.norm(np.diff(h,axis=0),axis=1).sum()))
    (out/'results.json').write_text(json.dumps(records,indent=1,allow_nan=False))
    print('DONE',time.monotonic()-tic,flush=True)
