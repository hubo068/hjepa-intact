"""Official sort_blocks. Separate sensor and audit paths. Fork all slots, including positives."""
import json,os,time,base64,copy
import torch,numpy as np,cv2
from trial55 import (Client55,center_sample,sha,snapshot,observation,detect,interpolate,project,
    CLOCK,shift,assess,Stream53,_tcp,V,R,relift,reset_move,transit,relocalize,input_row)
from fork56 import Fork
from edge56 import EdgeCorrector

def write(p,data):
    with p.open('x') as f:json.dump(data,f,allow_nan=False)
def read(p):return json.loads(p.read_text())

def rollout(env,policy,out,j):
    root=out.parent.parent
    core=env.unwrapped
    cv2.setNumThreads(1)
    n=core.num_envs
    assert len(j['seeds'])==n==10
    A=j['A']; L=A+26; end=4+L
    vf=root/'weights/v53b/adapted.json'
    model=read(vf)
    rf=root/f"weights/v53b/Joint_{j['sd']}.json"
    net=read(rf)
    timeline=['approach']*A+CLOCK[8:]+['carry']*10
    norm=read(root/'artifacts/v01/norm.json')
    os.environ.update(GROUP55='Joint',SD55=str(j['sd']))
    child=Client55(str(core.device).split(':')[-1],out)
    code=['trial56.py','edge56.py','fork56.py','trial55.py','trial54.py','worker55.py','features53.py','verifier55.py','recovery55.py','study56.py','probe56.py']
    decide=None
    if j['stage']=='test':
        from vote56 import Selector
        decide=Selector(root)
        code+=['value56.py','vote56.py']
    write(out/'config.json',dict(**j,hashes={k:sha(root/'src'/k) for k in code},weights=child.sha,
        verifier=sha(vf),recovery=sha(rf),norm_sha=sha(root/'artifacts/v01/norm.json')))
    tracks=[Stream53(norm) for _ in range(n)]
    ctrls=[EdgeCorrector() for _ in range(n)]
    frames=[[] for _ in range(n)]
    last,home,warm,base,tgt,seen,carry={},{},{},{},{},{},{}
    records=[dict(i=i,A=A,split=j['split'],seed=s,color=j['colors'][i],case=j['cases'][i],branches={},repeat={}) for i,s in enumerate(j['seeds'])]
    env.reset()
    for i,s in enumerate(j['seeds']):
        obs,_=core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    write(out/'initial.json',{k:x.tolist() for k,x in snapshot(core).items()})
    action=torch.zeros((5,n,16),device=core.device)
    tic=time.monotonic()
    def act(cmds,logs,q,key):
        for i,(cmd,row) in enumerate(zip(cmds,logs)):
            row['requested']=cmd.tolist()
            if q>=4:
                cmd,effects=project(last[i],cmd)
                row['safety']=effects
            assert np.isfinite(cmd).all()
            last[i]=cmd[-1].copy()
            action[:,i]=policy._response_to_action_chunk({'follow1_pos':cmd[:,:7],'follow2_pos':cmd[:,7:]},core,core.device)
            print(json.dumps(dict(**row,key=key,sent=cmd.tolist()),allow_nan=False,separators=(',',':')),file=trace)
        trace.flush()
        if q%10==0 or q==end:print('PACKET',key,q,round(time.monotonic()-tic,1),flush=True)
        if key=='first':shift(core,j,q)
        for ctrl in action:
            o,_,term,timed,_=env.step(ctrl)
            if (term|timed).any().item():raise RuntimeError(('automatic reset',q,(term|timed).tolist()))
            samples.append(center_sample(core).cpu().numpy().copy())
        return o
    def decode(i,q,key,endpt):
        req=policy.build_model_input(observation(obs,i))
        vs=[req['views'][k] for k in ('camera_front','camera_left','camera_right')]
        blobs=[base64.b64decode(z) for z in vs]
        ims=[cv2.imdecode(np.frombuffer(z,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1] for z in blobs]
        if endpt or q%5==0 or q==4+A+3:
            for k in [0,2]:(out/f'{key}_{i}_{q:03}_{k}.jpg').write_bytes(blobs[k])
        state=np.concatenate([req['state'][k] for k in ('follow1_pos','follow2_pos')]).astype(float)
        return state,ims,vs,detect(ims[0])
    def archive(key):
        x=np.stack(samples)
        m=np.stack(env.actual)
        assert len(x)==len(m)
        centers=x[:,:,:,:3]+x[:,:,:,3:]
        prefix='' if key=='first' else key+'_'
        for suff,y in [('brick_xyz',x[:,:,:,:3]),('centers',centers),('measured',m)]:
            np.save(out/(prefix+suff+'.npy'),y)
        return centers,m
    errors={}
    try:
      with (out/'trace.jsonl').open('x') as trace:
        for idx,method in enumerate(['first']+j['order']):
            retry=idx>0
            key=method if method not in j['order'][:max(0,idx-1)] else 'repeat_'+method
            samples=[];env.actual=[]
            if retry:
                errors[key]=fork.restore(key)
                tracks,last,base,tgt,seen,home=copy.deepcopy(cache)
                ctrls=[EdgeCorrector() for _ in range(n)]
                back=[relift(last[i]) if method=='lift' else reset_move(last[i],home[i],method) for i in range(n)]
            start=end if retry else 0
            go=end+14 if retry else 4
            finish=end+10 if method=='lift' else go+L
            for q in range(start,finish+1):
                if q==4:write(out/'settled.json',{k:x.tolist() for k,x in snapshot(core).items()})
                u=q-go
                cmds,logs,batch=[],[],[]
                for i,track in enumerate(tracks):
                    rc=records[i]
                    c=rc['color']
                    cmd=np.tile(last[i],(5,1)) if q else None
                    if retry and q==end:
                        cmd[:,7:]=back[i][0]
                        cmds.append(cmd);logs.append(dict(q=q,i=i,stage='fork'))
                        continue
                    state,ims,vs,det=decode(i,q,key,q==finish)
                    if not retry:frames[i].append(V.frame(state,det,ims[0],ims[2],c).tolist())
                    if q==finish and retry:continue
                    if q==0:
                        h=state.copy();h[[6,13]]=4.5
                        home[i]=h
                        warm[i]=np.hstack([interpolate(x,y,20) for x,y in zip(state.reshape(2,7),h.reshape(2,7))])
                    if q<4:cmd=warm[i][q*5:(q+1)*5].copy()
                    active=0<=u<L
                    stage=timeline[u] if active else ('settle' if q<4 else 'check' if q==end else 'lift' if method=='lift' else 'back')
                    data=track.read(q,state,ims,det,stage,c)
                    row=dict(q=q,i=i,stage=stage,obs=state.tolist(),color=c,det=det.tolist(),events=[])
                    if q==finish:
                        inp=input_row(q,A+15,A,0,c,state,data,base[i],tgt[i],seen[i])
                        batch.append(dict(**inp,rgb=vs,shadow=True))
                        print(json.dumps(dict(i=i,key=key,shadow_input=inp)),file=trace)
                    elif retry and q<go:cmd[:,7:]=back[i][q-end]
                    elif active and u<A+16:
                        if u in (0,3,A):
                            fresh=relocalize(track,c,u,A,tgt.get(i),method=='search')
                            if u==0 and not retry:
                                base[i]=fresh if fresh is not None else np.array([.09,-.26,-.22])
                                tgt[i]=base[i].copy()
                            if u!=A:seen[i]=int(fresh is not None)
                            if fresh is not None:
                                if u==A:row['events'].append('visual_recheck')
                                tgt[i]=fresh
                                seen[i]=1
                        inp=input_row(q,u,A,int(retry),c,state,data,base[i],tgt[i],seen[i])
                        row['input']=inp
                        batch.append(dict(**inp,rgb=vs))
                    elif active:
                        if u==A+16:carry[i]=transit(last[i],not retry and rc['case']=='low')
                        cmd[:,7:]=carry[i][u-A-16]
                    cmds.append(cmd);logs.append(row)
                if q==finish:
                    if retry:break
                    ref=child.batch(batch)
                    assert ref['refsha']==sha(root/'weights/v053/Full_601.pt')
                    for i,rc in enumerate(records):
                        hist=frames[i][4:]
                        scores=V.predict(model,hist)
                        h=ref['hidden'][i]
                        first=dict(start=4,end=end,prob=scores,pred=max(scores,key=scores.get),frames=hist)
                        policy_p=R.predict(net,scores,hist,h)
                        old=max(policy_p,key=policy_p.get)
                        veto='accept' if first['pred']=='held' else max(R.ACTIONS[1:],key=policy_p.get)
                        rc.update(first=first,hidden=h,legacy=old,policy=policy_p,veto=veto)
                        if decide:rc['votes']=decide(first,h,A)
                    write(out/'decisions.json',records)
                    if j['order']:
                        cache=copy.deepcopy((tracks,last,base,tgt,seen,home))
                        fork=Fork(core,out)
                    break
                if batch:
                    assert len(batch)==n
                    pred=child.batch(batch)
                    for i,cmd in enumerate(cmds):
                        cmd[:,7:]=pred['arm_cmd'][i]
                        for k in ('origin','raw','unclipped_origin'):logs[i][k]=pred[k][i]
                        if j['edge']:
                            cmds[i],logs[i]['edge']=ctrls[i].step(np.array(logs[i]['obs']),tgt[i].copy(),cmd,u,A)
                            cmd=cmds[i]
                        if not retry and A<=u<A+11:
                            f=np.minimum(1.,(np.arange(1,6)+5*(u-A))/15.)[:,None]
                            cmd[:,7:10]+=f*np.array(j['bias'][i])*.001
                            logs[i]['bias_mm']=j['bias'][i]
                if not retry and A+4<=u<L:
                    for i,floor in enumerate(j['grip']):
                        if floor:
                            cmds[i][:,13]=np.maximum(cmds[i][:,13],floor) if u<A+6 else floor
                            logs[i]['grip_floor']=floor
                obs=act(cmds,logs,q,key)
            print('FINISHED',key,round(time.monotonic()-tic,1),flush=True)
            if not retry:
                c0,m0=archive(key)
                for i,r in enumerate(records):
                    r['first'].update(assess(c0[:,i],r['color'],4,end,m0[:,i]))
            else:
                cb,mb=archive(key)
                for i,r in enumerate(records):
                    x=np.concatenate([c0[:20,i],cb[:,i]])
                    m=np.concatenate([m0[:20,i],mb[:,i]])
                    a=assess(x,r['color'],4 if method=='lift' else 18,len(x)//5,m)
                    hand=_tcp(np.concatenate([m0[-1:,i,7:],mb[:,i,7:]]))
                    mm=float(1000*np.linalg.norm(np.diff(hand,axis=0),axis=1).sum())
                    slot=r['repeat'] if key.startswith('repeat') else r['branches']
                    slot[method]=dict(**a,steps=len(mb),mm=mm)
                write(out/(key+'_audit.json'),errors[key])
    finally:child.close()
    write(out/'results.json',records)
    print('DONE',time.monotonic()-tic,flush=True)
