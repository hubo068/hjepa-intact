"""Branch at t=20. Keep complete command history, robot and rigid kinematics.
Only camera JPEGs, pose, desired color and clock enter the policy.
"""
import torch, numpy as np, json, cv2, time, base64
from pathlib import Path
from fork56 import Fork,flat,exported,extras
from bench57 import sense,armstate
from replay58 import observe,read
from study51 import save,digest
from pick51 import project
from sort04 import interpolate
from interface57 import check_packet

def execute(core,policy,cmd):
    return torch.stack([policy._response_to_action_chunk(
        {'follow1_pos':p[:,:7],'follow2_pos':p[:,7:]},core,core.device) for p in cmd],dim=1)

def restore(core,src,d):
    shared=object.__new__(Fork)
    shared.core,shared.out=core,d
    shared.st,shared.aux=exported(core),extras(core)
    shared.ref=flat(shared.st,shared.aux)
    with np.load(src/'fork.npz') as data:
        assert set(data.files)==set(shared.ref)
        for key,t in shared.ref.items():t.copy_(torch.as_tensor(data[key],device=t.device))
    errors=shared.restore('restored')
    save(d/'restore.json',errors)
    core.sim.render()

def decode(src,q,i):
    b=[(src/f'{i}_{q:03}_{v}.jpg').read_bytes() for v in range(3)]
    rgb=[cv2.imdecode(np.frombuffer(a,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1] for a in b]
    return rgb,[base64.b64encode(a).decode() for a in b]

def run(env,policy,d,j,task):
    cv2.setNumThreads(1)
    core=env.unwrapped;n=core.num_envs
    env.reset()
    for i,s in enumerate(j['seeds']):
        obs,_=core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    bot=core.scene.articulations['robot']
    names=list(core.scene.rigid_objects.keys())
    start=armstate(obs,n);home=start.copy();home[:,[6,13]]=4.5
    capture=j['mode']=='capture'
    src=d if capture else d.parent/j['anchor']
    if not capture:
        spec=read(src/'config.json')
        assert spec['objects']==names and spec['job']['seeds']==j['seeds']
        assert digest(src/'fork.npz')==j['fork_sha']
        assert digest(src/'state.npz')==j['state_sha']
        assert np.allclose(home,spec['home'],atol=1e-5)
        home=np.asarray(spec['home'])
        restore(core,src,d)
    cfg=dict(job=j,task=task,start=start.tolist(),home=home.tolist(),objects=names,body=bot.body_names,
             joint=bot.joint_names,dt=float(core.step_dt),limit=int(core.max_episode_length),
             code={p.name:digest(p) for p in (d.parent.parent/'src').glob('*58.*') if p.is_file()})
    assert cfg['limit']==600 and abs(cfg['dt']-1/30)<1e-7
    save(d/'config.json',cfg)
    tm=core.termination_manager
    term_cfg=tm.get_term_cfg('success')
    original=term_cfg.func
    hits=[]
    def watch(en,**kw):
        y=original(en,**kw)
        hits.append(y.cpu().numpy().copy())
        return torch.zeros_like(y)
    tick=time.monotonic()
    module=None;states=[];times=[];packets=j['packets']
    last=start.copy()
    if capture:
        warm=np.stack([np.hstack([interpolate(a,b,20) for a,b in zip(x.reshape(2,7),y.reshape(2,7))]) for x,y in zip(start,home)])
    else:
        with np.load(src/'state.npz') as ar:
            prefix={k:ar[k] for k in ar.files}
        assert not prefix['done'].any()
        last=prefix['commands'][-1].copy()
        from controller58 import Controller
        if j.get('clearance'):
            from clearance58 import Controller
        module=Controller(d,j,home,float(core.step_dt),str(core.device).split(':')[-1])
    term_cfg.func=watch;tm.set_term_cfg('success',term_cfg)
    try:
      with (d/'trace.jsonl').open('x') as stream:
        for q in range(packets+1):
            t=time.monotonic()
            if not capture and q<=4:
                pose=np.array(spec['start']) if q==0 else prefix['arm'][q*5-1]
                frames=[(p,*decode(src,q,i)) for i,p in enumerate(pose)]
            else:
                samples=[sense(obs,policy,i) for i in range(n)]
                frames=[record[:3] for record in samples]
                if capture or q%10==0 or q in (4,packets):
                    for i,sample in enumerate(samples):
                        for k,b in enumerate(sample[-1]):
                            (d/f'{i}_{q:03}_{k}.jpg').write_bytes(b)
            if q==packets:break
            if capture:
                pred=warm[:,q*5:q*5+5].copy();rows=[dict(warm=True) for _ in range(n)]
            else:
                pred,rows=module.act(q,frames,last.copy())
                if q<4:
                    pred=prefix['commands'][5*q:5*q+5].transpose(1,0,2)
                    last=pred[:,-1].copy()
            assert pred.shape==(n,5,14) and np.isfinite(pred).all()
            issued=[]
            for i,p in enumerate(pred):
                cmd,events=project(last[i],p) if q>=4 else (p,[])
                check_packet(cmd)
                issued.append(cmd);last[i]=cmd[-1]
                print(json.dumps(dict(i=i,q=q,obs=frames[i][0].tolist(),meta=rows[i],safe=events),
                                 separators=(',',':'),allow_nan=False),file=stream)
            stream.flush()
            if not capture and q<4:continue
            actions=execute(core,policy,issued)
            times.append(time.monotonic()-t)
            if q%10==0:print('PACKET',q,round(time.monotonic()-tick,2),flush=True)
            for h,a in enumerate(actions):
                obs,_,term,timeout,_=env.step(a)
                z=observe(core,obs,names)
                z.update(commands=np.stack([v[h] for v in issued]),request=pred[:,h].copy(),
                    done=torch.stack([term,timeout],1).cpu().numpy().copy())
                states.append(z)
        if capture:Fork(core,d)
    finally:
        term_cfg.func=original;tm.set_term_cfg('success',term_cfg)
        if module:module.close()
    raw={k:np.stack([z[k] for z in states]) for k in states[0]}
    raw['success']=np.stack(hits)
    if not capture:raw={k:np.concatenate([prefix[k],v]) for k,v in raw.items()}
    assert all(len(x)==5*packets and np.isfinite(x).all() for x in raw.values())
    np.savez_compressed(d/'state.npz',**raw)
    save(d/'result.json',dict(elapsed=time.monotonic()-tick,seconds=times,steps=len(raw['arm']),
        resets=int(raw['done'].any((0,2)).sum()),success=int(raw['success'].any(0).sum())))
    print('COMPLETE',read(d/'result.json')['success'],flush=True)
