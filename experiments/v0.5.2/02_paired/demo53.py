"""Official sort_blocks. One policy per vectorized batch. No physics in policy inputs."""
from pathlib import Path
import base64,json,os,time,hashlib
import torch,cv2
import numpy as np
from run43 import Child
from bench44 import snapshot,observation
from control50 import Sort50
from execute50 import MOTION,bounded
from actor43 import DIMS
from interface50 import Manager
from phase04 import PhaseTracker
from scene04 import wrist
from condition51 import Stream
from bridge51 import to_real,to_world,signal51,stage51,resample51

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

class Client(Child):
    program='worker51.py'
    def receive(self):
        r=super().receive()
        if 'sha' in r:self.sha=r['sha']
        return r
    def batch(self,items):
        print(json.dumps(items,allow_nan=False,separators=(',',':')),file=self.proc.stdin,flush=True)
        return self.receive()

class Observer:
    def __init__(self,norm):
        self.stream=Stream(norm)
        self.tracker=PhaseTracker()
        self.home=None
    def read(self,q,state,images,det,stage,a,c):
        if self.home is None:self.home=np.array(state,float).copy()
        pose=to_real(state,self.home)
        wr=np.stack([wrist(im) for im in images[1:]])
        sig=signal51(pose,det,wr,self.tracker)
        k=stage51(stage)
        v=self.stream.step(pose,sig,q/6.,**(dict(arm=a,color=c,skill=k) if k else {}))
        return {key:val.tolist() for key,val in v.items()}
    def decode(self,state,mu):
        raw=to_world(np.asarray(mu)*self.stream.std+self.stream.am,self.home)
        return raw,resample51(state,raw)

def center_sample(core):
    out=[]
    for c in ('red','yellow','green'):
        b=core.scene[c+'_brick'].data
        x,y,z,w=b.root_quat_w.unbind(1)
        axis=torch.stack([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)],1)
        out.append(torch.cat([b.root_pos_w-core.scene.env_origins,.020*axis],1))
    return torch.stack(out,1)

def run(env,policy,out,j):
    cv2.setNumThreads(1)
    root=out.parent.parent
    core=env.unwrapped
    seeds=j['seeds']
    n=len(seeds)
    assert n==core.num_envs
    model=j['method']
    is_pick=j['mode']!='bounded'
    old=model=='old'
    learned=model not in ('line','old','geometry')
    assert not (old and is_pick)
    start=time.monotonic()
    norm=json.loads((root/'artifacts/v01/norm.json').read_text())
    os.environ['MODEL51']=model
    device=str(core.device).split(':')[-1]
    child=Client(device,out) if learned else Manager(device,out) if old else None
    assert model=='geometry'
    files=sorted([*root.glob('src/*51.py'),*root.glob('src/*53.py')])
    cfg=dict(**j,hashes={p.name:sha(p) for p in files},
        weights=getattr(child,'sha',None),norm_sha=sha(root/'artifacts/v01/norm.json'))
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    env.reset()
    for i,s in enumerate(seeds):
        obs,_=core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    initial=snapshot(core)
    (out/'initial.json').write_text(json.dumps({k:v.tolist() for k,v in initial.items()}))
    if is_pick:
        from pick51 import Pick
        ctrls=[Pick(j,i) for i in range(n)]
    else:
        ctrls=[Sort50('masked' if old else 'noactor',child,root/'weights/v050') for _ in seeds]
    history=[Observer(norm) for _ in seeds]
    results=[None]*n
    steps=j.get('packets',120)
    sampled=[]
    action=torch.zeros((5,n,16),device=core.device)
    with (out/'trace.jsonl').open('x') as f:
        for q in range(steps):
            objects=snapshot(core)
            pending=[]
            active={}
            for i,ctrl in enumerate(ctrls):
                if results[i] is not None:continue
                req=policy.build_model_input(observation(obs,i))
                views=[req['views'][k] for k in ('camera_front','camera_left','camera_right')]
                raw=[base64.b64decode(v) for v in views]
                ims=[cv2.imdecode(np.frombuffer(v,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1] for v in raw]
                state=np.concatenate([req['state'][k] for k in ('follow1_pos','follow2_pos')])
                if not is_pick:
                    ctrl.frame_bytes=views
                    prev=ctrl.sent[DIMS].copy() if ctrl.sent is not None else state[DIMS]
                    vel=ctrl.velocity.copy()
                stage,cmd=ctrl.step(ims,state)
                a,c=int(ctrl.arm),int(ctrl.color)
                row=dict(q=q,i=i,stage=stage,leg=ctrl.leg,attempt=ctrl.attempt,arm=a,color=c,obs=state.tolist(),
                    det=ctrl.det[-1].tolist(),events=ctrl.events,
                    objects={key:val[i].tolist() for key,val in objects.items()})
                if not is_pick:
                    row.update(start=prev.tolist(),vel=vel.tolist(),verified=sorted(ctrl.book.completed))
                if learned:
                    h=history[i]
                    data=h.read(q,state,ims,ctrl.det[-1],stage,a,c)
                    use=ctrl.call if is_pick else (stage in MOTION and np.linalg.norm(
                        (cmd[-1,DIMS]-prev)[a*3:a*3+3])>1e-7)
                    if use:
                        row.update(x=data['x'],ref=cmd.tolist())
                        if is_pick:
                            alt=h.stream.override(color=2-c)['x'].tolist()
                            data['alt']=alt
                            if j.get('swap',False):data['x'],data['alt']=data['alt'],data['x']
                        pending.append((i,dict(**data,rgb=views)))
                active[i]=(row,state,cmd)
                if True: # cache all 3 views of every slot for the paired demonstrations
                    for cam,jpg in enumerate(raw):(out/f'{i}_{q:03}_{cam}.jpg').write_bytes(jpg)
            if pending:
                pred=child.batch([d for _,d in pending])
                for k,(i,d) in enumerate(pending):
                    row,state,cmd=active[i]
                    raw,warped=history[i].decode(state,pred['mu'][k])
                    row.update(raw=raw.tolist(),warped=warped.tolist())
                    a=row['arm']
                    if is_pick:
                        alt=history[i].decode(state,pred['alt'][k])[1]
                        row.update(alt=alt.tolist(),actual_x=d['x'])
                        cmd=ctrls[i].project(warped,cmd,row)
                    else:
                        start8=np.array(row['start'])
                        end=cmd[-1,DIMS].copy()
                        Y=bounded(start8,np.array(row['vel']),end,a,warped[:,DIMS])
                        dims=DIMS[3*a:3*a+3]
                        cmd[:,dims]=Y[:,3*a:3*a+3]
                        assert np.array_equal(cmd[-1],row['ref'][-1])
                        ctrls[i].velocity=cmd[-1,DIMS]-cmd[-2,DIMS]
                    active[i]=(row,state,cmd)
            for i,(row,state,cmd) in active.items():
                ctrls[i].last=cmd[-1].reshape(2,7).copy()
                assert cmd.shape==(5,14) and np.isfinite(cmd).all()
                action[:,i]=policy._response_to_action_chunk({'follow1_pos':cmd[:,:7],'follow2_pos':cmd[:,7:]},core,core.device)
                print(json.dumps(dict(**row,sent=cmd.tolist()),allow_nan=False,separators=(',',':')),file=f)
            f.flush()
            if q%10==0:print('PACKET',q,round(time.monotonic()-start,1),len(active),flush=True)
            for k,act in enumerate(action):
                obs,_,done,timed,_=env.step(act)
                sampled.append(center_sample(core).cpu().numpy())
                for i,b in enumerate((done|timed).cpu().tolist()):
                    if b and results[i] is None:
                        results[i]=dict(seed=seeds[i],i=i,success=bool(core.termination_manager.get_term('success')[i]),
                                     steps=q*5+k+1,done=bool(done[i]),timed=bool(timed[i]))
                if all(results):break
            if all(results):break
    if child:child.close()
    arr=np.stack(sampled)
    np.save(out/'brick_xyz.npy',arr[:,:,:,:3])
    np.save(out/'centers.npy',arr[:,:,:,:3]+arr[:,:,:,3:])
    if is_pick:
        if any(results):raise RuntimeError('unexpected simulator reset in short probe')
        results=[dict(seed=s,i=i,steps=len(arr),probe=True,arm=int(c.arm),target=int(c.color)) for i,(s,c) in enumerate(zip(seeds,ctrls))]
    assert all(results)
    (out/'results.json').write_text(json.dumps(results,indent=2))
    print('COMPLETE51',model,round(time.monotonic()-start,1),results,flush=True)
