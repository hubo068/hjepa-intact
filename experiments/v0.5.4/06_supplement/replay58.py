"""Re-execute the first 370 issued controls and branch before green lift.
Open-loop interventions on already issued commands; no observer feeds policy from state.
"""
import numpy as np, torch, json,time
from scipy.spatial.transform import Rotation
from bench57 import armstate,snapshot
from study51 import save,digest
from fork56 import Fork,as_tensor
from score51 import _tcp
from pick51 import project

def read(p):return json.loads(p.read_text())
def array(v):return as_tensor(v).detach().cpu().numpy().copy()

def observe(core,obs,names):
    bot=core.scene.articulations['robot']
    scene=snapshot(core)
    return dict(arm=armstate(obs,core.num_envs),objects=np.stack([scene[k] for k in names],axis=1),
        joints=array(bot.data.joint_pos),joint_target=array(bot.data.joint_pos_target),
        links=array(bot.data.body_pos_w)-array(core.scene.env_origins)[:,None,:])

def sequence(core,env,policy,cmd,names):
    out=[]
    for packet in cmd.reshape(-1,5,core.num_envs,14):
        actions=torch.stack([policy._response_to_action_chunk({'follow1_pos':p[:,:7],'follow2_pos':p[:,7:]},core,core.device) for p in packet.transpose(1,0,2)],dim=1)
        for a in actions:
            obs,_,done,timeout,_=env.step(a)
            row=observe(core,obs,names)
            row['done']=array(done|timeout)
            out.append(row)
        if len(out)%100==0:print('step',len(out),time.ctime(),flush=True)
    return {k:np.stack([r[k] for r in out]) for k in out[0]}

def change(kind,commands,correction):
    y=commands[370:415].copy()
    tcp=lambda z:_tcp(z.reshape(-1,7)).reshape(z.shape[:-1]+(3,))
    pos=tcp(y[:,:,7:])
    if kind=='still_left':y[:,:,:7]=commands[369,:,:7]
    if kind=='minus_edge':pos-=correction
    if kind in ('anchor','both'):pos[20:]=tcp(commands[389,:,7:])
    if kind in ('rotation','both'):y[:,:,10:13]=commands[369,:,10:13]
    if kind in ('anchor','both','rotation','minus_edge'):
        y[:,:,7:10]=pos-Rotation.from_euler('xyz',y[:,:,10:13].reshape(-1,3)).apply([.154,0,0]).reshape(pos.shape)
    if kind in ('issued','repeat'):return y,np.zeros(y.shape[:2],bool)
    # Interventions are constrained by the original safety projection.
    flags=np.zeros(y.shape[:2],bool)
    for i in range(len(y[0])):
        last=commands[369,i]
        for t in range(0,len(y),5):
            y[t:t+5,i],events=project(last,y[t:t+5,i])
            last=y[t+4,i];flags[t:t+5,i]=[bool(v) for v in events]
    return y,flags

def run(env,policy,d,j,task):
    if j.get('match'):
        from match58 import run as matched
        return matched(env,policy,d,j,task)
    core=env.unwrapped
    src=d.parent/j['reference']
    cfg=read(src/'config.json')
    assert j['seeds']==cfg['job']['seeds'] and cfg['job']['policy']['net']
    assert digest(src/'state.npz')==j['sha256']
    with np.load(src/'state.npz') as z:
        cmd=z['commands'];assert not z['done'][:415].any()
    n=core.num_envs
    corr=np.zeros((45,n,3))
    for t in (json.loads(l) for l in open(src/'trace.jsonl')):
        if 74<=t['q']<83:
            k=5*(t['q']-74)
            for r in t['meta']['active']:
                if r['c']==2 and 'edge' in r:corr[k:k+5,t['i']]=np.asarray(r['edge']['profile_mm'])*.001
    env.reset()
    for i,s in enumerate(j['seeds']):
        core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    bot=core.scene.articulations['robot']
    obj=cfg['objects']
    save(d/'config.json',dict(job=j,objects=obj,body=bot.body_names,joint=bot.joint_names,
        src_hash=digest(d.parent.parent/'src/replay58.py')))
    print('PREFIX',time.ctime(),flush=True)
    before=sequence(core,env,policy,cmd[:370],obj)
    np.savez_compressed(d/'before.npz',**before)
    fork=Fork(core,d)
    for kind in j['branches']:
        err=fork.restore(kind)
        y,flags=change(kind,cmd,corr)
        result=sequence(core,env,policy,y,obj)
        print(kind,'resets',result['done'].sum(),time.ctime(),flush=True)
        np.savez_compressed(d/(kind+'_roll.npz'),cmd=y,flags=flags,**result)
