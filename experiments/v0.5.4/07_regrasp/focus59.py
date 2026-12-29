"""Reconstruct a historical close/lift interval and enable visual regrasp.
Physics state is used only by the initializer and the post-run scorer.
The reference after restoration is open loop except for retry verification,
RGB re-localization, and common command projection.
"""
import cv2, torch, numpy as np, json
from pathlib import Path
from fork56 import exported,Fork
from bench58 import execute
from bench57 import sense
from replay58 import observe,array
from study51 import save,digest
from timing58 import tcp
from sort04 import detect
from pick51 import project
from controller59 import assist
from verifygrip59 import Grip59
from retry59 import Retry
from moves43 import place,path

def initialize(core,cfg,x,t):
    state=exported(core)
    def ten(z):return torch.as_tensor(z,device=core.device)
    for k,name in enumerate(cfg['objects']):
        rigid=state['rigid_object'][name]
        val=ten(x['objects'][t-1,:,k])
        rigid['root_pose'].copy_(val[:,:7]);rigid['root_pose'][:,:3]+=core.scene.env_origins
        # The original export carries linear velocities but no angular rates.
        rigid['root_velocity'].zero_()
        rigid['root_velocity'][:,:3].copy_(val[:,7:10])
    b=state['articulation']['robot']
    b['joint_position'].copy_(ten(x['joints'][t-1]))
    b['joint_velocity'].copy_(ten((x['joints'][t-1]-x['joints'][t-2])/core.step_dt))
    core.scene.reset_to(state)
    core.scene.articulations['robot'].set_joint_position_target_index(target=ten(x['joint_target'][t-1]))
    core.scene.write_data_to_sim();core.sim.forward()
    core.episode_length_buf.fill_(t)

def run(env,policy,d,j,task):
    retrier=Retry
    if j.get('placement'):
        from seat59 import variant
        retrier=variant(j['placement'])
    cv2.setNumThreads(1)
    core=env.unwrapped;n=core.num_envs
    src=d.parent/j['reference']
    assert j['sha']==digest(src/'state.npz')
    cfg=json.loads((src/'config.json').read_text())
    assert j['seeds']==cfg['job']['seeds']
    seeds=j['seeds'];home=np.array(cfg['home'])
    goals={}
    for line in (src/'trace.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['q']==60:
            for color in r['meta']['active']:
                if color['c']==2 and 'goal' in color:goals[r['i']]=np.asarray(color['goal'])
    assert 1 in goals and 9 in goals
    with np.load(src/'state.npz') as z:x={k:z[k] for k in ('objects','arm','commands','joints','joint_target')}
    t=j['origin'];assert t in (350,370,380,400)
    env.reset()
    for i,s in enumerate(seeds):
        core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
    initialize(core,cfg,x,t)
    snap=Fork(core,d)
    tm=core.termination_manager
    term=tm.get_term_cfg('success')
    original=term.func
    def watch(en,**kw):return torch.zeros_like(original(en,**kw))
    term.func=watch;tm.set_term_cfg('success',term)
    save(d/'config.json',dict(job=j,objects=cfg['objects'],goals=list(goals),
        prior_source=digest(src/'trace.jsonl'),reference=j['reference']))
    try:
        for method in j['branches']:
            snap.restore(method);core.sim.render()
            last=x['commands'][t-1].copy()
            sensors=[Grip59(1,2) for _ in seeds];hist=[[] for _ in seeds]
            pending={};locks=[{} for _ in seeds];carry={}
            for i,s in enumerate(sensors):
                for u in range(t//5-60):
                    # Before the lift there is no usable retention state. Later
                    # reconstructions explicitly start with unknown grip history.
                    s._update(u,0.,4.5,0.,150.,150.,0.,0.,0.,False)
                locks[i].update(angles=x['commands'][354,i,10:13].copy() if t>=355 else None,
                                start=tcp(x['commands'][369,i,7:]) if t>=370 else None)
            out=[]
            with (d/(method+'.jsonl')).open('x') as f:
                for q in range(t//5,118):
                    pred=x['commands'][5*q:5*q+5].transpose(1,0,2).copy()
                    u=q-60
                    for i,goal in goals.items():
                        verdict=None;note=None
                        if q>t//5:
                            pose,ims,*_=sense(obs,policy,i)
                            hist[i].append(detect(ims[0]))
                            if i not in pending and u<=32:
                                verdict=sensors[i].step(u,pose,ims)
                                if verdict['recover'] and u>=20 and method!='shadow':
                                    pending[i]=retrier(q,u,2,last[i,7:],home[i,7:],goal,verdict['label'])
                        else:
                            sensors[i]._update(u,0.,4.5,0.,150.,150.,0.,0.,0.,False)
                        if i in pending:
                            pred[i,:,7:],note=pending[i].act(q,hist[i],last[i,7:])
                        elif method not in ('shadow','free'):
                            if u<=22:
                                pred[i,:,7:]=assist(pred[i,:,7:],last[i,7:],locks[i],u,method)
                            else:
                                if u==23:
                                    st=last[i,7:]
                                    seq=place(goal,close=st[-1],carry=45,z=-.184)
                                    seq+=[('retreat',40,home[i,7:]),('wait',45,home[i,7:])]
                                    carry[i]=np.stack([a for _,a in path(st,seq)]).reshape(-1,5,7)
                                pred[i,:,7:]=carry[i][u-23]
                        print(json.dumps(dict(q=q,i=i,seed=seeds[i],verdict=verdict,retry=note),allow_nan=False),file=f)
                    cmds=np.stack([project(a,b)[0] for a,b in zip(last,pred)])
                    last=cmds[:,-1].copy()
                    for k,action in enumerate(execute(core,policy,cmds)):
                        obs,_,done,timeout,_=env.step(action)
                        event=observe(core,obs,cfg['objects'])
                        event['contact']=array(core.scene.sensors['right_gripper_contact'].data.net_forces_w)
                        event.update(done=array(done|timeout),commands=cmds[:,k].copy(),request=pred[:,k].copy())
                        out.append(event)
                    f.flush()
                    if q%10==0:print('FOCUS',method,q,sorted(pending),flush=True)
            data={k:np.stack([r[k] for r in out]) for k in out[0]}
            assert not data['done'].any() and len(out)==590-t
            np.savez_compressed(d/(method+'.npz'),**data)
    finally:
        term.func=original;tm.set_term_cfg('success',term)
