"""Paired V0.5.3 adaptation with a shared native-rate interface. No test rollouts."""
import copy, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.transform import Rotation
from audit import OUT
from fit04 import BASE
from train import seed
from policy import Agent, restore
from net54 import Model,GROUPS,SHIFT,LIMIT,packet,labels,world,template,lookup,sha,restore as recover
from space53 import tools

DATA=Path('cache/v053')
RUN=Path('runs/v053_fit')
W=Path('weights/v053')
SEEDS=[601,602,603]
STEPS=1100
BATCH=128

def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    with p.open('x') as f:json.dump(d,f,allow_nan=False,indent=1)
def ten(v):return torch.as_tensor(v,dtype=torch.float32,device='cuda')
def dataset(part,meta):
    assert part in ('train','val')
    p=DATA/(part+'.npz')
    assert sha(p)==meta['files'][p.name]
    with np.load(p,allow_pickle=False) as f:d={k:f[k] for k in f.files}
    assert len(d['seed']) and all(meta['split'][str(s)]==part for s in np.unique(d['seed']))
    assert np.array_equal(d['x'][:,116:119].argmax(1),d['color'])
    old,new,delta=packet(d)
    X=[ten(v) for v in (d['z'],d['anchor'],d['prev'],d['x'],old,new)]
    return d,X,ten(labels(d)),ten(delta)

def describe(d,raw,delta):
    out,origin,free=world(d,raw,delta)
    expected=tools(d['y'][:,:,7:])
    actual=tools(out)
    err=np.linalg.norm(actual[:,:,:3]-expected[:,:,:3],axis=-1)*1000
    angular=np.rad2deg((Rotation.from_rotvec(actual[:,:,3:6].reshape(-1,3))*
        Rotation.from_rotvec(expected[:,:,3:6].reshape(-1,3)).inv()).magnitude()).reshape(-1,5)
    jaw=np.abs(out[:,:,6]-d['y'][:,:,13])
    arm=d['state'][:,7:]
    t=d['target']
    dx=np.linalg.norm(origin-t,axis=1)*1000
    unbound=np.linalg.norm(free-t,axis=1)*1000
    shifted=np.linalg.norm(t-d['base'],axis=1)>.015
    u,A=d['u'],d['A']
    hold=u>=A+11
    summary={}
    for k,mask in dict(all=u>=0, approach=u<A,down=(u>=A)&(u<A+4),
                       close=(u>=A+4)&(u<A+7),lift=(u>=A+7)&~hold,hold=hold,
                       shifted=shifted,retry=d['retry']==1,short=A==7,long=A==10).items():
        if not mask.any():continue
        summary[k]=dict(windows=int(mask.sum()),tcp_mm=float(err[mask].mean()),tcp95=float(np.percentile(err[mask],95)),
            angle_deg=float(angular[mask].mean()),jaw_mae=float(jaw[mask].mean()),origin_mm=float(dx[mask].mean()),
            raw_origin_mm=float(unbound[mask].mean()),
            limited=int((np.max(np.abs(origin[mask]-free[mask]),axis=1)>1e-8).sum()))
    summary['hold_open_fraction']=float((out[hold,:,6]>2.5).mean())
    summary['hold_drift_mm']=float(np.linalg.norm(actual[hold,:,:3]-tools(arm[hold])[:,None,:3],axis=2).mean()*1000)
    summary['per_layout_tcp_mm']={str(s):float(err[d['seed']==s].mean()) for s in np.unique(d['seed'])}
    return summary

@torch.no_grad()
def forward(net,ctrl,va):
    net.eval()
    preds=[net(ctrl,*xx) for xx in zip(*(v.split(256) for v in va[1]))]
    return [torch.cat(v).cpu().numpy() for v in zip(*preds)]

def write_model(name,ck):
    p=W/(name+'.pt')
    with p.open('xb') as f:torch.save(ck,f)
    return p

def train(g,sd,policy,ref,start,tr,va,draws):
    seed(sd)
    tic=time.monotonic()
    policy.load_state_dict(ref)
    policy.zero_grad(set_to_none=True)
    policy.requires_grad_(False).eval()
    ctrl=policy.control
    model=Model(g=='BC').cuda()
    model.core.load_state_dict(start['net'],strict=True)
    ctrl.actor.load_state_dict(start['actor'],strict=True)
    ctrl.action_encoder.load_state_dict(start['encoder'],strict=True)
    initial=copy.deepcopy(ctrl.actor.state_dict())
    train_actor=g=='Full'
    groups=[dict(params=model.parameters(),lr=1.8e-4,weight_decay=.001)]
    if train_actor:
        ctrl.actor.requires_grad_(True)
        groups.append(dict(params=ctrl.actor.parameters(),lr=3e-5,weight_decay=0.))
    optim=torch.optim.AdamW(groups,fused=True)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(optim,STEPS,eta_min=1e-6)
    params=[p for group in optim.param_groups for p in group['params']]
    d,x,y,delta=tr
    weights=ten([2.,2.5,2.,.5,.5,.5,2.0])
    trace=[]
    model.train()
    for i,b in enumerate(draws,1):
        optim.zero_grad(set_to_none=True)
        pred,shift=model(ctrl,*(v[b] for v in x))
        act=(F.smooth_l1_loss(pred,y[b],reduction='none',beta=.04)*weights).mean()
        relocation=F.smooth_l1_loss(shift,delta[b],beta=.05)
        loss=act+.25*relocation
        loss.backward()
        if i==1 or i%200==0 or i==STEPS:
            def grad(m):
                terms=[p.grad.square().sum() for p in m.parameters() if p.grad is not None]
                return float(torch.stack(terms).sum().sqrt()) if terms else 0.
            a,h=grad(ctrl.actor),grad(model.core)
            assert (a>0)==train_actor and h>0
            trace.append(dict(step=i,action=float(act.detach()),revision=float(relocation.detach()),actor=a,head=h))
        # Keep clipping of the head independent of the actor's update switch.
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if train_actor:torch.nn.utils.clip_grad_norm_(ctrl.actor.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        lr.step()
    moved=max(float((v-initial[k]).abs().max()) for k,v in ctrl.actor.state_dict().items())
    assert (moved>0)==train_actor
    for k in ('4.weight','4.bias'):assert torch.equal(ctrl.actor.state_dict()[k][70:],initial[k][70:])
    for k,v in ctrl.action_encoder.state_dict().items():assert torch.equal(v,start['encoder'][k])
    for k,v in policy.state_dict().items():
        if not k.startswith(('control.actor.','control.action_encoder.')):assert torch.equal(v,ref[k])
    name=f'{g}_{sd}'
    raw,shift=forward(model,ctrl,va)
    path=write_model(name,dict(group=g,version='v053',seed=sd,net=model.state_dict(),
                              actor=ctrl.actor.state_dict(),encoder=ctrl.action_encoder.state_dict()))
    loaded=recover(ctrl,torch.load(path,map_location='cuda',weights_only=True))
    a,b=forward(loaded,ctrl,va)
    np.testing.assert_allclose(a,raw,atol=1e-6,rtol=1e-6)
    np.testing.assert_allclose(b,shift,atol=1e-6,rtol=1e-6)
    report=dict(sha256=sha(path),group=g,seed=sd,validation=describe(va[0],raw,shift),
                actor_change=moved,trace=trace,seconds=time.monotonic()-tic)
    save(RUN/(name+'.json'),report)
    print(name,'s',round(report['seconds'],1),report['validation']['all'],flush=True)
    return report

def main():
    seed()
    source=read('runs/v052p_fit/summary.json')
    meta=read(DATA/'metadata.json')
    assert meta['norm_sha256']==sha(OUT/'norm.json')==source['config']['norm']
    assert meta['weights_sha256']==sha(BASE/'intact/best.pt')
    assert meta['plan_sha256']==sha(meta['plan'])
    tr,va=(dataset(s,meta) for s in ('train','val'))
    assert set(tr[0]['seed']).isdisjoint(va[0]['seed'])
    RUN.mkdir(exist_ok=True)
    W.mkdir(exist_ok=True)
    policy=restore(Agent,BASE/'intact').requires_grad_(False).eval()
    ref=copy.deepcopy(policy.state_dict())
    init={}
    cfg=dict(version='v053',deploy=601,groups=GROUPS,seeds=SEEDS,steps=STEPS,batch=BATCH,
             norm=meta['norm_sha256'],encoder=meta['weights_sha256'],plan=meta['plan_sha256'],
             cache=sha(DATA/'metadata.json'),data=meta['summary'],initial={},draws={},
             code={k:sha(Path('src')/k) for k in ('net54.py','net53.py','space53.py','train54.py')},
             training='Native 30Hz, relative to observed target until check then measured TCP deltas; shared calibration loss',
             shift_limit_mm=1000*LIMIT)
    for k in ('Full','BC'):
        p=Path('weights/v052p')/(k+'_601.pt')
        cfg['initial'][k]=sha(p)
        assert sha(p)==source['metrics'][k+'_601']['sha256']
        init[k]=torch.load(p,map_location='cuda',weights_only=True)
        assert init[k]['group']==k
    d=tr[0]
    table,counts,missing=template(d)
    f=write_model('Mean_601',dict(group='Mean',version='v053',seed=601,table=torch.from_numpy(table)))
    scores={'Mean_601':dict(sha256=sha(f),validation=describe(va[0],lookup(table,va[0]),None),
                            support=counts.tolist(),fallback=missing)}
    # Balance speed/attempt strata with square-root weighting of their counts.
    _,inverse,n=np.unique(np.column_stack((d['A'],d['retry'])),axis=0,return_inverse=True,return_counts=True)
    p=1./np.sqrt(n[inverse.ravel()])
    for sd in SEEDS:
        draw=np.random.default_rng(sd).choice(len(p),size=(STEPS,BATCH),p=p/p.sum())
        cfg['draws'][sd]=hashlib.sha256(draw.tobytes()).hexdigest()
        ids=torch.as_tensor(draw,dtype=torch.long,device='cuda')
        for group in ('Full','Head','BC'):
            key=f'{group}_{sd}'
            scores[key]=train(group,sd,policy,ref,init['BC' if group=='BC' else 'Full'],tr,va,ids)
    save(RUN/'summary.json',dict(config=cfg,metrics=scores))
    print('TRAIN54_DONE',len(scores),flush=True)

if __name__=='__main__':main()
