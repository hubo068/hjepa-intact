"""V0.5.2 follow-up: paired goal supervision, equal-step ablation study.
No simulator access during training; the evaluation panel is never loaded.
"""
from pathlib import Path
import json,time,copy,hashlib
import numpy as np
import torch
from torch.nn import functional as F
from train import seed
from fit04 import BASE
from policy import Agent,restore
from audit import OUT
from net53 import Goal53,sha,restore53
from space53 import features,action_label,decode,tools,SCALE
from scipy.spatial.transform import Rotation

BASELINE=Path('weights/v050_skill')
GROUPS=['One','Abs','Head','Full','BC','Random']
NSTEP=1400
BATCH=128
SEEDS=[601,602,603]
OUTW=Path('weights/v052p')
OUTR=Path('runs/v052p_fit')
DATA=Path('cache/v052p')

def load(path):return json.loads(Path(path).read_text())
def save(path,d):
    with path.open('x') as f:json.dump(d,f,indent=1,allow_nan=False)
def tensor(v):return torch.as_tensor(v,device='cuda',dtype=torch.float32)
def read(part,meta):
    p=DATA/(part+'.npz')
    assert part in ('train','val') and sha(p)==meta['files'][p.name]
    data=dict(np.load(p,allow_pickle=False))
    roots=np.unique(data['seed'])
    expected=np.array([(s,c,q) for s in roots for c in (0,2) for q in range(4,28)])
    assert np.array_equal(expected,np.column_stack([data[k] for k in ('seed','color','q')]))
    assert all(meta['split'][str(s)]==part for s in roots)
    assert np.array_equal(data['color'],data['x'][:,116:119].argmax(1))
    extra=features(data['q'],data['color'],data['target'],data['state'])
    x=[tensor(data[k]) for k in ('z','anchor','prev','x')]+[tensor(extra)]
    y=[tensor(action_label(data['y'],data['target'],u)) for u in (False,True)]
    return dict(meta=data,x=x,y=y,roots=roots)

def mask_single(idx):
    # Ordered pairs of 24-packet traces per root. Alternate which colour is shown.
    return (idx//48)*48+((idx//48)%2)*24+idx%24

@torch.no_grad()
def measure(net,ctrl,v,ab):
    net.eval()
    pred=torch.cat([net(ctrl,*chunk) for chunk in zip(*[x.split(256) for x in v['x']])])
    assert torch.isfinite(pred).all()
    d=v['meta']
    ref=tools(d['y'][:,:,7:])
    predworld=decode(pred.cpu().numpy(),d['target'],ab)
    act=tools(predworld)
    dist=np.linalg.norm(act[:,:,:3]-ref[:,:,:3],axis=2)*1000
    rot=np.rad2deg((Rotation.from_rotvec(act[:,:,3:6].reshape(-1,3))*Rotation.from_rotvec(
                      ref[:,:,3:6].reshape(-1,3)).inv()).magnitude()).reshape(-1,5)
    jaw=abs(predworld[:,:,6]-d['y'][:,:,13])
    def report(ix):
        return dict(n=int(ix.sum()),tcp_mm=float(dist[ix].mean()),tcp95_mm=float(np.percentile(dist[ix],95)),
            rot_deg=float(rot[ix].mean()),jaw=float(jaw[ix].mean()))
    q=d['q']
    subsets=dict(all=q>=4,approach=q<12,align=(q>=12)&(q<16),close=(q>=16)&(q<19),
        lift=(q>=19)&(q<=22),hold=q>=23,red=d['color']==0,green=d['color']==2)
    out={k:report(a) for k,a in subsets.items()}
    out['per_root']={str(s):report(d['seed']==s) for s in v['roots']}
    out['preclose_fraction']=float((predworld[q<16,:,6]<2.3).mean())
    out['reopen_fraction']=float((predworld[q>=19,:,6]>2.5).mean())
    return out

def fit(g,sd,policy,baseline,tr,va,init,idx):
    seed(sd)
    policy.load_state_dict(baseline,strict=True)
    policy.requires_grad_(False).eval()
    policy.zero_grad(set_to_none=True)
    ctrl=policy.control
    net=Goal53(g=='BC').cuda()
    net.trunk.load_state_dict(init[g=='BC'])
    if g=='Random':
        for layer in ctrl.actor:
            if isinstance(layer,torch.nn.Linear):layer.reset_parameters()
    before=copy.deepcopy(ctrl.actor.state_dict())
    update=g not in ('BC','Head')
    params=[dict(params=net.parameters(),lr=3.e-4,weight_decay=.001)]
    if update:
        ctrl.actor.requires_grad_(True)
        params.append(dict(params=ctrl.actor.parameters(),lr=6.e-5,weight_decay=0.))
    opt=torch.optim.AdamW(params,fused=True)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,NSTEP,eta_min=1.e-6)
    ab=g=='Abs'
    y=tr['y'][int(ab)]
    trace=[]
    weights=tensor([2.,2.5,2.,.5,.5,.5,1.25])
    # Every model sees the same batch-index order. One maps both colours to one.
    draws=mask_single(idx) if g=='One' else idx
    net.train()
    normvars=list(net.parameters())+(list(ctrl.actor.parameters()) if update else [])
    start=time.monotonic()
    for i,select in enumerate(draws,1):
        opt.zero_grad(set_to_none=True)
        vs=[v[select] for v in tr['x']]
        pred=net(ctrl,*vs)
        loss=(F.smooth_l1_loss(pred,y[select],beta=.045,reduction='none')*weights).mean()
        loss.backward()
        if i==1 or i%200==0:
            def mag(m):
                a=[p.grad.detach().square().sum() for p in m.parameters() if p.grad is not None]
                return float(torch.stack(a).sum().sqrt()) if a else 0.
            h,a=mag(net),mag(ctrl.actor)
            assert h>0 and (a>0)==update
            trace.append(dict(step=i,loss=float(loss),head_gradient=h,actor_gradient=a))
        torch.nn.utils.clip_grad_norm_(normvars,1.,error_if_nonfinite=True)
        opt.step()
        lr.step()
    for k,t in policy.state_dict().items():
        if not k.startswith('control.actor.'):assert torch.equal(t,baseline[k]),k
    diff=max(float((x-before[k]).abs().max()) for k,x in ctrl.actor.state_dict().items())
    assert (diff>0)==update
    for k in ('4.weight','4.bias'):assert torch.equal(before[k][70:],ctrl.actor.state_dict()[k][70:])
    for p in net.parameters():assert torch.isfinite(p).all()
    key=g+'_'+str(sd)
    path=OUTW/(key+'.pt')
    torch.save(dict(version='v052p',group=g,seed=sd,net=net.state_dict(),actor=ctrl.actor.state_dict(),
                    encoder=ctrl.action_encoder.state_dict()),path)
    metrics=measure(net,ctrl,va,ab)
    loaded,name=restore53(ctrl,path)
    b=measure(loaded,ctrl,va,ab)
    assert name==g and abs(b['all']['tcp_mm']-metrics['all']['tcp_mm'])<1.e-5
    report=dict(group=g,seed=sd,steps=NSTEP,sha256=sha(path),validation=metrics,
              actor_update=update,max_actor_delta=diff,other_modules_frozen=True,variance_rows_frozen=True,
              head_parameters=sum(p.numel() for p in net.parameters()),trace=trace,seconds=time.monotonic()-start)
    save(OUTR/(key+'.json'),report)
    print(key,round(report['seconds'],1),'tcp/rot/jaw',*[round(metrics['all'][k],4) for k in
             ('tcp_mm','rot_deg','jaw')],'align',round(metrics['align']['tcp_mm'],3),'hold',round(metrics['hold']['tcp_mm'],3),flush=True)
    return report

def main():
    seed()
    meta=load(DATA/'metadata.json')
    chk=load('runs/v051_check/check.json')
    assert meta['norm_sha256']==chk['norm_sha256']==sha(OUT/'norm.json')
    assert chk['split_sha256']==sha(OUT/'split.json')
    assert meta['weights_sha256']==sha(BASE/'intact/best.pt')==chk['base_sha256']
    assert sha(meta['plan'])==meta['plan_sha256']
    tr,va=[read(part,meta) for part in ('train','val')]
    assert set(tr['roots']).isdisjoint(va['roots'])
    assert len(tr['roots'])>=20 and len(va['roots'])>=3
    model=restore(Agent,BASE/'intact').requires_grad_(False).eval()
    baseline=copy.deepcopy(model.state_dict())
    paths=[BASELINE/('skill_'+method+'.pt') for method in ('intact','bc')]
    for p in paths:assert sha(p)==chk['heads'][p.stem]['sha256']
    init=[torch.load(p,map_location='cuda',weights_only=True) for p in paths]
    OUTR.mkdir()
    OUTW.mkdir()
    config=dict(version='v052p',seeds=SEEDS,deploy=601,groups=GROUPS,steps=NSTEP,batch=BATCH,
       split=chk['split_sha256'],norm=chk['norm_sha256'],cache=sha(DATA/'metadata.json'),
       training='Paired sim only. Same labels at 30Hz. Fixed final updates. One uses alternating single colour at each root.',
       lr=dict(head=.0003,actor=.00006),weights=[2.,2.5,2.,.5,.5,.5,1.25],
       code={k:sha(Path('src')/k) for k in ('net53.py','space53.py','features53.py','train53.py')},
       train=len(tr['x'][0]),val=len(va['x'][0]),draws={},init={p.stem:sha(p) for p in paths})
    scores={}
    print('TRAINING',config,flush=True)
    for sd in SEEDS:
        draw=np.random.default_rng(sd).integers(len(tr['x'][0]),size=(NSTEP,BATCH),dtype='int64')
        config['draws'][sd]=hashlib.sha256(draw.tobytes()).hexdigest()
        ids=torch.as_tensor(draw,device='cuda')
        for group in GROUPS:
            name=group+'_'+str(sd)
            scores[name]=fit(group,sd,model,baseline,tr,va,init,ids)
    avg={}
    for g in GROUPS:
        avg[g]={k:{m:float(np.mean([scores[g+'_'+str(sd)]['validation'][k][m] for sd in SEEDS]))
                     for m in ('tcp_mm','jaw','rot_deg')} for k in ('all','approach','align','close','lift','hold')}
    save(OUTR/'summary.json',dict(config=config,metrics=scores,average=avg))
    print('TRAINED',len(scores),flush=True)
if __name__=='__main__':main()
