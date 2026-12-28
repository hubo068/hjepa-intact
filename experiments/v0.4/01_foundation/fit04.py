"""Ablations of visual, phase and object conditioning. Same observed history, sampled at 4 Hz."""
import os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit import ROOT,save,load,OUT
from observe import Observations,motion,prepare_frame
from diagnose import Probe
from policy import Agent,restore,errors
from train import amp,seed,latents,batches,optimize,update,dump,log
from goal import freeze_for_goal
from features import backbone,encode
from extract04 import partitions
from scene04 import detect,wrist
from phase04 import PhaseTracker,STAGES
import av

BASE=ROOT/"runs/train_20261226_183620"
PREV=ROOT/"runs/observe_20261226_192559"
MODES=("plain","scene","phase","full")


def signal(images, state, tracker):
    scene=detect(images[0])
    wr=np.stack([wrist(x) for x in images[1:]])
    phase=tracker.step(state,scene,wr)
    return np.concatenate((scene.ravel(),wr.ravel(),phase))


def mask(x,mode):
    if mode=="full": return x
    if mode=="plain": return torch.zeros_like(x)
    out=x.clone()
    if mode=="scene": out[:,24:]=0
    elif mode=="phase": out[:,:24]=0
    else: raise ValueError(mode)
    return out


class SceneGoal(nn.Module):
    """Produce the 384D target residual from measured features. Never takes labels."""
    def __init__(self):
        super().__init__()
        self.fields=nn.ModuleList(nn.Sequential(nn.Linear(d,h),nn.GELU()) for d,h in
                                  [(12,128),(12,128),(84+6+6,64),(9,32),(4,16),(3,16)])
        self.mlp=nn.Sequential(nn.Linear(768,1024),nn.GELU(),nn.Linear(1024,1024),
                               nn.GELU(),nn.Linear(1024,384))

    def forward(self,z,prev,anchor,x,ctrl):
        objs=x[:,:18].view(-1,3,2,3)
        block,paper=objs[:,:,0],objs[:,:,1]
        color=x[:,31:34]
        pick=lambda a:(a*color[...,None]).sum(1)
        offsets=(paper[:,:,:2]-block[:,:,:2])*(paper[:,:,2:]*block[:,:,2:])
        slots=(torch.cat((block.flatten(1),pick(block)),1),
               torch.cat((paper.flatten(1),pick(paper)),1),
               torch.cat(((prev-anchor[:,None]).flatten(1)*5,anchor,x[:,18:24],offsets.flatten(1)),1),
               torch.cat((x[:,24:31],x[:,36:37],x[:,39:40]),1),
               torch.cat((color,x[:,37:38]),1),
               torch.cat((x[:,34:36],x[:,38:39]),1))
        dz=self.mlp(torch.cat([z]+[layer(a) for layer,a in zip(self.fields,slots)],1))
        return ctrl.direct(z,z+dz,prev),dz


class Signals(Observations):
    def __init__(self,split,source):
        super().__init__(split)
        assert self.episodes==partitions()[split]
        rows=[]
        for ep,n in zip(self.episodes,self.lengths):
            signals=np.load(source/f"{ep:03}.npy",allow_pickle=False)
            assert signals.shape==((n+4)//5,40)
            rows.append(np.repeat(signals,5,axis=0)[:n])
        self.x=torch.as_tensor(np.vstack(rows),device=self.device)
        ix=self.starts[35]
        self.ids=ix[self.clock[ix]%5==0]


def predict(net,model,d,z,i,features):
    return net(z[i],d.prev(i),d.anchor[i],features,model.control)[0]


def fit(folder,model,tr,va,z,zv,mode):
    seed()
    path=folder/mode
    path.mkdir()
    epochs,batch=12,256
    net=SceneGoal().cuda()
    opt,sch=optimize(net,epochs*((len(tr.ids)+batch-1)//batch),.0003)
    best=1e10
    for epoch in range(1,epochs+1):
        net.train()
        for i in batches(tr.ids,batch):
            with amp():
                mu,dz=net(z[i],tr.prev(i),tr.anchor[i],mask(tr.x[i],mode),model.control)
                loss=F.mse_loss(dz.float(),z[i+5]-z[i])+F.smooth_l1_loss(mu.float(),tr.target(i))
            update(loss,net,opt,sch)
        net.eval()
        with torch.no_grad(),amp():
            mu=torch.cat([predict(net,model,va,zv,i,mask(va.x[i],mode)) for i in va.ids.split(512)])
            record=dict(epoch=epoch,**errors(mu,va.target(va.ids),va.std))
            log(path,record)
            if record["norm_mae"]<best:
                best=record["norm_mae"]
                dump(path,net,record)
    return restore(SceneGoal,path)


@torch.no_grad()
def compare(folder,va,z,model,nets):
    idx=va.ids
    ctrl=model.control
    previous={k:restore(lambda:Probe(k=="observed_goal5"),PREV/k) for k in ("observed_bc","observed_goal5")}
    outputs={}
    def add(name,p):
        outputs.setdefault(name,[]).append(p.float())
    with amp():
        for i,j in zip(idx.split(512),idx.roll(len(idx)//2).split(512)):
            for name,net in previous.items():
                add(name,net(z[i],va.prev(i),va.anchor[i],ctrl)[0])
            for name,net in nets.items():
                add(name,predict(net,model,va,z,i,mask(va.x[i],name)))
            for name,x in (("wrong_signals",va.x[j]),("no_phase",mask(va.x[i],"scene")),
                           ("no_scene",mask(va.x[i],"phase"))):
                add(name,predict(nets["full"],model,va,z,i,x))
            for c in range(3):
                x=va.x[i].clone()
                x[:,31:34]=0
                x[:,31+c]=1
                x[:,37]=1
                add("color"+str(c),predict(nets["full"],model,va,z,i,x))
    outputs={k:torch.cat(v) for k,v in outputs.items()}
    y=va.target(idx)
    valid=(va.x[idx,31:34].sum(1)>0)&(va.x[idx,:18].reshape(-1,3,2,3)[:,:,1,2]>.5).all(1)
    color_delta=torch.stack([(outputs["color"+str(a)]-outputs["color"+str(b)]).abs().mean((1,2))
                              for a,b in [(0,1),(1,2),(0,2)]]).mean(0)
    report=dict(blocks=len(idx),episodes=len(va.episodes),
                color_swap=dict(windows=int(valid.sum()),normalized_change=float(color_delta[valid].mean()) if valid.any() else None),
                metrics={k:errors(p,y,va.std) for k,p in outputs.items() if not k.startswith("color")},
                stage_mae={})
    for j,k in enumerate(STAGES):
        sel=va.x[idx,24+j]>0
        if sel.any():
            report["stage_mae"][k]=dict(n=int(sel.sum()),**{m:float((outputs[m][sel]-y[sel]).abs().mean())
                        for m in ("plain","full","observed_bc")})
    lengths=[len(range(0,n-35,5)) for n in va.lengths]
    ep={k:np.array([float(a.mean()) for a in (p-y).abs().split(lengths)]) for k,p in outputs.items()}
    save(folder/"episodes.json",dict(ids=va.episodes,mae={k:v.tolist() for k,v in ep.items()}))
    draw=np.random.default_rng(20261226).integers(0,45,size=(10000,45))
    for m in ("plain","observed_bc","observed_goal5","wrong_signals"):
        diff=ep["full"]-ep[m]
        report["full_minus_"+m]=dict(wins=int((diff<0).sum()),mean=float(diff.mean()),
                paired95=np.percentile(diff[draw].mean(1),[2.5,97.5]).tolist())
    save(folder/"goal04.json",report)
    print({key:v["norm_mae"] for key,v in report["metrics"].items()})


class Live04:
    """Local simulator or recorded data only. One controller per connection."""
    def __init__(self,folder):
        seed()
        self.dino=backbone()
        self.model=restore(Agent,BASE/"intact")
        self.goal=restore(SceneGoal,folder/"full")
        n=load(BASE/"input.json")["norm"]
        self.sm,self.ss,self.am,self.std=[torch.tensor(n[k][s],device="cuda") for k in
                    ("state","action") for s in ("mean","std")]
        self.reset()

    def reset(self):
        self.prev=None
        self.latest=None
        self.tracker=PhaseTracker()

    @torch.inference_mode()
    def step(self,images,state):
        frames=[av.VideoFrame.from_ndarray(np.ascontiguousarray(x),format="rgb24") for x in images]
        v=encode(self.dino,np.stack([prepare_frame(f) for f in frames]))[None]
        s=torch.as_tensor(state,device="cuda",dtype=torch.float32)[None]
        a=(s-self.am)/self.std
        prev=(-self.am/self.std).expand(1,5,14) if self.prev is None else motion(self.prev,a)
        x=torch.as_tensor(signal(images,state,self.tracker),device="cuda")[None]
        with amp():
            z=self.model.encoder(v,(s-self.sm)/self.ss)
            mu,dz=self.goal(z,prev,a,x,self.model.control)
        self.latest=(z,prev,dz)
        self.prev=a
        prediction=(mu[0].float()*self.std+self.am).cpu().numpy()
        if not np.isfinite(prediction).all(): raise ValueError("invalid model output")
        return prediction


def main():
    folder=ROOT/"runs"/os.environ["RUN"]
    source=ROOT/"runs"/os.environ["INDEX"]
    assert load(source/"index04.json")["val"]["episodes"]==45
    assert load(OUT/"norm.json")==load(BASE/"input.json")["norm"]
    folder.mkdir()
    seed()
    model=restore(Agent,BASE/"intact")
    freeze_for_goal(model)
    tr,va=Signals("train",source),Signals("val",source)
    save(folder/"config.json",dict(data=source.name,model=BASE.name,seed=20261226,train=len(tr.ids),
             validation=len(va.ids),horizon=5,stride=5,max_epochs=12,lr=.0003,batch=256,modes=MODES))
    z,zv=latents(model,tr),latents(model,va)
    nets={m:fit(folder,model,tr,va,z,zv,m) for m in MODES}
    compare(folder,va,zv,model,nets)


if __name__=="__main__":
    main()
