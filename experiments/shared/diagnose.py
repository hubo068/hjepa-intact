"""Matched controls on frozen representations. No changes to first-round checkpoints."""
import argparse

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from audit import ROOT, OUT, load, save
from train import seed, update, optimize, latents, batches, log, dump, amp
from policy import Agent, BC, Frames, GoalNet, errors, restore
from goal import freeze_for_goal


class Probe(nn.Module):
    """Compare recorded history, vision and goal horizon with equal head size."""
    def __init__(self, goal=False):
        super().__init__()
        self.is_goal = goal
        self.mlp = nn.Sequential(nn.Linear(384+70+14,1024),nn.GELU(),nn.Linear(1024,1024),
                                 nn.GELU(),nn.Linear(1024,384 if goal else 70))

    def forward(self,z,prev,anchor,ctrl):
        velocity = (prev-anchor[:,None]).flatten(1)*5
        pred = self.mlp(torch.cat((z,velocity,anchor),1))
        if self.is_goal:
            return ctrl.direct(z,z+pred,prev),pred
        return anchor[:,None]+.2*pred.view(-1,5,14),None


def predict(net,ctrl,z,data,i,mode,history=None):
    prev = data.prev(i) if history is None else history
    if mode == "history_only":
        z = torch.zeros_like(z)
    return net(z,prev,data.anchor[i],ctrl)


def fit(folder,tr,va,model,z,zv,mode,horizon):
    seed()
    path = folder/mode
    path.mkdir()
    net = Probe(horizon>0).cuda()
    idx = tr.starts[35]
    batch = 256
    epochs = 6
    opt,sch = optimize(net,epochs*((len(idx)+batch-1)//batch),.0003)
    best = float("inf")
    save(path/"config.json",dict(mode=mode,horizon=horizon,batch=batch,epochs=epochs,lr=.0003,
          training_windows=len(idx),history="previous five expert actions",frozen_encoder=True))
    for epoch in range(1,epochs+1):
        net.train()
        for i in batches(idx,batch):
            with amp():
                p,d = predict(net,model.control,z[i],tr,i,mode)
                loss = F.smooth_l1_loss(p.float(),tr.target(i))
                if horizon:
                    loss = loss + F.mse_loss(d.float(),z[i+horizon]-z[i])
            update(loss,net,opt,sch)
        net.eval()
        with torch.no_grad(),amp():
            v = va.starts[35]
            mu = torch.cat([predict(net,model.control,zv[i],va,i,mode)[0] for i in v.split(512)])
            record = dict(epoch=epoch,**errors(mu,va.target(v),va.std))
            log(path,record)
            if record["norm_mae"] < best:
                best = record["norm_mae"]
                dump(path,net,record)
    return restore(lambda: Probe(horizon>0),path)


@torch.no_grad()
def evaluate(root,folder,va,model,z,nets):
    ctrl = model.control
    bc = restore(lambda:BC(True),root/"bc_delta")
    goal = restore(GoalNet,root/"goal20")
    idx = va.starts[35]
    y = va.target(idx)
    pred = {}
    def add(name,x):
        pred.setdefault(name,[]).append(x.float())
    with amp():
        for i,j in zip(idx.split(512),idx.roll(len(idx)//2).split(512)):
            now,prev = z[i],va.prev(i)
            wrong = model.encoder(va.visual[j],va.state[i])
            add("bc_delta",bc(va.visual[i],va.state[i],va.anchor[i]))
            add("generated20",ctrl.direct(now,now+goal(now),prev))
            add("generated20_wrong_views",ctrl.direct(wrong,wrong+goal(wrong),prev))
            add("generated20_flat_history",ctrl.direct(now,now+goal(now),va.anchor[i,None].expand(-1,5,-1)))
            for h in range(5,36,5):
                add(f"oracle_{h}",ctrl.direct(now,z[i+h],prev))
            # Last prior action equals the current state in this release. Extrapolate a single
            # observed derivative and hold the initial pose until two historical actions exist.
            speed = torch.where((va.clock[i]>=2)[:,None],prev[:,-1]-prev[:,-2],0.)
            add("linear",va.anchor[i,None]+speed[:,None]*(1+va.steps)[None,:,None])
            for name,net in nets.items():
                add(name,predict(net,ctrl,now,va,i,name)[0])
                if name != "history_only":
                    add(name+"_wrong_views",predict(net,ctrl,wrong,va,i,name)[0])
    pred = {k:torch.cat(v) for k,v in pred.items()}
    pooled = {k:errors(p,y,va.std) for k,p in pred.items()}
    # Paired comparisons resample episodes rather than treating adjacent windows as independent.
    per_ep = {k:np.array([x.mean().item() for x in (p-y).abs().split([n-35 for n in va.lengths])])
              for k,p in pred.items()}
    draw = np.random.default_rng(20261226).integers(0,len(va.episodes),size=(10000,len(va.episodes)))
    paired = {}
    for name,baseline in (("history_vision","history_only"),("history_vision","bc_delta"),
            ("history_goal5","history_goal20"),("history_goal5","history_only"),
            ("history_goal5","bc_delta"),("history_goal5","history_vision"),
            ("history_goal5_wrong_views","history_goal5")):
        diff = per_ep[name]-per_ep[baseline]
        paired[f"{name} minus {baseline}"] = dict(mean=float(diff.mean()),wins=int((diff<0).sum()),
            paired_bootstrap_95=np.percentile(diff[draw].mean(1),[2.5,97.5]).tolist())
    save(folder/"by_episode.json",dict(ids=va.episodes,mae={k:v.tolist() for k,v in per_ep.items()}))
    report = dict(episodes=len(va.episodes),windows=len(idx),metrics=pooled,paired_macro=paired)
    save(folder/"diagnostics.json",report)
    print({name:round(v["norm_mae"],6) for name,v in pooled.items()})


@torch.no_grad()
def replay_history(folder,va,model,z,nets):
    """Re-feed predicted 5x14 chunks, always re-observing true recorded state and images."""
    lengths = torch.tensor(va.lengths, device=z.device)
    offset = lengths.cumsum(0)-lengths
    ctrl = model.control
    summary = {}
    for name,net in nets.items():
        histories = va.raw_zero.expand(len(lengths),5,14).clone()
        ys,teacher,feedback = [],[],[]
        with amp():
            for t in range(0,max(va.lengths)-4,5):
                active = t+4 < lengths
                ix = offset[active]+t
                mu = predict(net,ctrl,z[ix],va,ix,name,histories[active])[0].float()
                teacher.append(predict(net,ctrl,z[ix],va,ix,name)[0].float())
                feedback.append(mu)
                histories[active] = mu
                ys.append(va.target(ix))
        y = torch.cat(ys)
        summary[name] = dict(blocks=len(y),teacher=errors(torch.cat(teacher),y,va.std),
                             feedback=errors(torch.cat(feedback),y,va.std))
    save(folder/"feedback.json",summary)
    print("feedback",summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("source")
    args = parser.parse_args()
    folder,root = ROOT/"runs"/args.run,ROOT/"runs"/args.source
    folder.mkdir()
    save(folder/"source.json",dict(base=args.source,weights=(ROOT/f"logs/{args.source}.models.sha256").read_text()))
    seed()
    tr,va = Frames("train"),Frames("val")
    model = restore(Agent,root/"intact")
    freeze_for_goal(model)
    z,zv = latents(model,tr),latents(model,va)
    nets = {}
    for mode,h in (("history_only",0),("history_vision",0),("history_goal5",5),("history_goal20",20)):
        nets[mode] = fit(folder,tr,va,model,z,zv,mode,h)
    evaluate(root,folder,va,model,zv,nets)
    replay_history(folder,va,model,zv,nets)


if __name__=="__main__":
    main()
