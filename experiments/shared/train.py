"""V0.2–0.4 offline experiments with a common held-out comparison."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from audit import ROOT, OUT, SEED, save, load
from features import CACHE
from policy import Frames, BC, Agent, GoalNet, errors, restore
from goal import freeze_for_goal, goal_loss


def seed(value=SEED):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.set_float32_matmul_precision("high")
    torch.backends.mha.set_fastpath_enabled(False)


def amp():
    return torch.autocast("cuda",dtype=torch.bfloat16)


def dump(folder, model, metrics):
    tmp = folder/"model.part"
    torch.save(model.state_dict(),tmp)
    tmp.replace(folder/"best.pt")
    save(folder/"best.json",metrics)


def log(folder, record):
    text = json.dumps(record,allow_nan=False)
    with (folder/"curve.jsonl").open("a") as f:
        print(text,file=f)
    print(folder.name, text)


def optimize(model, steps, lr):
    opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.001,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=lr*.08)
    return opt,sched


def update(loss,model,opt,sched):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    sched.step()


def batches(idx,batch):
    order = torch.randperm(len(idx),device=idx.device)
    yield from idx[order].split(batch)


@torch.no_grad()
def measure_bc(model,data,idx):
    model.eval()
    prediction = []
    with amp():
        for ix in idx.split(512):
            prediction.append(model(data.visual[ix],data.state[ix],data.anchor[ix]))
    return errors(torch.cat(prediction),data.target(idx),data.std)


def fit_bc(root, train, val, residual=False, single=False):
    seed()
    folder = root/("overfit" if single else "bc_delta" if residual else "bc")
    folder.mkdir()
    model = BC(residual).cuda()
    idx = train.starts[4]
    batch = 64 if single else 256
    epochs = 100 if single else 10
    steps = epochs*math.ceil(len(idx)/batch)
    opt,sched = optimize(model,steps,3e-4)
    save(folder/"config.json",dict(batch=batch,epochs=epochs,windows=len(idx),lr=.0003,
                                   residual=residual,seed=SEED,episodes=train.episodes))
    best = float("inf")
    initial = measure_bc(model,val,val.starts[4])
    log(folder,dict(epoch=0,**initial))
    for epoch in range(1,epochs+1):
        model.train()
        running = torch.zeros((),device="cuda")
        for ix in batches(idx,batch):
            with amp():
                y = model(train.visual[ix],train.state[ix],train.anchor[ix])
                loss = F.smooth_l1_loss(y.float(),train.target(ix))
            update(loss,model,opt,sched)
            running += loss.detach()*len(ix)
        if single and epoch%10:
            continue
        record = dict(epoch=epoch,train_loss=running.item()/len(idx),**measure_bc(model,val,val.starts[4]))
        log(folder,record)
        if record["norm_mae"] < best:
            best = record["norm_mae"]
            dump(folder,model,record)
    if single and best >= .1*initial["norm_mae"]:
        raise RuntimeError("Single episode fit failed to reduce normalized MAE by 90%")


@torch.no_grad()
def latents(model,data):
    model.eval()
    with amp():
        return torch.cat([model.encoder(v,s).float() for v,s in
                          zip(data.visual.split(768),data.state.split(768))])


@torch.no_grad()
def measure_world(model,data,z):
    """Evaluation uses one first action block per distinct start."""
    idx = data.starts[35]
    agent = model.control
    sums = torch.zeros(3,device="cuda")
    goals,locals_ = [],[]
    with amp():
        for ix in idx.split(256):
            at,a,prev = data.clip(ix)
            states = z[at]
            now, nxt = states[:,:-1],states[:,1:]
            pred = agent.predict(now,a)
            wrong = agent.predict(now,a.roll(1,0))
            for j,candidate in enumerate((pred,now,wrong)):
                sums[j] += F.mse_loss(candidate.float(),nxt.float())*len(ix)
            goals.append(agent.direct(now[:,0],states[:,-1],prev[:,0]))
            locals_.append(agent.direct(now[:,0],nxt[:,0],prev[:,0]))
    y = data.target(idx)
    forward,copy,swapped = (sums/len(idx)).tolist()
    var = z.std(dim=0)
    centered = z-z.mean(0)
    eig = torch.linalg.eigvalsh(centered.T @ centered/len(z)).clamp_min(0)
    return dict(goal=errors(torch.cat(goals),y,data.std),
                local=errors(torch.cat(locals_),y,data.std),
                forward_mse=forward,copy_mse=copy,shuffled_action_mse=swapped,
                latent_std=var.mean().item(),participation_ratio=(eig.sum()**2/eig.square().sum()).item())


def fit_intact(root,train,val):
    seed()
    folder = root/"intact"
    folder.mkdir()
    model = Agent().cuda()
    model.encoder.load_state_dict(restore(BC,root/"bc").encoder.state_dict())
    idx = train.starts[35]
    batch = 32
    epochs = 2
    steps = epochs*math.ceil(len(idx)/batch)
    opt,sched = optimize(model,steps,1e-4)
    save(folder/"config.json",dict(batch=batch,epochs=epochs,windows=len(idx),lr=.0001,
            seed=SEED,init="bc encoder",w_sig=.02,w_local=.1,w_goal=.05,trainable_visual=False))
    best = float("inf")
    step = 0
    for epoch in range(1,epochs+1):
        model.train()
        running = torch.zeros(6,device="cuda")
        count = 0
        for ix in batches(idx,batch):
            with amp():
                out = model(train,ix)
            update(out["loss"],model,opt,sched)
            step += 1
            keys = ["loss","forward_mse","copy_mse","sigreg","local","goal"]
            running += torch.stack([out[k].detach() for k in keys])
            count += 1
            if step%500 == 0 or step == steps:
                log(folder,dict(step=step,train=dict(zip(keys,(running/count).tolist()))))
                running.zero_()
                count = 0
        record = dict(epoch=epoch,step=step,**measure_world(model,val,latents(model,val)))
        log(folder,record)
        if record["goal"]["norm_mae"]<best:
            best = record["goal"]["norm_mae"]
            dump(folder,model,record)


def fit_goal(root,model,train,val):
    seed()
    folder = root/"goal20"
    folder.mkdir()
    freeze_for_goal(model)
    tr,va = latents(model,train),latents(model,val)
    gen = GoalNet().cuda()
    idx = train.starts[20]
    batch,epochs = 128,5
    opt,sched = optimize(gen,epochs*math.ceil(len(idx)/batch),3e-4)
    save(folder/"config.json",dict(batch=batch,epochs=epochs,lr=.0003,seed=SEED,
        horizon=20,windows=len(idx),conditioned=False,stage_labels=False))
    best = float("inf")
    for epoch in range(1,epochs+1):
        gen.train()
        for ix in batches(idx,batch):
            with amp():
                out = goal_loss(gen,model.control,tr[ix],tr[ix+20],train.prev(ix),train.target(ix))
            update(out["loss"],gen,opt,sched)
        gen.eval()
        v = val.starts[20]
        with torch.no_grad(),amp():
            mu,dz = [],[]
            for ix in v.split(512):
                delta = gen(va[ix])
                dz.append(delta.float())
                mu.append(model.control.direct(va[ix],va[ix]+delta,val.prev(ix)))
            record = dict(epoch=epoch,**errors(torch.cat(mu),val.target(v),val.std),
                     latent_mse=F.mse_loss(va[v]+torch.cat(dz),va[v+20]).item(),
                     copy_mse=F.mse_loss(va[v],va[v+20]).item())
        log(folder,record)
        if record["norm_mae"] < best:
            best = record["norm_mae"]
            dump(folder,gen,record)


@torch.no_grad()
def compare(root,model,val):
    z = latents(model,val)
    idx = val.starts[35]
    y = val.target(idx)
    ctrl = model.control
    gen = restore(GoalNet,root/"goal20")
    bc = restore(BC,root/"bc")
    delta = restore(lambda: BC(True),root/"bc_delta")
    # A global permutation removes within-episode correlation from the view and goal controls.
    perm = idx.roll(len(idx)//2)
    results = {}
    def add(key,pred):
        results.setdefault(key,[]).append(pred.float())
    with amp():
        for ix,j in zip(idx.split(512),perm.split(512)):
            v,s,anchor = val.visual[ix],val.state[ix],val.anchor[ix]
            add("hold",anchor[:,None].expand(-1,5,14))
            add("bc",bc(v,s,anchor))
            add("bc_delta",delta(v,s,anchor))
            add("bc_delta_wrong_views",delta(val.visual[j],s,anchor))
            now, prev = z[ix],val.prev(ix)
            add("no_goal",ctrl.direct(now,now,prev))
            add("local5_oracle",ctrl.direct(now,z[ix+5],prev))
            add("goal35_oracle",ctrl.direct(now,z[ix+35],prev))
            add("goal20_oracle",ctrl.direct(now,z[ix+20],prev))
            add("goal20_wrong",ctrl.direct(now,z[j+20],prev))
            add("goal20_generated",ctrl.direct(now,now+gen(now),prev))
    report = dict(split="validation",windows=len(idx),episodes=len(val.episodes),
                  history="recorded previous actions only",block=5,
                  metrics={key:errors(torch.cat(pred),y,val.std) for key,pred in results.items()})
    save(root/"comparison.json",report)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("overfit","full","compare"))
    parser.add_argument("run")
    args = parser.parse_args()
    seed()
    root = ROOT/"runs"/args.run
    print("stage",args.stage,"device",torch.cuda.get_device_name(),"run",args.run)
    if args.stage == "overfit":
        root.mkdir()
        save(root/"input.json",dict(seed=SEED,partition=load(OUT/"split.json"),
            norm=load(OUT/"norm.json"),vision=load(CACHE/"config.json"),torch=torch.__version__,
            code=(ROOT/f"logs/{args.run}.sha256").read_text()))
        demo = Frames("train",limit=1)
        fit_bc(root,demo,demo,single=True)
        return
    val = Frames("val")
    if args.stage == "full":
        assert (root/"overfit/best.json").is_file()
        tr = Frames("train")
        fit_bc(root,tr,val)
        fit_bc(root,tr,val,residual=True)
        fit_intact(root,tr,val)
        model = restore(Agent,root/"intact")
        fit_goal(root,model,tr,val)
    compare(root,restore(Agent,root/"intact"),val)


if __name__ == "__main__":
    main()
