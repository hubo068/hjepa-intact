"""Fit a separate MuJoCo short-range policy by imitation of camera-driven demos.

Uses the same stage and waypoint selector, no teacher actions during evaluation.
The learned policy outputs a movement fraction along the current error vector and
a gripper setpoint. No INTACT weights are used. Development and evaluation seeds
are disjoint from each other and from the initial comparison.
"""
import os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from physics04 import episode,start
from table04 import VisualServo
from audit import ROOT,save

STAGES=("approach","lower","close","lift","carry","descend","open","retract","home")
DEMO=list(range(100,108))
EVAL=list(range(300,310))


def features(stage,d):
    return np.r_[np.linalg.norm(d)*10,np.eye(9)[STAGES.index(stage)]]


class Teacher(VisualServo):
    def reset(self):
        super().reset()
        self.samples=[]

    def local_move(self,stage,delta):
        move,grip=super().local_move(stage,delta)
        self.samples.append(np.r_[features(stage,delta),delta,move,grip/3])
        return move,grip


def network():
    return nn.Sequential(nn.Linear(10,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))


class LearnedTrack(VisualServo):
    def __init__(self,network):
        self.net=network.eval()

    @torch.inference_mode()
    def local_move(self,stage,delta):
        x=torch.tensor(features(stage,delta),dtype=torch.float32)
        alpha,grip=self.net(x).sigmoid().tolist()
        return delta*alpha,3*grip


def fit(data,path):
    torch.manual_seed(20261226)
    torch.set_num_threads(2)
    net=network()
    opt=torch.optim.AdamW(net.parameters(),lr=.008,weight_decay=.0001)
    a=torch.tensor(data,dtype=torch.float32)
    x,delta,move,grip=a.split([10,3,3,1],1)
    curve=[]
    for step in range(1601):
        logit,close=net(x).chunk(2,1)
        error=(delta*logit.sigmoid()-move)*1000
        loss=(error.square().sum(1)).mean()+2*F.binary_cross_entropy_with_logits(close,grip)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step%200==0:
            curve.append(dict(step=step,loss=float(loss.detach()),axis_mae_mm=float(error.detach().abs().mean())))
    save(path/"curve.json",curve)
    torch.save(net.state_dict(),path/"tracker.pt")
    policy=network()
    policy.load_state_dict(torch.load(path/"tracker.pt",weights_only=True))
    return policy.eval()


def main():
    root=ROOT/"runs"/os.environ["RUN"]
    root.mkdir()
    assert not set(DEMO).intersection(EVAL)
    save(root/"plan.json",dict(demo=DEMO,evaluation=EVAL,seed=20261226,stages=STAGES,
        inputs="measured distance to visually selected waypoint, stage one-hot",
        outputs="move fraction and closure fraction",max_blocks=160))
    data=[]
    for seed in DEMO:
        expert=Teacher()
        record=episode(root,seed,"demo",expert,steps=160)
        save(root/f"demo_{seed}.json",record)
        data.extend(expert.samples)
        print("demo",seed,record["success"],record["stage"],len(expert.samples))
    np.save(root/"training.npy",np.stack(data))
    policy=LearnedTrack(fit(np.stack(data),root))
    results=[]
    # Both controllers see the same JPEG transport on disjoint held-out layouts.
    for seed in EVAL:
        for name,p in (("adapted",policy),("reference",VisualServo())):
            with start(lambda:p) as port:
                r=episode(root,seed,name,p,port,160,record=seed==EVAL[0])
            save(root/f"{name}_{seed}.json",r)
            results.append(r)
            print(name,seed,r["n"],r["stage"],r["reason"],r["success"],r["blocks"])
    summary={"samples":len(data)}
    for name in ("adapted","reference"):
        rows=[r for r in results if r["kind"]==name]
        summary[name]=dict(trials=len(rows),success=sum(r["success"] for r in rows),
             placed=sum(r["n"] for r in rows),home=sum(r["home"] for r in rows),
             mean_blocks=float(np.mean([r["blocks"] for r in rows])),
             min_peak=float(min(min(r["peaks_m"]) for r in rows)))
    save(root/"adaptation.json",summary)
    print(summary)


if __name__=="__main__": main()
