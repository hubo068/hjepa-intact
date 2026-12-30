"""Offline evaluation of conditional object forecasts. No truth enters the model."""
import numpy as np
import torch

from net65 import INPUT
from objects68 import evaluate,labels,events
from sensor65 import tcp
from schedule68 import ROOT,read


def forecast(net,x,commands,step=256):
    parts=[]
    with torch.inference_mode():
        for start in range(0,len(commands),step):
            sl=slice(start,start+step)
            batch={k:x[k][sl] for k in INPUT}
            parts.append([p.cpu().numpy() for p in net.forecast(batch,commands[sl])])
    return [np.concatenate(seq,axis=0) for seq in zip(*parts)]


def compare(net,d,device="cuda"):
    n=len(d["ids"])
    assert n%10==0
    inputs={k:torch.as_tensor(d[k].reshape(-1,*d[k].shape[2:]),device=device,
                  dtype=torch.long if k in ("ids","skills") else torch.float) for k in INPUT}
    labels0={k:d["object_"+k].reshape(-1,*d["object_"+k].shape[2:]) for k in
             ("future","valid","risk","hold","lost")}
    y=torch.as_tensor(d["y"],device=device,dtype=torch.float32)
    swap=y.view(-1,10,114,5,14).roll(1,1).reshape(-1,5,14)
    out={}
    for name,cmd in (("normal",y.view(-1,5,14)),("swapped",swap)):
        pred=forecast(net,inputs,cmd)
        out[name]=evaluate(labels0,*pred)
    # Same evaluation masks, constant classifiers. No privileged positions.
    valid=labels0["valid"]
    out["constants"]=evaluate(labels0,np.zeros_like(labels0["future"]),labels0["risk"],np.zeros_like(valid))
    for metric in out["constants"].values():
        del metric["xyz_mm"],metric["relative_mm"]
    return out


def logged(job):
    folder=ROOT/job["run"]
    cfg=read(folder/"config.json")
    assert cfg["job"]==job
    with np.load(folder/"deployed.npz") as h,np.load(folder/"state.npz") as z:
        d={k:h[k] for k in INPUT}
        d["y"]=tcp(h["sent"]).astype(np.float32)
        a,o=z["arm"],z["objects"]
    lab=[labels(a[:,i],o[:,i],cfg["objects"],d["ids"][i]) for i in range(10)]
    for k in lab[0]:
        d["object_"+k]=np.stack([v[k] for v in lab])
    ev=[events(a[:,i],o[:,i],cfg["objects"]) for i in range(10)]
    return d,ev
