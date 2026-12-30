"""Partitions and paired samples for full-skill supervision and outcome heads."""
import hashlib
import numpy as np
import torch

from baseline62 import digest
from design65 import TAGS, read, LOCK
from extract68 import CACHE, SOURCE

REGULAR=112
CORRECT=16
OTHER=56
RISK=8
STEPS=900


def load(tags,changed):
    tags=tuple(tags)
    assert tags in (tuple(TAGS[:7]),("dev",))
    blocks=[]
    for tag in tags:
        name=("fix_" if changed else "")+tag
        p=(CACHE if changed else SOURCE)/(name+".npz")
        record=read(p.with_suffix(".json"))
        label=CACHE/("label_"+name+".npz")
        stats=read(label.with_suffix(".json"))
        assert digest(p)==record["sha"]==stats["source"]
        assert digest(label)==stats["sha"]
        with np.load(p) as z,np.load(label) as y:
            b={k:z[k] for k in ("seed","robot","views","prev","goals","ids","skills","y")}
            assert b["seed"].tolist()==stats["seed"]==read(LOCK)["seeds"][tag]
            for k in ("future","valid","hold","lost","risk"):
                b["object_"+k]=y[k]
            teach=np.zeros((10,114,2),bool)
            if changed:
                for i,r in enumerate(record["rows"]):
                    if r["usable"]:
                        hand=int(r["task"]!="yellow")
                        teach[i,:,hand]=z["imitate"][i]
                        ix=teach[i,:,hand].nonzero()[0]
                        assert ix.size==6 and ix.min()==r["intervention"]["end"]-4
                        assert (b["ids"][i,ix,hand]>0).all()
            else:
                teach[z["valid"]]=True
            b["teach"]=teach
            b["fix"]=np.full((10,114),changed)
        blocks.append(b)
    data={k:np.concatenate([p[k] for p in blocks]) for k in blocks[0]}
    assert len(data["seed"])==len(set(data["seed"].tolist()))
    for n,word in ((1,"next"),(4,"far")):
        j=np.arange(114)+n
        data[word+"_valid"]=np.broadcast_to(j<114,(len(data["seed"]),114)).copy()
        data[word+"_views"]=data["views"][:,np.minimum(j,113)]
        if n==1:
            data[word+"_robot"]=data["robot"][:,np.minimum(j,113)]
    return data


def join(a,b):
    np.testing.assert_array_equal(a["seed"],b["seed"])
    return {k:np.concatenate([a[k],b[k]]) for k in a}


def tensors(d,device="cuda"):
    return {k:torch.as_tensor(v.reshape(-1,*v.shape[2:]),device=device,
                              dtype=torch.long if k in ("ids","skills") else torch.float)
            for k,v in d.items() if k!="seed"}


def indices(d,s,steps=STEPS,corrections=True):
    taught=d["teach"].any(-1).reshape(-1)
    fix=d["fix"].reshape(-1)
    loss=d["object_lost"].reshape(len(fix),-1).any(-1)
    rng=np.random.default_rng(s)
    def draw(mask,size):
        choices=np.flatnonzero(mask)
        assert len(choices)>0
        return rng.choice(choices,(steps,size))
    regular=draw(taught&~fix,REGULAR)
    extra=draw(taught&fix,CORRECT)
    # Keep all auxiliary draws fixed when the correction imitation is disabled.
    other=draw(np.ones_like(fix),OTHER)
    rare=draw(loss,RISK)
    if not corrections:
        extra=draw(taught&~fix,CORRECT)
    a=np.concatenate([regular,extra,other,rare],1)
    return a,hashlib.sha256(a.tobytes()).hexdigest()


def report(d):
    return dict(layouts=len(set(d["seed"].tolist())),trajectories=len(d["seed"]),
                original=int(((~d["fix"])&d["teach"].any(-1)).sum()),
                corrections=int((d["fix"]&d["teach"].any(-1)).sum()),
                positive=d["object_lost"].sum((0,1,2)).astype(int).tolist(),
                at_risk=d["object_risk"].sum((0,1,2)).astype(int).tolist())
