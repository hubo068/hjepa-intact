"""Keep corrections within the same roots. Preserve every intervention and failure."""
from pathlib import Path
from zipfile import ZipFile
import sys
import json
import cv2
import numpy as np
import torch

from baseline62 import digest,save
from sensor65 import tcp,measurements,Vision,visual,small
from design65 import PROJECT,read,TAGS
from schedule68 import ROOT,LOCK,finished
from objects68 import labels,events
from score65 import score
from extract65 import DINO
from fit65 import CACHE as SOURCE

CACHE=PROJECT/"cache/v055f"
COLORS=("red","yellow","green")


def windows(j,src,d,arm,cmd,dino):
    seeds=j["seeds"]
    a,b=(v.transpose(1,0,2).reshape(10,118,5,14) for v in (arm,cmd))
    measured,previous=measurements(a,b)
    inputs=dict(robot=measured[:,3:-1],prev=previous[:,3:-1])
    views=[Vision() for _ in seeds]
    trace=[]
    with ZipFile(d/"views65.zip") as archive:
        assert len(archive.namelist())==114*3*10
        for q in range(118):
            frames=[]
            contexts=[]
            for i,v in enumerate(views):
                imgs=[]
                for cam in range(3):
                    key=f"{i}_{q:03}_{cam}.jpg"
                    data=(src/key).read_bytes() if q<=4 else archive.read(key)
                    rgb=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
                    if cam==0:
                        contexts.append(v.step(q,rgb))
                    if q>=4:
                        imgs.append(small(rgb))
                frames.extend(imgs)
            if q>=4:
                ids,skills,goals=map(np.stack,zip(*contexts))
                trace.append((ids,skills,goals,visual(dino,frames,"cuda")))
    inputs.update({k:np.stack(v,axis=1) for k,v in zip(("ids","skills","goals","views"),zip(*trace))})
    return dict(inputs,y=tcp(b[:,4:]).astype(np.float32))


def intervention(c,case,commands,arm,base_cmd,base_arm):
    # End indices are exclusive. The immediately following controller packet
    # observes the realized disturbance, and is the first eligible label.
    early=case.startswith("offset")
    start,end=(6,9) if early else (18,21)
    origin=4+28*c
    hand=int(c!=1)*7
    sl=slice(hand,hand+7)
    i=5*(origin+end)-1
    coord,sign={"offset+":(1,1),"offset-":(1,-1),"low":(2,-1),
                "soft":(6,1),"weak":(6,1)}[case]
    def change(a,b):
        return float((a[i,sl][coord]-b[i,sl][coord])*sign)
    cmd=change(commands,base_cmd)
    feedback=change(arm,base_arm)
    effective=((cmd>=.005 and feedback>=.003) if coord!=6 else (cmd>=.28 and feedback>=.20))
    return dict(begin=origin+start,end=origin+end,which=coord,delta=cmd,
                feedback=feedback,effective=bool(effective))


def process(tag,j,dino):
    assert tag in TAGS[:8] and finished(j)
    raw=j["run"]
    d=ROOT/raw
    src=ROOT/j["anchor"]
    assert j["anchor"]=="v055c_"+tag+"_capture"
    assert digest(src/"fork.npz")==j["fork_sha"]
    assert read(src/"config.json")["job"]["seeds"]==j["seeds"]
    assert max(read(d/"restore.json").values())<=1.e-4
    cfg=read(d/"config.json")
    with np.load(d/"state.npz") as z,np.load(d/"tx62.npz") as tx:
        arm,cmd,obj=z["arm"],z["commands"],z["objects"]
        assert not z["done"].any() and np.isfinite(arm).all()
        np.testing.assert_array_equal(cmd,tx["command_sent"])
        hits=z["success"]
    normal=ROOT/("v055c_"+tag+"_sort")
    with np.load(normal/"state.npz") as z:
        base_cmd,base_arm=z["commands"],z["arm"]
        for a,b in ((cmd,base_cmd),(arm,base_arm)):
            np.testing.assert_array_equal(a[:20],b[:20])
    assert digest(normal/"state.npz")==read(SOURCE/(tag+".json"))["source"]["state.npz"]
    trace=[json.loads(s) for s in (d/"trace.jsonl").read_text().splitlines()]
    assert len(trace)==1180
    x=windows(j,src,d,arm,cmd,dino)
    rows=[]
    good=np.zeros((10,114),bool)
    for i,seed in enumerate(j["seeds"]):
        c,case=j["challenge"][i]
        record=intervention(c,case,cmd[:,i],arm[:,i],base_cmd[:,i],base_arm[:,i])
        evidence=[trace[q*10+i]["meta"].get("challenge")==[c,case]
                  for q in range(record["begin"],record["end"])]
        record["requested"]=all(evidence)
        target=[bool(x["ids"][i,28*k,int(k!=1)]>0) for k in range(3)]
        r=score(arm[:,i],obj[:,i],hits[:,i],cfg["objects"],cfg["home"][i],target)
        piece=r["pieces"][COLORS[c]]
        # Accept only windows after the challenge, with independent lift, carry,
        # release and placement on the challenged object. Never imitate a fault.
        usable=bool(all(evidence) and record["effective"] and piece["target"] and
                    piece["passed"] and piece["event"] and not piece["slip"])
        if usable:
            good[i,record["end"]-4:record["end"]-4+6]=True
        rows.append(dict(seed=seed,task=COLORS[c],case=case,usable=usable,
                         target=target,intervention=record,result=r))
    assert all(np.isfinite(v).all() and v.shape[:2]==(10,114) for v in x.values())
    cache=CACHE/("fix_"+tag+".npz")
    with cache.open("xb") as stream:
        np.savez_compressed(stream,**x,seed=j["seeds"],imitate=good)
    save(cache.with_suffix(".json"),dict(rows=rows,sha=digest(cache),images=digest(d/"views65.zip"),
           tx=digest(d/"tx62.npz"),dino=digest(DINO),state=digest(d/"state.npz")))
    print(raw,"clean corrections",good.sum()//6,flush=True)


def targets(tag,changed):
    assert tag in TAGS[:8]
    data=(CACHE if changed else SOURCE)/(("fix_" if changed else "")+tag+".npz")
    meta=read(data.with_suffix(".json"))
    assert digest(data)==meta["sha"]
    d=ROOT/("v055f_fix_"+tag if changed else "v055c_"+tag+"_sort")
    cfg=read(d/"config.json")
    assert digest(d/"state.npz")== (meta["state"] if changed else meta["source"]["state.npz"])
    with np.load(d/"state.npz") as z,np.load(data) as x:
        ids,arm,objects=x["ids"],z["arm"],z["objects"]
        np.testing.assert_array_equal(x["seed"],cfg["job"]["seeds"])
    out=[]
    ev=[]
    for i in range(10):
        out.append(labels(arm[:,i],objects[:,i],cfg["objects"],ids[i]))
        ev.append(events(arm[:,i],objects[:,i],cfg["objects"]))
    y={k:np.stack([r[k] for r in out]) for k in out[0]}
    p=CACHE/("label_"+data.name)
    with p.open("xb") as f:
        np.savez_compressed(f,**y)
    counts={k:v.sum((0,1,2)).astype(int).tolist() for k,v in y.items() if k!="future"}
    save(p.with_suffix(".json"),dict(sha=digest(p),events=ev,counts=counts,
         seed=cfg["job"]["seeds"],source=meta["sha"]))
    print(p.name,counts,flush=True)


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    if sys.argv[1]=="original":
        for t in TAGS[:8]:
            targets(t,False)
    else:
        rank=int(sys.argv[1])
        dino=torch.jit.load(str(DINO),map_location="cuda").eval()
        for j in read(LOCK)["ranks"][rank]:
            if j.get("op")!="record":
                continue
            tag=j["panel"]
            if not (CACHE/("fix_"+tag+".json")).exists():
                process(tag,j,dino)
            if not (CACHE/("label_fix_"+tag+".json")).exists():
                targets(tag,True)
