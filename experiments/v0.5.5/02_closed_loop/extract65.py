"""Replay only collection/development traces. Keep outcomes separate from input features."""
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile
import cv2
import numpy as np
import torch

from baseline62 import save,digest
from design65 import TAGS, LOCK, read, check
from sensor65 import Vision, measurements, small, tcp, visual
from score65 import score

CACHE = Path("cache/v055c")
DINO = CACHE/"dino65.pt"


def freeze():
    from features import backbone
    CACHE.mkdir(exist_ok=True)
    assert not DINO.exists()
    m=backbone()
    x=torch.randn(3,3,224,224,device="cuda")
    with torch.no_grad():
        jit=torch.jit.trace(m,x,check_trace=False)
        y=torch.randn(6,3,224,224,device="cuda")
        torch.testing.assert_close(m(y),jit(y),atol=1.e-4,rtol=1.e-4)
        jit.save(str(DINO))
    print("DINO",digest(DINO))


def process(tag,dino):
    assert tag in TAGS[:8], "screening starts cannot enter this cache"
    check()
    name="v055c_"+tag+"_sort"
    d=Path("runs")/name
    assert Path("logs",name+".exit").read_text().strip()=="0"
    cfg=read(d/"config.json")
    seeds=read(LOCK)["seeds"][tag]
    assert cfg["job"]["seeds"]==seeds and abs(cfg["dt"]-1/30)<1.e-7
    src=d.parent/cfg["job"]["anchor"]
    assert digest(src/"fork.npz")==cfg["job"]["fork_sha"]
    assert not cfg["job"]["recover"] and max(read(d/"restore.json").values())<=1.e-4
    with np.load(d/"state.npz") as z, np.load(d/"tx62.npz") as t:
        arm,cmd=z["arm"],z["commands"]
        assert not z["done"].any() and arm.shape==cmd.shape==(590,10,14)
        assert np.array_equal(t["command_sent"],cmd)
        objects,success=z["objects"],z["success"]
    def pack(arr):
        return arr.transpose(1,0,2).reshape(10,118,5,14)
    a,b=map(pack,[arm,cmd])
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
    rows=[]
    for i,seed in enumerate(seeds):
        metrics=score(arm[:,i],objects[:,i],success[:,i],cfg["objects"],cfg["home"][i],views[i].targets)
        rows.append(dict(seed=seed,targets=views[i].targets,**metrics))
    assert all(np.isfinite(v).all() and v.shape[:2]==(10,114) for v in inputs.values())
    valid=[r["bridge"] and r["event"] for r in rows]
    cv=CACHE/(tag+".npz")
    with cv.open("xb") as f:
        np.savez_compressed(f,**inputs,seed=seeds,valid=valid,y=tcp(b[:,4:]).astype(np.float32))
    save(CACHE/(tag+".json"),dict(rows=rows,keep=int(sum(valid)),sha=digest(cv),dino=digest(DINO),
          source={f:digest(d/f) for f in ("views65.zip","state.npz","tx62.npz","trace.jsonl")}))
    print(tag,"passed",sum(r["passed"] for r in rows),"bridge",sum(r["bridge"] for r in rows),
          "event",sum(r["event"] for r in rows),"keep",sum(valid),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    if sys.argv[1]=="freeze":
        freeze()
    else:
        net=torch.jit.load(str(DINO),map_location="cuda").eval()
        for tag in sys.argv[1:]:
            process(tag,net)
