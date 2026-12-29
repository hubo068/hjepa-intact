"""Matched training with identical successful roots, minibatch draws and warm starts."""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from baseline62 import save,digest
from net65 import METHODS, INPUT, Policy, affine_fit
from design65 import check, read, LOCK, TAGS
from sensor65 import SPAN

CACHE = Path("cache/v055c")
WEIGHTS = Path("weights/v055c")
OUT = Path("runs/v055c_models")
PLAN = Path("logs/v055c_fit.json")
SEEDS = (651,652,653)
STEPS,BATCH = 650,128
FILES = ("sensor65.py","extract65.py","net65.py","fit65.py","intact.py",
         "score65.py","calibrate65.py","windows62.py","auditbase62.py")
TESTS = [("Split","BC"),("Split","I00"),("Split","I10"),("I11","I00"),
         ("I11","I01"),("I11","I10"),("Weak","I11"),("Split","Weak")]


def spec():
    check()
    return dict(source={n:digest(Path("src")/n) for n in FILES},data=digest(LOCK),
                dino=digest(CACHE/"dino65.pt"),groups=list(METHODS), seeds=list(SEEDS),
                budget=[STEPS,BATCH], primary="bridge", tests=[list(v) for v in TESTS],
                sample="Train: only whole three-color event AND bridge successes. Dev: all.",
                eval="20 paired layouts, use common prefix/role and all 5x14 outputs; no recovery.")


def load(keys,only_success):
    parts=[]
    meta=read(LOCK)["seeds"]
    for tag in keys:
        assert tag in TAGS[:8]
        path=CACHE/(tag+".npz")
        cfg=read(CACHE/(tag+".json"))
        assert cfg["sha"]==digest(path) and cfg["dino"]==read(PLAN)["dino"]
        with np.load(path) as z:
            assert z["seed"].tolist()==meta[tag]
            mask=z["valid"] if only_success else np.ones(10,bool)
            parts.append({k:z[k][mask] for k in z.files})
    data={k:np.concatenate([v[k] for v in parts]) for k in parts[0]}
    assert len(data["seed"])==len(np.unique(data["seed"]))>0
    if only_success:
        assert all(data["valid"]) and len(data["valid"])>=12
    for lag,prefix in ((1,"next"),(4,"far")):
        j=np.arange(114)+lag
        data[prefix+"_valid"]=np.broadcast_to(j<114,(len(data["seed"]),114)).copy()
        for k in ("robot","views"):
            data[prefix+"_"+k]=data[k][:,np.minimum(j,113)]
    return data


def tensors(data):
    x={}
    for k,a in data.items():
        if k in ("seed","valid"):
            continue
        x[k]=torch.as_tensor(a.reshape(-1,*a.shape[2:]),device="cuda",
                             dtype=torch.long if k in ("ids","skills") else torch.float)
    return x


@torch.inference_mode()
def evaluate(net,x,data):
    net.eval()
    p=[]
    for i in range(0,len(x["robot"]),128):
        y=net(**{k:x[k][i:i+128] for k in INPUT})[0]
        p.append(y.float().cpu().numpy())
    p=np.concatenate(p).reshape(data["y"].shape)
    assert np.isfinite(p).all()
    return p


def scores(data,p):
    z=data["y"].reshape(-1,114,5,2,7)
    y=p.reshape(z.shape)
    xyz=np.linalg.norm(y[...,:3]-z[...,:3],axis=-1)*1000
    gap=np.abs(y[...,6]-z[...,6])
    def rot(x):
        return Rotation.from_rotvec(x[...,3:6].reshape(-1,3))
    angle=np.rad2deg((rot(z).inv()*rot(y)).magnitude()).reshape(xyz.shape)
    ids=data["ids"]
    u=(ids-1)%SPAN
    hand=ids>0
    green=(ids>2*SPAN)
    hold=hand&(u>=14)&(u<32)
    def take(x,cond):
        return x.transpose(0,1,3,2)[cond]
    return dict(xyz_mm=float(xyz.mean()),fifth=float(xyz[:,:,4].mean()),
                rotation_deg=float(angle.mean()),jaw=float(gap.mean()),
                active=float(take(xyz,hand).mean()),idle=float(take(xyz,~hand).mean()),
                hold=float(take(xyz,hold).mean()),hold_jaw=float(take(gap,hold).mean()),
                green_hold=float(take(xyz,hold&green).mean()),
                by_layout=xyz.mean((1,2,3)).tolist())


def run(rank):
    assert spec()==read(PLAN)
    s=SEEDS[rank]
    train=load(TAGS[:7],True)
    dev=load(["dev"],False)
    assert not set(train["seed"]) & set(dev["seed"])
    common_prior=affine_fit(train)
    blind_prior=affine_fit(dict(train,goals=np.zeros_like(train["goals"])))
    data=tensors(train)
    valid=tensors(dev)
    rng=np.random.default_rng(s)
    draws=rng.integers(len(data["robot"]),size=(STEPS,BATCH))
    draw_hash=hashlib.sha256(draws.tobytes()).hexdigest()
    draws=torch.as_tensor(draws,device="cuda")
    print(s,len(train["seed"]),len(dev["seed"]),flush=True)
    for group in METHODS:
        if group in ("Affine","NoGoal","Direct") and rank:continue
        key=f"{group}_{s}"
        out=OUT/key
        if (out/"result.json").exists():
            assert read(out/"result.json")["plan"]==digest(PLAN)
            continue
        start=time.monotonic()
        out.mkdir()
        torch.manual_seed(s)
        prior=blind_prior if group=="NoGoal" else common_prior
        net=Policy(group).cuda()
        net.beta.copy_(torch.as_tensor(prior,device="cuda"))
        h=hashlib.sha256()
        for mod in [net.control,net.fuse,net.intent,net.vision,net.phase]:
            for p in mod.parameters():
                h.update(p.detach().cpu().numpy().tobytes())
        trace=[]
        if group!="Affine":
            opt=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.01)
            sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=.000012)
            torch.manual_seed(100+s)
            for step,ix in enumerate(draws,1):
                b={k:v[ix] for k,v in data.items()}
                opt.zero_grad(set_to_none=True)
                # Perturb history during training only, identically across groups.
                b["prev"]=b["prev"]+.008*torch.randn_like(b["prev"])
                b["robot"]=b["robot"]+.015*torch.randn_like(b["robot"])
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    loss,parts=net.objective(b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                sched.step()
                if step in (1,STEPS) or step%100==0:
                    trace.append(dict(step=step,loss=float(loss.detach()),
                                      **{k:float(v) for k,v in parts.items()}))
            del opt,sched
        path=WEIGHTS/(key+".pt")
        with path.open("xb") as f:
            torch.save(net.state_dict(),f)
        m=Policy(group)
        m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        pred=evaluate(m.cuda(),valid,dev)
        result=scores(dev,pred)
        np.savez_compressed(out/"dev.npz",seed=dev["seed"],pred=pred)
        save(out/"result.json",dict(group=group,training=s,layouts=train["seed"].tolist(),
             init=h.hexdigest(),prior=hashlib.sha256(prior.tobytes()).hexdigest(),draws=draw_hash,
             model=digest(path),plan=digest(PLAN),seconds=time.monotonic()-start,trace=trace,
             metrics=result))
        print(key,round(time.monotonic()-start,1),round(result["xyz_mm"],3),
              round(result["green_hold"],3),flush=True)
        del net,m


def summary():
    assert spec()==read(PLAN)
    dev=load(["dev"],False)
    by={}
    for s in SEEDS:
        keycheck=set()
        for g in METHODS:
            if g in ("Affine","NoGoal","Direct") and s!=SEEDS[0]:continue
            key=f"{g}_{s}"
            r=read(OUT/key/"result.json")
            assert r["group"]==g and r["training"]==s and r["plan"]==digest(PLAN)
            assert r["model"]==digest(WEIGHTS/(key+".pt"))
            keycheck.add((r["draws"],r["init"],tuple(r["layouts"])))
            if g!="NoGoal":
                assert r["prior"]==read(OUT/"Affine_651"/"result.json")["prior"]
            with np.load(OUT/key/"dev.npz") as f:
                assert np.array_equal(dev["seed"],f["seed"])
                assert r["metrics"]==scores(dev,f["pred"])
            by[key]=r["metrics"]
        assert len(keycheck)==1
    save(OUT/"summary.json",by)


if __name__=="__main__":
    arg=sys.argv[1]
    if arg=="lock":
        save(PLAN,spec())
        WEIGHTS.mkdir()
        OUT.mkdir()
    elif arg=="summary":
        summary()
    else:
        run(int(arg))
