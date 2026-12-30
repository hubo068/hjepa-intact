"""Matched factor screen, before adding correction or state supervision."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import torch
import torch.nn.functional as F
import fit65 as old
from design65 import PROJECT, read
from baseline62 import save, digest
from net65 import affine_fit
from control68 import Stage, Driver, VARIANTS, SPAN

BASE=PROJECT/"runs/v055f_pilot"
WEIGHTS=PROJECT/"weights/v055f"
LOCK=PROJECT/"logs/v055f_pilot.json"
SEED=681


def protocol():
    return dict(seed=SEED,models={k:list(v) for k,v in VARIANTS.items()},
                train=digest(old.PLAN),steps=650,batch=128,design=digest(PROJECT/"logs/v055c_design.json"),
                code={f:digest(PROJECT/"src"/f) for f in
                      ("net65.py","fit65.py","sensor65.py","control68.py","pilot68.py")})


def phase_loss(net,d):
    ids=d["ids"]
    y=(ids-1)%SPAN
    mask=ids>0
    logits=net(d["robot"],d["prev"],ids,d["goals"])
    return F.cross_entropy(logits[mask],y[mask])


def train_phase(t,dev):
    torch.manual_seed(680)
    model=Stage().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,3000,eta_min=.00004)
    for _ in range(3000):
        i=torch.randint(len(t["ids"]),(256,),device="cuda")
        d={k:t[k][i] for k in ("robot","prev","goals","ids")}
        d["robot"]+=.004*torch.randn_like(d["robot"])
        d["prev"]+=.003*torch.randn_like(d["prev"])
        loss=phase_loss(model,d)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
    path=WEIGHTS/"stage.pt"
    with path.open("xb") as f:
        torch.save(model.state_dict(),f)
    with torch.no_grad():
        scores={}
        for k,d in (("train",t),("dev",dev)):
            mask=d["ids"]>0
            logits=model(d["robot"],d["prev"],d["ids"],d["goals"])
            gap=(logits.argmax(-1)-(d["ids"]-1)%SPAN).abs()[mask].float()
            scores[k]=dict(active=len(gap),right=int((gap==0).sum()),within=int((gap<=1).sum()),mae=float(gap.mean()))
    save(BASE/"stage.json",dict(scores=scores,sha=digest(path)))
    print("stage",scores,flush=True)


def initialization(model):
    h=hashlib.sha256()
    for m in (model.control,model.vision,model.phase,model.fuse,model.intent):
        for p in m.parameters():
            h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def train(rank):
    assert protocol()==read(LOCK) and old.spec()==read(old.PLAN)
    data=old.load(old.TAGS[:7],True)
    val=old.load(["dev"],False)
    t,d=old.tensors(data),old.tensors(val)
    if rank<0:
        train_phase(t,d)
        return
    prior=affine_fit(data)
    stage=WEIGHTS/"stage.pt"
    assert digest(stage)==read(BASE/"stage.json")["sha"]
    draw=np.random.default_rng(SEED).integers(len(t["robot"]),size=(650,128))
    indices=torch.as_tensor(draw,device="cuda")
    for name in list(VARIANTS)[rank::4]:
        if (BASE/(name+".json")).exists():
            continue
        torch.manual_seed(SEED)
        net=Driver(name).cuda()
        net.beta.copy_(torch.as_tensor(prior,device="cuda"))
        net.stage.load_state_dict(torch.load(stage,map_location="cpu",weights_only=True))
        start=initialization(net)
        opt=torch.optim.AdamW(net.parameters(),lr=.00025,weight_decay=.01)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,650,eta_min=.000012)
        torch.manual_seed(SEED+100)
        for ix in indices:
            b={k:v[ix] for k,v in t.items()}
            b["prev"]+=.008*torch.randn_like(b["prev"])
            b["robot"]+=.015*torch.randn_like(b["robot"])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss,_=net.objective(b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
        path=WEIGHTS/(name+".pt")
        with path.open("xb") as f:
            torch.save(net.state_dict(),f)
        restored=Driver(name)
        restored.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        y=old.evaluate(restored.cuda(),d,val)
        scores=old.scores(val,y)
        np.savez_compressed(BASE/(name+".npz"),y=y,seeds=val["seed"])
        save(BASE/(name+".json"),dict(variant=name,init=start,draws=hashlib.sha256(draw.tobytes()).hexdigest(),
             sha=digest(path),metrics=scores,protocol=digest(LOCK)))
        print(name,scores["xyz_mm"],scores["green_hold"],scores["jaw"],flush=True)
        del net,opt,restored,sched


def verify():
    assert protocol()==read(LOCK)
    out={k:read(BASE/(k+".json")) for k in VARIANTS}
    assert len({(v["init"],v["draws"]) for v in out.values()})==1
    val=old.load(["dev"],False)
    for key,row in out.items():
        assert digest(WEIGHTS/(key+".pt"))==row["sha"]
        with np.load(BASE/(key+".npz")) as z:
            assert row["metrics"]==old.scores(val,z["y"])
    save(BASE/"summary.json",out)


if __name__=="__main__":
    cmd=sys.argv[1]
    if cmd=="lock":
        assert old.spec()==read(old.PLAN)
        BASE.mkdir()
        WEIGHTS.mkdir()
        save(LOCK,protocol())
    elif cmd=="verify":
        verify()
    else:
        train(int(cmd))
