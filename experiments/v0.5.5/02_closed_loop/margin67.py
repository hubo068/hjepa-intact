"""Post-screen experiment. Learn a joint margin from the training partition only.

An offline kinematic surrogate reshapes only the rotation coefficients of the
learned linear reference. No new code or joint measurements at deployment.
"""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from baseline62 import digest, save
from design65 import PROJECT, TAGS, read, LOCK
from sensor65 import tcp, SPAN

ROOT = PROJECT / "runs"
WEIGHTS = PROJECT / "weights/v055c"
OUT = ROOT / "v055e_margin"
GROUPS = ("Affine","BC","I11","Split")
SEED = 670417


def axis(r):
    # Rodrigues formula on the local x axis; smooth for near-zero vectors.
    theta = torch.linalg.vector_norm(r, dim=-1, keepdim=True)
    u = torch.zeros_like(r)
    u[...,0] = 1.
    v = torch.linalg.cross(r,u)
    return u + torch.sinc(theta/torch.pi)*v + .5*torch.sinc(theta/(2*torch.pi))**2*torch.linalg.cross(r,v)


def features(y, base):
    tip, u = y[...,:3], axis(y[...,3:6])
    # Rotation-invariant cylindrical coordinates about each shoulder.
    p = tip - .154*u - base
    d = torch.linalg.vector_norm(p[...,:2], dim=-1, keepdim=True).clamp_min(.001)
    r = p[...,:2]/d
    facing = (r*u[...,:2]).sum(-1,keepdim=True)
    side = r[...,0:1]*u[...,1:2]-r[...,1:2]*u[...,0:1]
    return torch.cat([(d-.44)*12,(p[...,2:3]-.13)*8,2*facing-1.,side*2,u[...,2:3]*2+1.],-1)


def data(tags, base=None):
    blocks = []
    for tag in tags:
        assert tag in TAGS[:8]
        folder = ROOT / ("v055c_"+tag+"_sort")
        cfg = read(folder/"config.json")
        assert cfg["job"]["seeds"] == read(LOCK)["seeds"][tag]
        assert cfg["joint"][4:6] == ["left_arm_joint3","right_arm_joint3"]
        assert cfg["body"][5:7] == ["left_arm_link1","right_arm_link1"]
        assert cfg["body"][7:9] == ["left_arm_link2","right_arm_link2"]
        with np.load(folder/"state.npz") as f:
            # Independent pose supervision for the two active arms, no objects.
            p = f["links"][:,:,5:7].copy()
            p[...,2] = f["links"][:,:,7:9,2]
            y = tcp(f["arm"]).reshape(590,10,2,7)
            blocks.append((p,y,f["joints"][:,:,4:6]))
    if base is None:
        assert tuple(tags)==tuple(TAGS[:7])
        base = torch.tensor(np.median(np.stack([p for p,_,_ in blocks]),axis=(0,1,2))).float()
    a = torch.tensor(np.concatenate([y for _,y,_ in blocks])).float()
    q = torch.tensor(np.concatenate([q for _,_,q in blocks])).float()
    return base, features(a,base).reshape(-1,5),q.flatten()


def risk_fit():
    base,x,y = data(TAGS[:7])
    m = nn.Sequential(nn.Linear(5,96), nn.SiLU(), nn.Linear(96,96), nn.SiLU(), nn.Linear(96,1))
    opt = torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,3000,eta_min=.00007)
    for _ in range(3000):
        i = torch.randint(len(x),(512,))
        q = y[i]
        diff = m(x[i])[:,0]-q
        loss = ((1+5*(q < -2.4).float())*diff.square()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    m.requires_grad_(False).eval()
    return m,base


def errors(m,base,tags):
    _,x,y = data(tags,base)
    q = m(x)[:,0]
    def stats(mask):
        e = (q-y).abs()[mask]
        return dict(n=len(e),mae=float(e.mean()),p95=float(torch.quantile(e,.95)))
    return dict(all_obs=stats(y==y),extended=stats(y< -2.5),near=stats(y< -2.76))


def optimize(m,base,beta,c):
    a = int(c!=1)
    start = 1+c*SPAN
    block = beta[a,start:start+SPAN].clone()
    anchors = []
    for tag in TAGS[:7]:
        with np.load(PROJECT/"cache/v055c"/(tag+".npz")) as f:
            valid = f["ids"][:,c*28,a]==start
            anchors.extend(f["goals"][valid,c*28,a])
    pts = torch.tensor(np.array(anchors)).float()
    # Augment only in training. Keep the same perturbed target for a whole skill.
    pts = torch.cat((pts,pts+torch.randn_like(pts)*.012,pts+torch.randn_like(pts)*.012))
    x = torch.cat((torch.ones_like(pts[:,:1]),pts*10),1)
    center = x[:,1:].mean(0)
    w = x.clone()
    w[:,1:] -= center
    y = torch.einsum("ni,tij->ntj",x,block).reshape(len(x),-1,7)
    adjust = nn.Parameter(torch.zeros(SPAN*5,5,3))
    optimizer = torch.optim.Adam([adjust],lr=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,240,eta_min=.0001)

    def evaluate():
        shift = torch.einsum("ni,tij->ntj",w,adjust)
        pose = torch.cat((y[...,:3], y[...,3:6]+shift),-1)
        q = m(features(pose,base[a])).squeeze(-1)
        # A soft penalty, not an execution-time limit. Constrain rapid variations.
        risk = (torch.relu(-2.54-q)/.035).square().mean()
        fidelity = (shift/.05).square().sum(-1).mean()
        smooth = (torch.diff(shift,dim=1)/.006).square().sum(-1).mean()
        return risk + fidelity + .5*smooth, q, shift

    with torch.no_grad():
        _, before, _ = evaluate()
    for _ in range(240):
        cost,_,_ = evaluate()
        optimizer.zero_grad(set_to_none=True)
        cost.backward()
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        _,after,dr = evaluate()
        coef = adjust.detach().clone()
        coef[:,0] -= torch.einsum("i,tij->tj",center,coef[:,1:])
        rot = block.view(SPAN,5,5,7)
        rot[...,3:6] += coef.view(SPAN,5,5,3).transpose(1,2)
        diff = torch.einsum("ni,tij->ntj",x,block).reshape(len(x),-1,7)-y
        torch.testing.assert_close(diff[...,3:6],dr,atol=2.e-6,rtol=1.e-5)
        assert not diff[...,[0,1,2,6]].count_nonzero()
        beta[a,start:start+SPAN] = block
        return dict(anchors=len(anchors),augmented=len(pts),before=int((before< -2.65).sum()),
                    after=int((after< -2.65).sum()),max_rad=float(dr.norm(dim=-1).max()),
                    mean_rad=float(dr.norm(dim=-1).mean()))


def run(write):
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    m,base = risk_fit()
    original = torch.load(WEIGHTS/"Affine_651.pt",map_location="cpu",weights_only=True)["beta"]
    beta = original.clone()
    diagnostics = [optimize(m,base,beta,c) for c in range(3)]
    stats = dict(train=errors(m,base,TAGS[:7]),dev=errors(m,base,["dev"]),skills=diagnostics,
                 base=base.tolist(),code=digest(Path(__file__)),seed=SEED,groups=list(GROUPS))
    print(stats,flush=True)
    if not write:
        return
    OUT.mkdir()
    torch.save(m.state_dict(),OUT/"joint.pt")
    weights = {}
    for g in GROUPS:
        path = WEIGHTS/(g+"_651.pt")
        state = torch.load(path,map_location="cpu",weights_only=True)
        assert digest(path)==read(ROOT/"v055c_models"/(g+"_651")/"result.json")["model"]
        assert torch.equal(state["beta"],original)
        state["beta"] = beta
        key = "margin67_"+g+"_651"
        new = WEIGHTS/(key+".pt")
        with new.open("xb") as f:
            torch.save(state,f)
        weights[g] = dict(key=key,old=digest(path),new=digest(new))
    save(OUT/"fit.json",dict(stats,weights=weights))


if __name__=="__main__":
    assert sys.argv[1] in ("check","fit")
    run(sys.argv[1]=="fit")
