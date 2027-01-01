"""Replay the identical fixed dispatch, isolate residuals, and audit hand distances."""
from unittest.mock import patch

import numpy as np
import torch

from baseline62 import digest
from design65 import PROJECT
from schedule68 import checkpt
import original90
import robot92
import robotdata91 as ds
import policy116


from stats118 import REFERENCE as COEFFICIENT, SEEDS


def validate_job(j):
    name = j["policy"]
    assert name in COEFFICIENT and j["use"] == "one" and not j["recovery"]
    assert j["fallback"] is True
    assert j["training"] in SEEDS
    assert j["key"] == policy116.key(name,j["training"])


def load_actor(j):
    validate_job(j)
    assert digest(checkpt(j)) == j["weights"]
    # Isaac starts inside runtime/isaac04/sim. Resolve the pinned upstream code
    # against the project, including when C101 is embedded in a goal checkpoint.
    with patch.object(original90, "AUTHOR", PROJECT / original90.AUTHOR):
        m = policy116.load_actor(j)
    assert m.name == j["policy"] and not m.absolute and not m.training
    return m


def declared_reference(name, beta, x):
    """Rebuild the reference without the live policy's dispatch or residual."""
    weight = COEFFICIENT[name]
    assert weight in (.25, .125, .0625, 0.)
    # Pose feedback is used for XYZ only. Rotation and closure retain the
    # preceding issued endpoint. At zero no fitted trajectory is evaluated.
    last = x["prev"][:, -1].float().reshape(-1, 2, 7)
    pose = x["robot"][:, -1, :14].float().reshape(-1, 2, 7)
    center = torch.cat((pose[..., :3], last[..., 3:]), dim=-1).reshape(-1, 1, 14)
    origin = (center * center.new_tensor(ds.SCALE)).expand(-1, 5, -1)
    if weight == 0.:
        return origin
    # Independent reconstruction of the two per-dispatch affine fits.
    basis = torch.cat((torch.ones_like(x["goals"][..., :1]), x["goals"]*10.), dim=-1)
    arms = []
    for side in range(2):
        w = beta[side, x["ids"][:, side]]
        arms.append(torch.bmm(basis[:, side, None], w).reshape(-1, 5, 7))
    return (1.-weight)*origin + weight*torch.cat(arms, dim=-1)


def audited_step(m, x, cache, mode):
    assert set(x) == set(ds.INPUT) and cache is None and mode == "one"
    base = m if hasattr(m,"beta") else m.base
    expected = declared_reference(m.name, base.beta, x)
    answer = policy116.step(m, x, cache, mode)
    y, ref, cache, plan, index = answer
    assert cache is None and index == 0 and not plan[:, 1:].count_nonzero()
    assert y.shape == ref.shape == expected.shape
    assert plan.shape == (len(y), 5, 70)
    assert m.norm_std.shape == m.norm_mean.shape == (14,) and torch.all(m.norm_std>0)
    torch.testing.assert_close(ref, expected, rtol=0., atol=1.e-6)
    residual = plan[:,0].reshape_as(ref)*m.norm_std + m.norm_mean
    torch.testing.assert_close(y, ref+residual, rtol=0., atol=1.e-6)
    return answer


class Actor:
    def __init__(self,j,device):
        self.net=load_actor(j)
        self.traces=[]

    @torch.inference_mode()
    def __call__(self,**x):
        x={k:v.cpu() for k,v in x.items()}
        y,ref,_,plan,which=policy116.step(self.net,x,None,"one")
        assert y.shape==(len(y),5,14) and which==0 and not plan[:,1:].count_nonzero()
        assert ref.shape==y.shape and plan.shape==(len(y),5,70)
        self.ref=ref
        actual=self.net.estimate if self.net.name=="Clock" else x
        row=dict(adopted=actual["ids"],adopted_skill=actual["skills"],index=x["ids"],unit=x["skills"],correction=y-ref,plan=plan,
                 chosen_index=x["ids"].new_zeros(len(y)))
        self.traces.append({k:v.detach().numpy().copy() for k,v in row.items()})
        return y,y-ref,None,None,ref

    def reference(self,ids,goals):
        return self.ref


def separations(raw, sent, actual):
    """TCP gaps, after the 20-step prefix. Input arrays are in a common TCP frame."""
    def gap(x):
        assert x.shape == (570,2,7) and np.isfinite(x).all()
        return np.linalg.norm(x[:,0,:3]-x[:,1,:3],axis=-1)*1000.
    series = {"raw":gap(raw), "sent":gap(sent), "actual":gap(actual)}
    q = int(series["actual"].argmin())
    out = {}
    for name, values in series.items():
        near = np.flatnonzero(values<105.)
        out[name] = dict(min_mm=float(values.min()), near=len(near),
                         first=int(near[0])+21 if len(near) else None,
                         at=int(values.argmin())+21, at_actual_min=float(values[q]))
    return out


def audit_separation(folder, rows):
    from sensor65 import tcp
    with np.load(folder/"deployed.npz") as z, np.load(folder/"state.npz") as st:
        raw = z["raw"].reshape(10,570,2,7)
        sent = tcp(z["sent"].reshape(10,570,2,7))
        actual = tcp(st["arm"][20:].swapaxes(0,1).reshape(10,570,2,7))
    assert len(rows) == 10
    for i, row in enumerate(rows):
        row["gaps"] = separations(raw[i], sent[i], actual[i])


def replay(jobs):
    import audit93
    import live93
    from measure96 import enrich
    with patch.object(live93,"load_actor",load_actor),patch.object(robot92,"step92",audited_step),patch.object(robot92,"BASELINES",()):
        data=audit93.verify(jobs)
    enrich(data["records"])
    import vision100
    from trace87 import inspect
    starts={}
    for j,b in zip(jobs,data["records"]):
        folder=PROJECT/"runs"/b["job"]
        audit_separation(folder,b["rows"])
        check_feedback(folder,j,b["rows"])
        v=vision100.audit(folder,j["fallback"])
        b["source"][vision100.RECORD]=v["sha"]
        b["locator"]=v
        b["reference_coefficient"]=COEFFICIENT[j["policy"]]
        extra=inspect(folder,b,starts)
        assert max(extra["first"].values())<1e-6
        b["objects"]=extra["rows"]
        from science_checks import load
        tracks=load(folder/vision100.RECORD)["tracks"]
        for i,r in enumerate(b["rows"]):
            r["visual"]=[dict(direct=decision["direct"],used=decision["used"],eligible=decision["eligible"])
                         for decision in tracks[i]["decisions"]]
            assert [x["direct"] or x["used"] for x in r["visual"]]==r["targets"]
    return data

@torch.inference_mode()
def check_feedback(folder,job,rows):
    """Independent per-arm diagnostics on actual commands, without rescoring outcomes."""
    with np.load(folder/"deployed.npz") as z, np.load(folder/"decisions.npz") as t:
        labels=z["ids"]
        units=z["skills"]
        ids=t["adopted"]
        skills=t["adopted_skill"]
        np.testing.assert_array_equal((labels+53)//54,(ids+53)//54)
        if job["policy"]=="Clock":
            m=load_actor(job)
            # Alter within-assignment progress and skill in every replayed
            # packet. Retain only the dispatcher and observations.
            inputs={k:torch.as_tensor(z[k],dtype=torch.long if k in ("ids","skills") else torch.float32) for k in ds.INPUT}
            for q in range(114):
                o={k:v[:,q] for k,v in inputs.items()}
                o["ids"]=m.clock.assignment(o["ids"])*54
                o["skills"]=torch.zeros_like(o["skills"])
                estimate=m.clock.estimate(o)
                for k,expected in (("skills",skills),("ids",ids)):
                    np.testing.assert_array_equal(estimate[k].numpy(),expected[:,q])
        else:
            np.testing.assert_array_equal(ids,labels)
            np.testing.assert_array_equal(skills,units)
        # Error of previous command versus measured TCP, *not* geometric goal error.
        delta=(z["robot"][:,:,-1,:14]-z["prev"][:,:,-1,:])*np.array(ds.SCALE)
        gap=np.linalg.norm(delta.reshape(10,114,2,7)[...,:3],axis=-1)*1000.
        assert np.isfinite(gap).all()
        for i,r in enumerate(rows):
            b=labels[i]>0
            same=b[1:]&(labels[i,1:]==labels[i,:-1]+1)&(labels[i,:-1]>0)
            dif=ids[i,1:].astype(int)-ids[i,:-1].astype(int)
            r["timing"]=dict(active=int(b.sum()),pairs=int(same.sum()),
                phase_hit=int(((ids[i]==labels[i])&b).sum()),
                skill_hit=int(((skills[i]==units[i])&b).sum()),
                back=int((same&(dif<0)).sum()),stay=int((same&(dif==0)).sum()),
                skip=int((same&(dif>1)).sum()),track_mm=float(gap[i][b].mean()) if b.any() else None,
                track90=float(np.quantile(gap[i][b],.90)) if b.any() else None)
