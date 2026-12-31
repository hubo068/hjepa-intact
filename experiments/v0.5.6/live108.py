"""One 5 x 14 command from each observation. No clock or goal interventions at runtime."""
from unittest.mock import patch

import torch

from baseline62 import digest
from design65 import PROJECT
from schedule68 import checkpt
import original90
import robot92
import robotdata91 as ds
import policy107


COEFFICIENT = dict(C101=.25, G3=.25, G4=.25, G5=.25, G6=.25, G6Half=.125, G6Zero=0.)


def validate_job(j):
    name = j["policy"]
    assert name in COEFFICIENT and j["use"] == "one" and not j["recovery"]
    assert j["fallback"] is True
    key = "G6" if name in ("G6Half", "G6Zero") else name
    assert j["key"] == f'{key}_{j["training"]}'


def load_actor(j):
    validate_job(j)
    assert digest(checkpt(j)) == j["weights"]
    # Isaac starts inside runtime/isaac04/sim. Resolve the pinned upstream code
    # against the project, including when C101 is embedded in a goal checkpoint.
    with patch.object(original90, "AUTHOR", PROJECT / original90.AUTHOR):
        m = policy107.load_actor(j)
    assert m.name == j["policy"] and not m.absolute and not m.training
    return m


def declared_reference(name, beta, x):
    """Rebuild the reference without the live policy's dispatch or residual."""
    weight = COEFFICIENT[name]
    if weight == .25:
        return ds.hand25(x, beta)
    # Pose feedback is used for XYZ only. Rotation and closure retain the
    # preceding issued endpoint. At zero no fitted trajectory is evaluated.
    last = x["prev"][:, -1].float().reshape(-1, 2, 7)
    pose = x["robot"][:, -1, :14].float().reshape(-1, 2, 7)
    center = torch.cat((pose[..., :3], last[..., 3:]), dim=-1).reshape(-1, 1, 14)
    origin = (center * center.new_tensor(ds.SCALE)).expand(-1, 5, -1)
    if weight == 0.:
        return origin
    return .5 * (origin + ds.hand25(x, beta))


def audited_step(m, x, cache, mode):
    assert set(x) == set(ds.INPUT) and cache is None and mode == "one"
    base = m if m.name == "C101" else m.base
    expected = declared_reference(m.name, base.beta, x)
    answer = policy107.step(m, x, cache, mode)
    y, ref, cache, plan, index = answer
    assert cache is None and index == 0 and not plan[:, 1:].count_nonzero()
    torch.testing.assert_close(ref, expected, rtol=0., atol=1.e-6)
    return answer


class Actor:
    def __init__(self,j,device):
        self.net=load_actor(j)
        self.traces=[]

    @torch.inference_mode()
    def __call__(self,**x):
        x={k:v.cpu() for k,v in x.items()}
        y,ref,_,plan,which=policy107.step(self.net,x,None,"one")
        assert y.shape==(len(y),5,14) and which==0 and not plan[:,1:].count_nonzero()
        assert ref.shape==y.shape and plan.shape==(len(y),5,70)
        self.ref=ref
        row=dict(index=x["ids"],unit=x["skills"],correction=y-ref,plan=plan,
                 chosen_index=x["ids"].new_zeros(len(y)))
        self.traces.append({k:v.detach().numpy().copy() for k,v in row.items()})
        return y,y-ref,None,None,ref

    def reference(self,ids,goals):
        return self.ref


def replay(jobs):
    import audit93
    import live93
    from measure96 import enrich
    with patch.object(live93,"load_actor",load_actor),patch.object(robot92,"step92",audited_step):
        data=audit93.verify(jobs)
    enrich(data["records"])
    import vision100
    from trace87 import inspect
    starts={}
    for j,b in zip(jobs,data["records"]):
        folder=PROJECT/"runs"/b["job"]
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
