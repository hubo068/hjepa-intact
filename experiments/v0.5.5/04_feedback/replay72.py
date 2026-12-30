"""Audit logged causal model inputs, full 5x14 decoded and native actions, independent scores."""
from pathlib import Path
import json
import torch
import numpy as np
from baseline62 import save,digest
from pilot72 import check
from policy72 import Feedback
from design65 import PROJECT
from sensor65 import SPAN
from net65 import INPUT
from pick51 import project
from switch74 import Switch74


@torch.inference_mode()
def replay(j,cache,anchors):
    d=PROJECT/"runs"/j["run"]
    rec=check(j)
    w=PROJECT/"weights"/j["dir"]/(j["key"]+".pt")
    assert digest(w)==j["weights"]
    if cache.get("path")!=w:
        m=Feedback(j["variant"],j["method"])
        m.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
        cache.update(path=w,model=m.eval())
    m=cache["model"]
    switch="switch" in j
    with np.load(d/"deployed.npz") as z,np.load(d/"decisions.npz") as decisions:
        obs={k:z[k] for k in INPUT}
        first=anchors.setdefault(j["anchor"],{k:v[:,0].copy() for k,v in obs.items()})
        departures={k:float(np.abs(v[:,0].astype(float)-first[k]).max()) for k,v in obs.items()}
        for k in ("ids","skills","robot","prev"):
            assert departures[k]<1.e-6
        sent=z["sent"]
        decoded=z["decoded"]
        ref=z["affine"]
        actual=z["raw"]
        p=decisions["index"]
        unit=decisions["unit"]
        if switch:
            path=PROJECT/j["switch"]
            assert digest(path)==j["switch_sha"]
            net=Switch74(path)
            seq=[net.update(*(torch.as_tensor(obs[k][:,q]) for k in ("robot","prev","ids","goals")))
                 for q in range(114)]
            # Score with actual GPU switches. Record possible CPU near-tie differences.
            idx,skill=[np.stack(items,1) for items in zip(*seq)]
            rec["switch_replica"]=dict(phase=int((idx!=p).sum()),skill=int((skill!=unit).sum()))
            same=(p[:,1:]>0)&(((p[:,1:]-1)//SPAN)==((p[:,:-1]-1)//SPAN))
            du=np.diff(unit,axis=1)[same]
            dp=np.diff(p,axis=1)[same]
            assert np.isin(du,[0,1]).all() and np.isin(dp,[0,1,2]).all()
            rec["transitions"]=dict(changes=int(du.sum()),held=int((dp==0).sum()),skipped=int((dp==2).sum()),
                  expected=int(np.diff(obs["skills"],axis=1)[same].sum()),eligible=int(same.sum()))
        else:
            np.testing.assert_array_equal(unit,obs["skills"])
        obs.update(ids=p,skills=unit)
        values={k:torch.as_tensor(v.reshape(-1,*v.shape[2:]),
                      dtype=torch.long if k in ("ids","skills") else torch.float) for k,v in obs.items()}
        y,raw,z0,h,base=m(**values)
        estimate=y.numpy().reshape(actual.shape)
        np.testing.assert_allclose(estimate,actual,atol=1.e-4,rtol=1.e-4)
        np.testing.assert_allclose(base.numpy().reshape(ref.shape),ref,atol=1.e-5,rtol=1.e-5)
        # Zero the trained head while retaining exactly the same base command.
        diff=(actual-ref).reshape(-1,70)
        used=(np.abs(diff)>1.e-6).sum(0)
        assert (used>0).all()
        rec.update(first=departures,actor=float(abs(estimate-actual).max()),used=used.tolist())
    with np.load(d/"state.npz") as data:
        prefix=data["commands"][19]
    trace=[json.loads(line) for line in (d/"trace.jsonl").read_text().splitlines()]
    assert len(trace)==1180
    for i in range(10):
        prior=prefix[i].copy()
        for q in range(114):
            action,flags=project(prior,decoded[i,q])
            np.testing.assert_allclose(action,sent[i,q],rtol=0,atol=1.e-7)
            prior=action[-1]
            log=trace[10*(q+4)+i]
            assert (log["q"],log["i"],log["safe"])==(q+4,i,flags)
    rec["source"]["trace.jsonl"]=digest(d/"trace.jsonl")
    return rec
