"""Deploy a frozen full-action policy. State and sensor taps are causal and per batch."""
import time
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from baseline62 import digest, save, PolicyTap, StepTap
from net65 import Policy, INPUT
from sensor65 import Vision, small, visual, wrist, measurements


def read(path):
    return json.loads(path.read_text())


def restore_model(root,job,device):
    path=root/"weights/v055c"/(job["key"]+".pt")
    assert digest(path)==job["weights"]
    actor=Policy(job["policy"])
    actor.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return actor.to(device).eval()


def execute(env,policy,d,j,task,dino):
    """All arms, all steps, all outputs replace the common settling prefix at step 21."""
    import bench58, controller58
    root=d.parent.parent
    state_history=[]
    sent_history=[]
    core=env.unwrapped
    device=core.device
    actor=restore_model(root,j,device)
    obs=bench58.observe
    safety=bench58.project
    with np.load(d.parent/j["anchor"]/"state.npz") as z:
        a,b=z["arm"],z["commands"]
        assert a.shape==b.shape==(20,10,14)
        state_history.extend(a)
        sent_history.extend(b)
    def observe(*args,**kwargs):
        row=obs(*args,**kwargs)
        state_history.append(row["arm"].copy())
        return row
    def project(last,raw):
        result=safety(last,raw)
        issued.append(result[0].copy())
        return result
    issued=[]
    memory=[Vision() for _ in j["seeds"]]
    record=[]
    elapsed=[]
    class Deployed:
        def __init__(self,folder,job,home,dt,gpu):
            assert folder==d and job==j and abs(dt-1/30)<1.e-7

        def act(self,q,frames,last):
            now=time.monotonic()
            n=len(frames)
            contexts=[v.step(q,x[1][0]) for v,x in zip(memory,frames)]
            ids,skills,goals=map(np.stack,zip(*contexts))
            rows=[dict(token=ids[i].tolist(),skills=skills[i].tolist(),goals=goals[i].tolist())
                  for i in range(n)]
            if q<4:
                return np.zeros((n,5,14)),rows
            if q>4:
                assert len(issued)==n
                sent_history.extend(np.stack(issued).transpose(1,0,2))
                issued.clear()
            assert len(sent_history)==len(state_history)==5*q
            np.testing.assert_allclose(sent_history[-1],last,atol=1.e-8,rtol=0.)
            np.testing.assert_allclose(state_history[-1],[x[0] for x in frames],atol=1.e-6,rtol=0.)
            robot,prev=measurements(np.stack(state_history[-5:],1),np.stack(sent_history[-5:],1))
            views=visual(dino,[small(im) for x in frames for im in x[1]],device)
            data=dict(ids=ids,skills=skills,goals=goals,robot=robot,prev=prev,views=views)
            x={k:torch.as_tensor(data[k],device=device,dtype=torch.long if k in ("ids","skills")
                                 else torch.float32) for k in INPUT}
            y=actor(**x)[0].cpu().numpy()
            ref=actor.reference(x["ids"],x["goals"]).cpu().numpy()
            out=wrist(y)
            assert out.shape==(10,5,14) and np.isfinite(out).all()
            record.append(dict(**data,raw=y,affine=ref,decoded=out.copy()))
            elapsed.append(time.monotonic()-now)
            return out,rows

        def close(self):
            pass

    tapped=PolicyTap(policy)
    sim=StepTap(env)
    with patch.object(bench58,"observe",observe),patch.object(bench58,"project",project), \
         patch.object(controller58,"Controller",Deployed):
        bench58.run(sim,tapped,d,j,task)
    assert len(record)==114 and len(issued)==10
    logs={k:np.stack([r[k] for r in record],axis=1) for k in record[0]}
    sent=np.stack(tapped.sent).reshape(114,10,5,14).transpose(1,0,2,3)
    native=torch.stack(sim.native).cpu().numpy()
    np.savez_compressed(d/"deployed.npz",**logs,sent=sent,native=native,latency=elapsed)
    save(d/"targets.json",[v.targets for v in memory])
