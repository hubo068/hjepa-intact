"""Use the frozen V055d path to send all 70 values, with causal input audits."""
from unittest.mock import patch
import numpy as np
import torch

import closed65
from baseline62 import digest
from schedule68 import checkpt


class Tap:
    def __init__(self,j,device):
        path=checkpt(j)
        assert digest(path)==j["weights"]
        if j["dir"]=="v055f":
            from control68 import Driver
            m=Driver(j["policy"])
        else:
            from dynamics69 import Dynamics
            m=Dynamics(j["variant"],j["policy"])
        m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        self.net=m.to(device).eval()
        self.traces=[]

    def __call__(self,**x):
        y,raw,z,h,ref=self.net(**x)
        self.ref=ref
        ids,skills=self.net.progress
        row=dict(index=ids,unit=skills,correction=raw.float()*self.net.unit)
        self.traces.append({k:v.detach().cpu().numpy() for k,v in row.items()})
        return y,raw,z,h,ref

    def reference(self,ids,goals):
        return self.ref


def execute(env,policy,d,j,task,dino):
    import baseline62
    if j["mode"]=="capture":
        return baseline62.run(env,policy,d,j,task)
    if j.get("op")=="record":
        import live61,design65
        from schedule68 import modify
        with patch.object(live61,"intervene",modify):
            return design65.collect(env,policy,d,j,task)
    tap=Tap(j,env.unwrapped.device)
    with patch.object(closed65,"restore_model",lambda *args:tap):
        closed65.execute(env,policy,d,j,task,dino)
    assert len(tap.traces)==114
    info={k:np.stack([r[k] for r in tap.traces],axis=1) for k in tap.traces[0]}
    with np.load(d/"deployed.npz") as actual:
        np.testing.assert_allclose(info["correction"]+actual["affine"],actual["raw"],rtol=0.,atol=1.e-6)
    np.savez_compressed(d/"decisions.npz",**info)
