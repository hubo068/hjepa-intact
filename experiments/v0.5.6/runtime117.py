"""Compare Isaac-side and audit-side *actor* inference on held development inputs only."""
import os
from pathlib import Path
import sys
import subprocess
import tempfile

import numpy as np

DEV="runs/v056_control85_Ref25/deployed.npz"
# Identical causal single-packet decisions around each dispatch, transport,
# release and withdrawal. No test images, step histories or simulator access.
PACKETS=(0, 12, 24, 28, 32, 40, 56, 68, 88, 113)


def sample(folder,jobs):
    import torch
    from live117 import Actor
    from robotdata91 import INPUT
    torch.set_num_threads(2)
    with np.load(DEV) as z:
        obs={k:z[k][:,PACKETS] for k in INPUT}
    with torch.inference_mode():
        for j in jobs:
            act=Actor(j,"cpu")
            ys,refs=[],[]
            for q in range(len(PACKETS)):
                x={k:torch.as_tensor(v[:,q],dtype=torch.long if k in ("ids","skills")
                                     else torch.float32) for k,v in obs.items()}
                y,_,_,_,ref=act(**x)
                ys.append(y.numpy())
                refs.append(ref.numpy())
            traces={k:np.stack([r[k] for r in act.traces],axis=1) for k in act.traces[0]}
            np.savez(folder/(j["run"]+".npz"),**traces,raw=np.stack(ys,1),base=np.stack(refs,1))
    print("actor smoke",torch.__version__,len(jobs),flush=True)


def verify(jobs):
    import torch
    import json
    from live117 import load_actor, audited_step
    from robotdata91 import INPUT
    from audit93 import replica,check_decisions
    import robot92
    from unittest.mock import patch
    torch.set_num_threads(2)
    env=Path("runtime/isaac04").resolve()
    with tempfile.TemporaryDirectory(dir="cache") as tmp:
        folder=Path(tmp)
        path=folder/"jobs.json"
        path.write_text(json.dumps(jobs))
        subprocess.run([str(env/"labenv/bin/python"),"-B","src/runtime117.py",str(path)],check=True,
             env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PROJECT=str(Path.cwd()),
                      LD_LIBRARY_PATH=f"{env}/compat:{env}/py/lib"))
        with np.load(DEV) as z:
            obs={k:z[k][:,PACKETS] for k in INPUT}
        result={}
        shared={}
        assert len(jobs) == len({(j["policy"], j["training"]) for j in jobs})
        for j in jobs:
            with np.load(folder/(j["run"]+".npz")) as t:
                check_decisions(j["use"],obs,t,t["raw"],t["base"])
                # Same weights and observations must yield the same normalized
                # actor residual, including when the fitted prior is removed.
                if j["policy"] in ("G6","G6Half","G6Zero"):
                    old=shared.setdefault(j["training"],(j["weights"],t["plan"]))
                    assert old[0]==j["weights"]
                    np.testing.assert_allclose(t["plan"],old[1],atol=1.e-6,rtol=0.)
                with torch.inference_mode(), patch.object(robot92,"step92",audited_step),patch.object(robot92,"BASELINES",()):
                    result[j["run"]]=replica(load_actor(j),j["use"],obs,t,t["raw"],t["base"])
    return result


if __name__=="__main__":
    import json
    path=Path(sys.argv[1])
    sample(path.parent,json.loads(path.read_text()))
