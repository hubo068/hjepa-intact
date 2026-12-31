"""Compare Isaac-side and audit-side *actor* inference on held development inputs only."""
import os
from pathlib import Path
import sys
import subprocess
import tempfile

import numpy as np

DEV="runs/v056_control85_Ref25/deployed.npz"


def sample(folder,jobs):
    import torch
    from fork100 import Actor
    from robotdata91 import INPUT
    torch.set_num_threads(2)
    with np.load(DEV) as z:
        obs={k:z[k][:,:58] for k in INPUT}
    with torch.inference_mode():
        for j in jobs:
            act=Actor(j,"cpu")
            ys,refs=[],[]
            for q in range(58):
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
    from fork100 import _load, _replica
    from robotdata91 import INPUT
    from audit93 import replica,check_decisions
    import actor97,robot92
    from unittest.mock import patch
    torch.set_num_threads(2)
    env=Path("runtime/isaac04").resolve()
    with tempfile.TemporaryDirectory(dir="cache") as tmp:
        folder=Path(tmp)
        path=folder/"jobs.json"
        path.write_text(json.dumps(jobs))
        subprocess.run([str(env/"labenv/bin/python"),"-B","src/runtime100.py",str(path)],check=True,
             env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PROJECT=str(Path.cwd()),
                      LD_LIBRARY_PATH=f"{env}/compat:{env}/py/lib"))
        with np.load(DEV) as z:
            obs={k:z[k][:,:58] for k in INPUT}
        result={}
        for j in jobs:
            with np.load(folder/(j["run"]+".npz")) as t:
                check_decisions(j["use"],obs,t,t["raw"],t["base"])
                with patch.object(robot92,"step92",actor97.step):
                    result[j["run"]]=_replica(replica,_load(j),j["use"],obs,t,t["raw"],t["base"])
    return result


if __name__=="__main__":
    import json
    path=Path(sys.argv[1])
    sample(path.parent,json.loads(path.read_text()))
