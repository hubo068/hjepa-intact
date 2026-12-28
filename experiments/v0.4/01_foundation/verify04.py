"""Checkpoint/transport preflight, followed by the two actor execution modes."""
import os
import platform
import importlib.util
import sys
import subprocess
import json
import cv2
import av
import numpy as np
from pathlib import Path
from audit import ROOT,save,paths,arrays
from bridge04 import start,eval_config
from physics04 import episode,client,request,OFFICIAL,REV
from refine04 import Refined
from serve04 import FIT,Live04,IsaacConvention
from extract04 import partitions


def main():
    folder=ROOT/"runs"/os.environ["RUN"]
    folder.mkdir()
    cv2.setNumThreads(1)
    cfg=eval_config()
    cfg.update(format="bimanual_lerobot",working_path=str(ROOT/"runs"/"isaac04"))
    save(folder/"robot04.json",cfg)
    env=dict(revision=REV,python=sys.version,libc=platform.libc_ver(),kernel=platform.release(),
             docker_socket=Path("/var/run/docker.sock").exists(),
             installed={k:importlib.util.find_spec(k) is not None for k in ["isaaclab","isaacsim","isaaclab_arena"]})
    if not env["installed"]["isaaclab"]:
        r=subprocess.run([sys.executable,str(OFFICIAL/"scripts/eval.py"),"--robot","bimanual","--task","sort_blocks",
                     "--config",str(folder/"robot04.json")],capture_output=True,text=True,timeout=30)
        env.update(preflight_exit=r.returncode,stderr=r.stderr[-1600:])
    save(folder/"isaac_preflight.json",env)
    print("Preflight",env)
    live=Live04(FIT)
    # Real RGB and pose; only the gripper convention is converted to test the transport.
    ep=partitions()["val"][0]
    state=arrays(ep)[0][:16,:14].copy()
    state[:,[6,13]]=5.717175*(1-state[:,[6,13]]/4.5)
    frames=[]
    for p in paths(ep)[1]:
        with av.open(str(p)) as vid:
            selected=[]
            for i,f in enumerate(vid.decode(video=0)):
                if i%5==0: selected.append(f.to_ndarray(format="rgb24"))
                if i==15: break
            frames.append(selected)
    trials=[]
    with start(lambda:IsaacConvention(live)) as port:
        for _ in range(2):
            c=client(port)
            try:
                out=np.stack([request(c,list(im),state[i*5]) for i,im in enumerate(zip(*frames))])
                assert out.shape==(4,5,14) and np.isfinite(out).all()
                assert (out[:,:,[6,13]]>=0).all() and (out[:,:,[6,13]]<=5.71718).all()
                trials.append(out)
            finally:
                c.close()
    np.testing.assert_allclose(*trials,atol=1e-5,rtol=1e-5)
    save(folder/"bridge_check.json",dict(validation_episode=ep,shape=list(np.shape(trials)),
            max_reset_difference=float(abs(trials[0]-trials[1]).max()),calibration_verified=False))
    ckpt=ROOT/"runs/adapt04_20261226_220043/tracker.pt"
    summary={}
    seeds=list(range(400,410))
    save(folder/"protocol.json",dict(seeds=seeds,steps=160,actor=FIT.name,tracker=ckpt.parent.name,
          modes=["raw5","endpoint"],iterations=5,regularization=.0001,backend="MuJoCo Cartesian"))
    for kind in ("raw5","endpoint"):
        policy=Refined(live,ckpt,kind=="endpoint")
        rows=[]
        with start(lambda:policy) as port:
            for seed in seeds:
                r=episode(folder,seed,kind,policy,port,160,record=seed==seeds[0])
                for key in ("initial_absolute_xyz","final_absolute_xyz","latent_shift"):
                    r[key]=float(np.mean([d[key] for d in policy.diag]))
                if seed==seeds[0]:
                    save(folder/(kind+"_actor.json"),policy.diag)
                save(folder/f"{kind}_{seed}.json",r)
                rows.append(r)
                print(kind,seed,r["stage"],r["n"],r["success"],r["reason"],r["final_absolute_xyz"])
        summary[kind]=dict(success=sum(r["success"] for r in rows),trials=len(rows),
             placed=sum(r["n"] for r in rows),home=sum(r["home"] for r in rows),
             initial_xyz=float(np.mean([r["initial_absolute_xyz"] for r in rows])),
             final_xyz=float(np.mean([r["final_absolute_xyz"] for r in rows])),
             mean_latent_shift=float(np.mean([r["latent_shift"] for r in rows])),
             mean_blocks=float(np.mean([r["blocks"] for r in rows])))
        save(folder/"refinement.json",summary)
        print(summary)

if __name__=="__main__": main()
