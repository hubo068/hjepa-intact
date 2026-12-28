"""Paired 10-layout development run; same seed and dynamics for both controllers."""
import os
import hashlib
import sys
import numpy as np
import cv2
from audit import ROOT, save, load, paths, arrays
from physics04 import REV,OFFICIAL,VisualServo,episode,start,client,request,eval_config
from fit04 import Live04

SEEDS=list(range(200,210))
def main():
    cv2.setNumThreads(1)
    folder=ROOT/"runs"/os.environ["RUN"]
    folder.mkdir()
    fit=ROOT/"runs"/os.environ["GOAL"]
    assert (fit/"goal04.json").is_file()
    sha=hashlib.sha256((OFFICIAL/"src/maniparena_sim/policy/server_client.py").read_bytes()).hexdigest()
    save(folder/"protocol.json",dict(backend="independent MuJoCo Cartesian, non-official",
            client_revision=REV,client_sha256=sha,goal=fit.name,budget=160,seeds=SEEDS,
            scoring="all OBB footprints inside paired rectangles, rest height +/-3mm, speed below .01 m/s, home within .015m, open hands, 3 consecutive blocks"))
    save(folder/"robot04.json",eval_config())
    summary={}
    for kind in ("servo","intact"):
        ctrl=VisualServo() if kind=="servo" else Live04(fit)
        with start(lambda:ctrl) as port:
            results=[]
            for seed in SEEDS:
                r=episode(folder,seed,kind,ctrl,port,160,record=seed==SEEDS[0])
                save(folder/f"{kind}_{seed}.json",r)
                results.append(r)
                print(kind,seed,r["n"],r["stage"],r["reason"],r["success"],r["blocks"],r["clipped_commands"])
            summary[kind]=dict(success=sum(r["success"] for r in results),trials=len(results),
                       placed=sum(r["n"] for r in results),home=sum(r["home"] for r in results),
                       mean_blocks=float(np.mean([r["blocks"] for r in results])),
                       any_contact=sum(sum(r["contact_samples"])>0 for r in results),
                       any_lift_30mm=sum(max(r["peaks_m"])>.047 for r in results),
                       clip_count=sum(r["clipped_commands"] for r in results))
    save(folder/"summary.json",summary)
    print(summary)


if __name__=="__main__": main()
