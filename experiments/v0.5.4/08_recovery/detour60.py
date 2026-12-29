"""Paired 295-step local motion check. Never used for choosing the six main policies."""
import json
import os
import subprocess
import sys
import time
from unittest.mock import patch
import numpy as np

from study60 import D, L, digest, save
from crossplan60 import SOURCE

TAG="v054d_detour"


def launch(g):
    assert g in (2,3)
    cfg=json.loads((D/SOURCE/"config.json").read_text())
    tag=TAG+str(g)
    methods=["outside","back","diagonal"]
    if g==3:methods.reverse()
    save(L/(tag+"_start.json"),dict(num=10,task="sort_blocks",time=time.ctime(),gpu=g))
    save(L/(tag+"_00.json"),dict(mode="sort",op="clear",seeds=cfg["job"]["seeds"],source=SOURCE,
                                 sha=digest(D/SOURCE/"state.npz"),order=methods,first=295,last=590))
    save(L/(tag+"_01.json"),dict(mode="stop"))
    with (L/(tag+".launcher")).open("x") as log:
        subprocess.run(["bash","src/launch60.sh"],env=dict(os.environ,GPU43=str(g),RUN=tag),
                       stdout=log,stderr=subprocess.STDOUT,check=True)


def detour(original,mode,q,last,requests):
    assert mode in ("outside","back","diagonal")
    cmd=original("outside",q,last,requests)
    if mode=="outside" or not 75<=q<=86:return cmd
    # During the second crossing withdraw slightly toward the free side.
    # Smoothly rejoin the reference once the released yellow arm has risen.
    t=q*5+np.arange(1,6)
    ramp=np.minimum((t-375)/12.,(435-t)/20.)
    w=.5-.5*np.cos(np.pi*np.clip(ramp,0.,1.))
    dx,dy=(-.042,0.) if mode=="back" else (-.040,-.040)
    cmd[:,7:9]+=w[:,None]*np.array([dx,dy])
    return cmd


def run(env,policy,d,j,task):
    import crossing60
    original=crossing60.modify
    with patch.object(crossing60,"modify",lambda *a:detour(original,*a)):
        save(d/"modifier.json",dict(sha=digest(__file__)))
        return crossing60.run(env,policy,d,j,task)


if __name__=="__main__":launch(int(sys.argv[1]))
