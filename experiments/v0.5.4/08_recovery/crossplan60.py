"""Local trajectory diagnostics on a previously scored outlier, outside the evaluation."""
import os, subprocess, sys, time
from study60 import D,L,digest,save,json

SOURCE="v054d_gpu0_12_sort"
TAG="v054d_cross"


def launch(g):
    assert g in (0,1)
    cfg=json.loads((D/SOURCE/"config.json").read_text())
    seeds=cfg["job"]["seeds"]
    assert seeds[0]==58536557
    plan=["original","delay","over","outside","repeat"]
    if g:plan=["original","outside","over","delay","repeat"]
    save(L/(TAG+str(g)+"_start.json"),dict(num=10,task="sort_blocks",time=time.ctime(),gpu=g))
    save(L/(TAG+str(g)+"_00.json"),dict(mode="sort",op="crossing",seeds=seeds,source=SOURCE,
        sha=digest(D/SOURCE/"state.npz"),order=plan,first=295,last=420))
    save(L/(TAG+str(g)+"_01.json"),dict(mode="stop"))
    with (L/(TAG+str(g)+".launcher")).open("x") as log:
        subprocess.run(["bash","src/launch60.sh"],env=dict(os.environ,GPU43=str(g),RUN=TAG+str(g)),
                       stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":launch(int(sys.argv[1]))
