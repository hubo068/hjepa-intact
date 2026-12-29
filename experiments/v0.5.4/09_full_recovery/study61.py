"""V0.5.4 round 4. Immutable queues and splits for state-matched comparisons."""
import random,json,os,sys,subprocess,time
from pathlib import Path
from study51 import digest,save
from labels60 import read
from study60 import spec

L,D=Path("logs"),Path("runs")
TAG="v054e"
ACTIONS=["continue","relift","regrab","view","pose","switch"]
FRESH=random.Random(611204).sample(range(61000000,66000000),100)
DEV=random.Random(610117).sample(range(66000000,69999999),60)
SEEDS=[6101,6102,6103]

def lane(g):return f"{TAG}_gpu{g}"
def name(g,k,mode="sort"):return f"{lane(g)}_{k:02d}_{mode}"

def publish(label,items):
    jobs=[dict(gpu=g,k=k,name=name(g,k,j["mode"]),job=j) for g,k,j in items]
    assert len({a["name"] for a in jobs})==len(jobs)
    save(L/f"{TAG}_{label}.json",dict(jobs=jobs,time=time.ctime()))
    for z in jobs:
        p=L/f"{lane(z['gpu'])}_{z['k']:02d}.json"
        assert not p.exists()
        save(p.with_suffix(".part"),z["job"])
        p.with_suffix(".part").rename(p)

def launch(g):
    tag=lane(g)
    save(L/(tag+"_start.json"),dict(num=10,task="sort_blocks",gpu=g,time=time.ctime()))
    with (L/(tag+".launcher")).open("x") as log:
        subprocess.run(["bash","src/launch61.sh"],check=True,env=dict(os.environ,GPU43=str(g),RUN=tag),
                       stdout=log,stderr=subprocess.STDOUT)

def setup():
    assert len(set(FRESH+DEV))==160
    save(L/f"{TAG}_design.json",dict(train=DEV[:40],validation=DEV[40:],fresh=FRESH,
        draws=[610117,611204],actions=ACTIONS,seeds=SEEDS,actor="Full_601 frozen",
        budget=590,hz=30,primary="Three stable released blocks and both hands home; all 100 fresh layouts",
        unit="layout. average across recovery seeds within layout, never count seeds as layouts",
        rule="First loss/dip alert only varies. At subsequent alerts use fixed view/dip relift. With no alert share the unchanged trajectory.",
        baselines="continue first / ordinary regrab / fixed view / obs / intact; same downstream controller, safe projector, deadline",
        tests="intact minus obs, fixed view, continue; paired layout sign-flip tests Holm, 20000 paired bootstrap percentile CIs",
        utility="P(all)+.20 P(piece)+.10 E(count)/3-.10 E(cost)/180",
        scope="Extended official Isaac sort_blocks simulation, research endpoint, no real robot data"))
    jobs=[]
    for i in range(16):
        xs=DEV+FRESH
        g=i%4
        jobs.append((g,i//4,dict(mode="capture",op="capture",seeds=xs[10*i:10*i+10],packets=4)))
    publish("anchors",jobs)

def pilot(k=4,actions=(3,4,5)):
    jobs=[]
    for g in range(4):
        j=read(L/f"v054d_gpu{g}_13.json")
        jobs.append((g,k,dict(j,op="pilot",actions=list(actions))))
    publish("pilot"+str(k),jobs)

if __name__=="__main__":
    a=sys.argv[1]
    if a=="setup":setup()
    elif a=="pilot":pilot(*map(int,sys.argv[2:]))
    else:launch(int(a))
