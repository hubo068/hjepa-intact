"""Daily, project-only adapter for multi-GPU campaigns and archived physical scores.

Use deploy.ps1 -Stage research -Protocol72. All commands and resource limits
are provided by a reviewed, versioned module. No free-form remote shell plans.
"""
from pathlib import Path
import os,sys,json,subprocess,importlib,time
from science_checks import require,digest,load
import science_runner as runner

ROOT=Path("/data/hubo/H-JEPA+INTACT")
REGISTRY={"v055i_pilot":"pilot72","v055i_retry":"retry72","v055i_transfer":"branch75",
          "v055i_risk":"branch74","v055i_more":"more74","v055i_screen":"screen72",
          "v055i_switch":"timing72","v055i_score":"analysis72"}
VERSION="V055 supplement III"
BASE=["src/protocol72.py","src/science_entry.py","src/science_remote.py",
      "artifacts/v01/split.json","logs/v055c_design.json","logs/v055f_selection.json",
      "logs/v055g_screen.json"]


def node(identifier,needs,**cost):
    return dict(id=identifier,needs=needs,cost=cost or {"cpu":1},
                args=[identifier],script="src/protocol72.py",outputs=["result.json"],attempts=1)


def contract(run,description,inputs,nodes,**extra):
    names=set(inputs+BASE+["src/"+REGISTRY[run]+".py"])
    budget={}
    for n in nodes:
        for k,v in n["cost"].items():
            budget[k]=budget.get(k,0)+v
    assert nodes[0]["id"]=="unit" and nodes[-1]["id"]=="verify"
    return dict(run_id=run,inputs=sorted(names),budget=budget,tasks=nodes,
                campaign=dict(version=VERSION,blind_access=False,
                history="V055_dynamics frozen screen 3163b0097e35, 40 roots",
                objective=description,**extra))


def checks():
    require(__debug__ and Path.cwd()==ROOT and Path(__file__).resolve().parent==ROOT/"src","project")
    require((ROOT/"data").resolve()==Path("/data/hubo/maniparena"),"data")
    from isaac_evidence import frozen
    frozen(ROOT)


def action(run):
    require(run in REGISTRY,"unknown campaign")
    return importlib.import_module(REGISTRY[run])


def run_many(commands,gpus=True):
    """Start at most one worker per idle device. Wait for all, including on partial failure."""
    if gpus:
        assert len(commands)<=4
        s=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits"],text=True)
        idle={i for i,m,u in (map(int,x.split(",")) for x in s.splitlines()) if m<1100 and u<5}
        require(set(range(len(commands)))<=idle,"occupied GPU, do not launch")
    ps=[]
    try:
        for rank,cmd in enumerate(commands):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank) if gpus else "")
            ps.append(subprocess.Popen(cmd,cwd=ROOT,env=env))
        exits=[p.wait() for p in ps]
        require(not any(exits),"worker failures "+str(exits))
    finally:
        for p in ps:p.wait()


def task(stage):
    checks()
    run=os.environ["HJ_RUN_ID"]
    spec=action(run)
    out=Path(os.environ["HJ_TASK_DIR"])
    assert stage==os.environ["HJ_TASK_ID"]
    folder=ROOT/"runs/research"/run
    assert out.resolve().is_relative_to(folder)
    assert digest(folder/"plan.json")==os.environ["HJ_PLAN_SHA256"]
    plan=load(folder/"plan.json")["plan"]
    assert plan==spec.design()
    start=time.time()
    result=spec.execute(stage,plan)
    assert result and plan==spec.design()
    runner.save(out/"result.json",dict(stage=stage,plan=os.environ["HJ_PLAN_SHA256"],
            elapsed_s=time.time()-start,result=result))


def main(mode,run,*args):
    checks()
    module=action(run)
    folder=ROOT/"runs/research"/run
    if mode=="freeze":
        p=module.design()
        require(p["run_id"]==run and p["campaign"]["blind_access"] is False,"campaign")
        print(json.dumps(dict(plan_sha256=runner.freeze(p,folder),budget=p["budget"])))
    elif mode=="run":
        s=runner.run(folder,args[0])
        assert s["status"]=="done" and "verify" in s["accepted"]
        print("VERIFIED",run,s["remaining"])
    else:raise ValueError(mode)


if __name__=="__main__":
    if os.environ.get("HJ_TASK_ID"):task(sys.argv[1])
    else:main(*sys.argv[1:])
