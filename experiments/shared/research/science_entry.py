"""Daily research entry. Server workers run without a desktop or an SSH session."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

from science_checks import BASELINE, digest, load, require

REMOTE = Path("/data/hubo/H-JEPA+INTACT")
HERE = Path(__file__).resolve()
SERVER = HERE.parent.name == "src"
ROOT = HERE.parents[1] if SERVER else HERE.parents[3]


def project():
    require(Path.cwd().resolve()==ROOT and not sys.flags.optimize, "use project root, without -O")
    if SERVER:
        require(ROOT==REMOTE and (ROOT/"data").resolve()==Path("/data/hubo/maniparena"),"wrong A10 project")
    else:
        require((ROOT/"deploy.ps1").exists() and (ROOT/"reports/v0.5.5/V055_dynamics.md").exists(),
                "wrong project")


def workspace(run_id):
    require(re.fullmatch(r"[a-z][a-z0-9_]{2,60}",run_id),"use a simple run_id")
    p = ROOT/("runs" if SERVER else "tmp")/"research"/run_id
    require(p.resolve()==p,"indirect run directory")
    return p


def audit_plan(run_id):
    # A CPU-only replay of existing physical records; no model updates or simulation.
    require(SERVER, "Isaac evidence must run at A10")
    inputs=["artifacts/v01/split.json", "logs/v055g_screen.json", "logs/v055g_fit.json",
            "logs/v055f_design.json","logs/v055f_selection.json","logs/v055h_timing.json"]
    inputs+=["src/"+s for s in ("science_entry.py","science_checks.py","science_runner.py",
            "train69.py","dynamics69.py","deploy68.py","predict69.py","sensor65.py","control68.py",
            "evidence66.py","audit66.py","score65.py","score69.py","stats68.py","clock70.py")]
    task=dict(id="audit",script="src/isaac_evidence.py",args=[],needs=[],cost={"cpu":1},
              attempts=2,outputs=["isaac.json"])
    research=dict(kind="audit055",protocol=BASELINE,objective="verify actual Isaac operations",
                  history="V055_dynamics",hypothesis="paired jobs match the frozen protocol",
                  criterion="split, graph, model, packets and score agree",next="review independent paired table")
    return dict(run_id=run_id,budget={"cpu":2},inputs=inputs,tasks=[task],research=research)


def plan_file(p, run_id):
    from science_runner import check_path
    require(p and p.suffix==".json" and not any(c in str(p) for c in "*?[]"), "use a literal JSON plan")
    file=check_path(ROOT,p)
    rel=file.relative_to(ROOT)
    require(rel.parts[0] in (("uploads",) if SERVER else ("tmp","experiments")) and
            all(not s.startswith(".") for s in rel.parts) and file.is_file(), "use project trial plans")
    data=load(file)
    require(data["run_id"]==run_id and data["research"]["kind"]=="trial"
            and data["research"]["domain"] in ("offline","isaac","mujoco","fixture")
            and data["research"]["blind_access"] is False and data["tasks"], "wrong ID or scope")
    return data


def result_file(folder):
    import science_runner as runner
    record=runner.status(folder)
    require(record["status"]=="done" and record["science"]["mode"]=="audit055","not a finished audit")
    # Only export the original historical receipt. Never certify today's state
    # of the simulator, model store or recording directory with a past audit.
    require(digest(folder/"plan.json")==record["plan_sha256"],"audit manifest drift")
    manifest=load(folder/"plan.json")
    require(manifest["plan"]==audit_plan(folder.name), "foreign audit")
    for name,h in manifest["files"].items():
        if not name.startswith("src/science_"):
            require(digest(runner.check_path(ROOT, name))==h, "changed audited input "+name)
    from isaac_evidence import frozen
    split,sources=frozen(ROOT)
    item=record["accepted"]["audit"]
    path=folder/item["path"]/"out"/"isaac.json"
    require(path.resolve().is_relative_to(folder) and digest(path)==item["hashes"]["isaac.json"],"evidence drift")
    evidence=load(path)
    require(evidence["source_sha256"]==sources and evidence["split"]==split,"wrong historical inputs")
    return path


def main(argv=None):
    project()
    p=argparse.ArgumentParser()
    p.add_argument("action", choices=("audit055","review055","freeze","run","status","export","drill","doctor","release","exporttrial","plancheck"))
    p.add_argument("--id",default="research")
    p.add_argument("--plan",type=Path)
    p.add_argument("--approve")
    p.add_argument("--inject",action="store_true")
    a=p.parse_args(argv)
    folder=workspace(a.id)
    if a.action=="plancheck":
        plan_file(a.plan,a.id)
        print(digest(a.plan))
        return
    if a.action=="doctor":
        paths=[HERE.parent/k for k in ("science_runner.py","science_checks.py","science_entry.py",
                "science_delivery.py","isaac_evidence.py","replay055.py","science_faults.py",
                "science_remote.py","science_example.py")]
        require(all(x.is_file() for x in paths),"incomplete research tooling")
        for f in paths:
            compile(f.read_bytes(), f.name, "exec")
        answer={"preflight":"PASS","modules":{f.name:digest(f) for f in paths}}
    elif a.action=="release":
        from science_remote import release
        require(not SERVER and a.approve, "local release needs a frozen digest")
        answer=release(ROOT,a.id,a.approve)
    elif a.action=="exporttrial":
        from science_remote import export_trial
        require(SERVER and a.approve, "export needs a frozen digest")
        archive=export_trial(ROOT,folder,a.approve)
        print(digest(archive),archive.relative_to(ROOT).as_posix())
        return
    elif a.action=="export":
        require(SERVER, "server export only")
        out=result_file(folder)
        print(digest(out),out.relative_to(ROOT).as_posix())
        return
    elif a.action=="review055":
        require(not SERVER,"personal checks run in the checkout")
        from science_delivery import review
        answer=review(ROOT,folder,a.inject)
    else:
        import science_runner as runner
        if a.action=="audit055":
            plan=audit_plan(a.id)
            # No new launch if already frozen. The runner verifies all frozen inputs on resume.
            if folder.exists() and runner.status(folder)["status"]=="done":
                answer={"status":"done","historical_receipt_only":True,"reuse_sha256":digest(result_file(folder))}
            else:
                if folder.exists():
                    require(load(folder/"plan.json")["plan"]==plan, "run ID already used for another task")
                freeze=runner.status(folder)["plan_sha256"] if folder.exists() else runner.freeze(plan,folder)
                answer=runner.run(folder,freeze)
        elif a.action=="freeze":
            data=plan_file(a.plan,a.id)
            answer=dict(plan_sha256=runner.freeze(data,folder))
        elif a.action=="run":
            require(a.approve,"missing frozen digest")
            answer=runner.run(folder,a.approve)
            if not SERVER and answer["status"]=="done":
                from science_delivery import finish_trial
                answer["delivery"]=finish_trial(folder,answer)
        elif a.action=="drill":
            answer=runner.drill(folder)
        else:
            if not SERVER and (folder/"latest.json").exists():
                where=folder/load(folder/"latest.json")["revision"]
                require(where.resolve().is_relative_to(folder),"review path")
                answer=load(where/"review_state.json")
                if answer["status"]=="running" and not runner.locked(folder/"review.lock"):
                    answer["status"]="interrupted"
            else:
                answer=runner.status(folder)
        if a.action in ("audit055","run") and answer["status"]!="done":
            raise RuntimeError(f"unfinished job: {answer['status']}")
    print(json.dumps(answer,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
