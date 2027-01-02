"""Offline acceptance of authenticated V0.5.6 eighth-round and V0.6 numerical receipts."""
from datetime import datetime
import hashlib
import json
import os
import sys
import time
from zipfile import ZipFile

from science_delivery import digest, load, info_for_gate, save
from dump81 import paths
from export121 import configure, BRANCHES as ALL
from review88 import result, BASE, RUNS
from original90 import COMMIT

configure()
SCENE,FIT,DEV,ROOTS,PAIR,HIGH,HDEV,HPAIR,MT,MDEV,MPAIR = ALL
PRIOR = "v056_pair93"
STAGES = ("unit", "pilot", "fit", "evaluate", "verify")


def verify(d, name, items):
    if not __debug__ or name not in ALL:
        raise ValueError("Expected one registered run and assertions enabled")
    work = RUNS / "research" / name
    with ZipFile(BASE / (name + ".zip")) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert sorted(archive.namelist()) == sorted(list(manifest) + ["manifest.json"])
        assert set(manifest) == {f.relative_to(BASE).as_posix() for f in paths(BASE, name)}
        for key, h in manifest.items():
            assert (BASE / key).resolve().is_relative_to(work.resolve())
            assert digest(BASE / key) == h == hashlib.sha256(archive.read(key)).hexdigest()
    p = work / "plan.json"
    plan = load(p)["plan"]
    c = plan["campaign"]
    state = load(work / "state.json")
    version = digest(p)
    assert c["blind_access"] is False and plan["run_id"] == name == state["run_id"]
    assert state["status"] == "done" and version == state["plan_sha256"]
    assert digest(work / "events.json") == state["events_sha256"]
    assert set(state["remaining"]) == set(plan["budget"]) and not any(state["remaining"].values())
    assert len(state["attempts"]) == len(state["accepted"]) == len(STAGES)
    assert [node["id"] for node in plan["tasks"]] == list(STAGES)
    out, costs = {}, {}
    for node in plan["tasks"]:
        k = node["id"]
        assert node["attempts"] == 1 and node["script"] == "src/protocol121.py"
        for key, value in node["cost"].items():
            costs[key] = costs.get(key, 0) + value
        ref = state["accepted"][k]
        assert ref["path"] == f"attempts/{k}/1"
        file = work / ref["path"] / "out/result.json"
        assert file.resolve().is_relative_to(work.resolve()) and digest(file) == ref["hashes"]["result.json"]
        r = load(file)
        assert r["stage"] == k and r["plan"] == version
        out[k] = r["result"]
    assert costs == plan["budget"]
    config = d / (name + "_ops.json")
    save(config, dict(progress=dict(events=os.path.relpath(work / "events.json", d), run_id=name,
          expected_version=version, expected_total=len(out), max_age_s=86400, max_idle_s=1800, require_done=True)))
    items.append((name + "_run", "ops", config))
    assert c["author_revision"] == COMMIT
    assert c["prior_sha"] == digest(RUNS / "research" / PRIOR / "plan.json")
    audit(d, name, c, out, p, version, items)
    return version, load(work / "events.json")[-1]["at"]


def audit(d,name,c,out,p,version,items):
    from pathlib import Path
    cfg=c["budget_policy"]
    assert cfg["withheld"]==[3] and cfg["max_gpus"]==3 and cfg["episodes"]==750 and cfg["hours"]==16
    assert sum(cfg["allocation"].values())<=16*3600
    info=load(p)
    budget=info["plan"]["budget"]
    assert cfg["allocation"][name]==budget.get("gpu_seconds",0)
    assert cfg["assigned"].get(name,0)==budget.get("episodes",0)
    for script in ["protocol121.py", {SCENE:"scene121.py",FIT:"fitdyn122.py",HIGH:"learn126.py",MT:"learn126.py",ROOTS:"roots123.py",MDEV:"trialmt128.py",MPAIR:"trialmt128.py"}.get(name,"trial123.py")]:
        path=Path(__file__).with_name(script)
        if not path.exists():path=path.parent.parent/"v0.6"/script
        assert digest(path)==info["files"]["src/"+script]
    v=out["verify"]
    if name==SCENE:
        assert v==out["evaluate"] and len(v["rows"])==640
        old=result("v056_pair118")["records"]
        rows={(r["group"],r["training"],r["seed"]):r for b in old for r in b["rows"]}
        assert len(rows)==640
        for u in v["rows"]:
            r=rows.pop((u["group"],u["training"],u["seed"]))
            a=r["pieces"]["yellow"]
            assert u["target"]==a["target"] and u["event"]==a["event"] and u["slip"]==a["slip"]
            if "requested" in u:
                assert max(abs(x+y-z) for x,y,z in zip(u["ref"],u["residual"],u["requested"]))<1.e-6
        assert not rows
    elif name==FIT:
        from auditdyn122 import audit_fit
        audit_fit(out,c,info["plan"],info["files"])
    elif name in (MT,HIGH):
        assert v==out["evaluate"]
        if name==MT:
            from checkmt128 import audit as audit_mt
            audit_mt(d,name,c,out,p,version,items)
            f=out["fit"]["0"]
            assert len(v["tests"])==18 and v["updates"]==5400 and v["jobs"]==38
            assert set(v["details"])==set(f["models"]) and v["manifest"]==f["manifest"]
            for k,a in f["models"].items():
                assert a["sha"]==v["details"][k]["sha"] and a["actor_after"]!=a["actor_before"]
        else:
            from auditplan127 import audit as audit_high
            audit_high(out,c,info["plan"],info["files"])
            assert set(v)=={"3072","3073"} and len(out["fit"])==2
            for i,s in enumerate(cfg["seeds"]):
                z=out["fit"][str(i)]
                assert z["updates"]==3000 and z["seed"]==s
    elif name==ROOTS:
        assert v["roots"]==cfg["layouts"] and len(v["prefix"])==2
    elif name in (MDEV,MPAIR):
        from checkmt128 import audit
        audit(d,name,c,out,p,version,items)
    else:
        from stats124 import check
        check(d,name,c,out,p,version,items)


def run(branches, release=False):
    if not __debug__ or not branches or not set(branches) <= set(ALL):
        raise ValueError("Use reviewed branch ids under normal Python")
    d = BASE / ("check_" + str(time.time_ns()))
    d.mkdir()
    items, versions, completed = [], {}, []
    for branch in branches:
        v, end = verify(d, branch, items)
        versions[branch] = v
        completed.append(datetime.fromisoformat(end).timestamp())
    if release:
        assert branches == ALL
        from publish129 import validate
        validate(d, items)
    ahead = max(completed) - time.time()
    if 0 < ahead <= 60:
        time.sleep(ahead + .2)
    receipts = info_for_gate(d, items)
    save(d / "source.json", dict(versions=versions, checks=receipts))
    print(d.name, receipts)


if __name__ == "__main__":
    action, name = sys.argv[1:]
    if action == "receipt":
        run([name])
    elif action == "release" and name == MPAIR:
        run(ALL, True)
    else:
        raise ValueError("Expected receipt <id> or release v06_mtpair128")
