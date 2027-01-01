"""Offline acceptance of authenticated V0.5.6 seventh-round numerical receipts."""
from datetime import datetime
import hashlib
import json
import os
import sys
import time
from zipfile import ZipFile

from science_delivery import digest, load, info_for_gate, save
from dump81 import paths
from export120 import configure, BRANCHES as ALL
from review88 import result, BASE, RUNS
from original90 import COMMIT

configure()
FIT, = ALL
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
        assert node["attempts"] == 1 and node["script"] == "src/branch120.py"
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
    from itertools import product
    import math
    from pathlib import Path
    plan=load(p)
    assert plan["plan"]["budget"]==dict(cpu=5)
    assert c["source"]==digest(RUNS/"research/v056_fit116/plan.json")
    assert c["groups"]==["I10","I01","I11"] and c["training"]==[3072,3073]
    assert c["episodes"]==c["updates"]==c["gpu_seconds"]==0
    for f in ("branch120.py","test_branch120.py"):
        assert digest(Path(__file__).with_name(f))==plan["files"]["src/"+f]
    assert out["unit"]==dict(tests=True) and out["fit"]==dict(updates=0,episodes=0)
    assert out["evaluate"]==out["verify"]
    meta=result("v056_fit92","pilot")["meta"]
    assert out["pilot"]["roots"]==meta["dev_seeds"]
    assert set(meta["dev_seeds"]).isdisjoint(meta["train_seeds"]+meta["excluded_train_seeds"])
    fit=result("v056_fit116","fit")
    rows=out["verify"]
    assert set(rows)=={f"{g}_{s}" for g,s in product(c["groups"],c["training"])}
    for k,r in rows.items():
        assert r["sha"]==fit[k]["sha"]==plan["files"][f"weights/v056_fit116/{k}.pt"]
        assert r["transitions"]==1130
        parts={"I10":{"forward"},"I01":{"local"},"I11":{"local","forward"}}[k.split("_")[0]]
        assert set(r["start"])==set(r["end"])==parts
        for a in (r["start"],r["end"]):
            for v in a.values():
                assert set(v)=={"act","actor","predictor","image","state"}
                assert all(math.isfinite(j) and j>=0 for j in v.values())
        fields=set()
        if "forward" in parts:fields.update(("f_matched","f_copy","f_swap","f_change"))
        if "local" in parts:fields.update(("i_matched","i_swap","i_zero","i_change"))
        assert set(r["dev"])==fields
        assert all(len(vals)==10 and all(math.isfinite(x) and x>=0 for x in vals) for vals in r["dev"].values())
    save(d/"branches.json",dict(tables=summary(rows),source=version))


def summary(rows):
    from publish88 import table
    from statistics import mean
    f,inv=[],[]
    for g,r in sorted(rows.items()):
        for k,p,collection,base in [("local","i",inv,"zero"),("forward","f",f,"copy")]:
            if k not in r["end"]:continue
            d=r["dev"]
            def avg(t):return f"{mean(d[p+'_'+t]):.7f}"
            n=sum(y>x for x,y in zip(d[p+"_matched"],d[p+"_swap"],strict=True))
            collection.append([g,*[f'{r[z][k]["act"]:.7f}' for z in ("start","end")],
                               avg("matched"),avg("swap"),avg(base),avg("change"),n])
    return [table(["模型","初始梯度","末次梯度","匹配","换动作","复制状态","预测变化","误差增大轨数"],f),
            table(["模型","初始梯度","末次梯度","匹配","换视觉差","零视觉差","动作变化 mm","误差增大轨数"],inv)]


def validate(d,items,path=None):
    from pathlib import Path
    if path is None:
        path=Path("reports/v0.5.6/V056_feedback.md")
    body=path.read_text(encoding="utf8")
    assert all(body.count(v)==1 for v in summary(result(FIT)))
    # The workflow gate reserves checks.json for its manifest.
    config = d / "conditioning.json"
    save(config,dict(text=dict(file=os.path.relpath(path,d),count="trim",max=100000,
        required=["CPU","1,130","I11","I01","I10","v056_branch120"],forbidden=["@@","TODO"])))
    items.append(("conditioning","content",config))
    save(d/"published.json",{path.name:digest(path)})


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
    elif action == "release" and name == FIT:
        run(ALL, True)
    else:
        raise ValueError("Expected receipt <id> or release v056_branch120")
