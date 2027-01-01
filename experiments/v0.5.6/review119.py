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
from export119 import configure, BRANCHES as ALL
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
        assert node["attempts"] == 1 and node["script"] == "src/response119.py"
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
    from publish88 import table
    plan=load(p)
    assert plan["plan"]["budget"]==dict(cpu=5)
    assert c["source"]==digest(RUNS/"research/v056_fit112/plan.json")
    assert c["epsilon"]==.006 and c["groups"]==["C101","G6","T12","R12"]
    assert c["training"]==[3072,3073]
    assert c["episodes"]==c["updates"]==c["gpu_seconds"]==0
    for f in ("response119.py","test_response119.py"):
        assert digest(Path(__file__).with_name(f))==plan["files"]["src/"+f]
    assert out["unit"]==dict(tests=True) and out["fit"]==dict(updates=0,episodes=0)
    assert out["evaluate"]==out["verify"]
    meta=result("v056_fit92","pilot")["meta"]
    assert out["pilot"]["roots"]==meta["dev_seeds"]
    assert set(meta["dev_seeds"]).isdisjoint(meta["train_seeds"]+meta["excluded_train_seeds"])
    old=result("v056_fit112","fit")
    dev=result("v056_fit112")
    rows=out["verify"]
    assert set(rows)=={f"{g}_{s}" for g,s in product(c["groups"],c["training"])}
    expected=set(product(meta["dev_seeds"],range(2),range(3)))
    for k,rec in rows.items():
        assert rec["sha"]==old[k]["sha"]==plan["files"][f"weights/{old[k]['source']}/{k}.pt"]
        assert abs(rec["mm"]-dev[k]["pred"]["mm"])<1e-4
        assert len(rec["cells"])==len(expected)==60
        assert {(r["root"],r["arm"],r["axis"]) for r in rec["cells"]}==expected
        for r in rec["cells"]:
            n=r["count"]
            assert n==(54 if r["arm"]==0 else 108)
            for a,b,m in zip(r["absolute"],r["signed"],r["amplified"],strict=True):
                assert 0<=m<=n and math.isfinite(a) and a+1.e-8>=abs(b)
            gain=.875 if k.startswith(("R12","T12")) else .75
            assert abs(r["absolute"][2]/n-gain)<1.e-5
            if gain==.75:assert abs(r["absolute"][0]-r["absolute"][1])<1.e-7
    for s in c["training"]:
        for a,b in zip(rows[f"T12_{s}"]["cells"],rows[f"R12_{s}"]["cells"],strict=True):
            assert abs(a["absolute"][1]-b["absolute"][1])<1.e-3
    save(d/"response.json",dict(table=summary(rows),source=version))


def summary(rows):
    from publish88 import table
    data=[]
    for g in ("C101","G6","T12","R12"):
        cells=sum((rows[f"{g}_{s}"]["cells"] for s in (3072,3073)),[])
        for t in (0,1):
            a=[r for r in cells if int(r["axis"]==2)==t]
            count=sum(r["count"] for r in a)
            def mean(i):return 6*sum(r["absolute"][i] for r in a)/count
            data.append([g,"Z" if t else "XY",count,f"{mean(2):.3f}",
                         f"{mean(1):.3f}" if g in ("T12","R12") else "—",
                         f"{mean(0):.3f}",sum(r["amplified"][0] for r in a)])
    return table(["组","轴","双边对","仅参考 mm","固定反馈头 mm","正常输出 mm","超过 6 mm"],data)


def validate(d,items):
    from pathlib import Path
    from history116 import prior
    path=Path("reports/v0.5.6/V056_feedback_preflight.md")
    body=path.read_text(encoding="utf8")
    assert body.count(summary(result(FIT)))==body.count(prior())==1
    save(d/"preflight.json",dict(text=dict(file=os.path.relpath(path,d),count="trim",max=30000,
        required=["CPU","盲测","下一步","G6","基线","R12","正式"],forbidden=["@@","TODO"])))
    items.append(("preflight","content",d/"preflight.json"))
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
        raise ValueError("Expected receipt <id> or release v056_response119")
