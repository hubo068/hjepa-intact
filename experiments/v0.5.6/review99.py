"""Validate the authenticated supplement II records independently on the reporting host."""
from datetime import datetime
from pathlib import Path
import hashlib
import json
import os
import sys
import time
from zipfile import ZipFile
from itertools import product
from science_delivery import digest,load,info_for_gate,save
from dump81 import paths
from export99 import configure,BRANCHES as ALL
from review88 import result,BASE,RUNS
from original90 import COMMIT

configure()
REPLAY,FIT,DEV,ROOTS,PAIR=ALL
PRIOR="v056_pair93"
OLD="v056_fit92"


def verify(d,name,items):
    work = RUNS / "research" / name
    with ZipFile(BASE/(name+".zip")) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert sorted(archive.namelist()) == sorted(list(manifest)+["manifest.json"])
        assert set(manifest)=={f.relative_to(BASE).as_posix() for f in paths(BASE,name)}
        for key, h in manifest.items():
            assert (BASE/key).resolve().is_relative_to(BASE.resolve())
            assert digest(BASE/key) == h == hashlib.sha256(archive.read(key)).hexdigest()
    p = work / "plan.json"
    frozen = load(p)
    plan = frozen["plan"]
    c = plan["campaign"]
    state = load(work / "state.json")
    version = digest(p)
    assert c["blind_access"] is False and plan["run_id"] == name == state["run_id"]
    assert state["status"] == "done" and version == state["plan_sha256"]
    assert digest(work/"events.json") == state["events_sha256"]
    assert not any(state["remaining"].values())
    assert len(state["attempts"]) == len(plan["tasks"]) == len(state["accepted"])
    out = {}
    for node in plan["tasks"]:
        k = node["id"]
        ref = state["accepted"][k]
        file = work / ref["path"] / "out/result.json"
        assert file.resolve().is_relative_to(work.resolve()) and digest(file) == ref["hashes"]["result.json"]
        r = load(file)
        assert r["stage"] == k and r["plan"] == version
        out[k] = r["result"]
    def rel(file):
        return os.path.relpath(file, d)
    config = d / (name+"_ops.json")
    save(config, dict(progress=dict(events=rel(work/"events.json"), run_id=name,
         expected_version=version, expected_total=len(out), max_age_s=86400, max_idle_s=1800, require_done=True)))
    items.append((name+"_run", "ops", config))
    result=out["verify"]
    assert c["author_revision"]==COMMIT
    assert c["prior_sha"]==digest(RUNS/"research"/PRIOR/"plan.json")
    if name==REPLAY:
        assert result==out["evaluate"] and out["fit"]["updates"]==0
        assert len(result["models"])==14 and len(set(result["roots"]))==10
        for k,m in result["models"].items():
            assert len(m["steps"])==5 and all(len(t["teacher"])==10 for t in m["steps"].values())
    else:
        from attest99 import audit
        audit(d,name,c,out,p,version,items)
        if name in (DEV,PAIR):
            from explain99 import compare
            compare(name,work,load(BASE/(name+".explain.json")),Path("experiments"))
            if name==PAIR:
                from carry99 import check
                check(work,load(BASE/(name+".carry.json")))
    return version,load(work/"events.json")[-1]["at"]


def publication(d,items):
    from publish99 import validate
    validate(d,items)


def run(branches, release=False):
    if not __debug__ or not branches or not set(branches)<=set(ALL):
        raise ValueError("use reviewed branch ids under normal Python")
    d = BASE / ("check_"+str(time.time_ns()))
    d.mkdir()
    items, versions, completed = [], {}, []
    for branch in branches:
        v, end = verify(d, branch, items)
        versions[branch] = v
        completed.append(datetime.fromisoformat(end).timestamp())
    if release:
        assert branches == ALL
        publication(d, items)
    ahead = max(completed)-time.time()
    if 0 < ahead <= 60:
        time.sleep(ahead+.2)
    receipts = info_for_gate(d, items)
    save(d/"source.json", dict(versions=versions, checks=receipts))
    print(d.name, receipts)


if __name__=="__main__":
    action,name=sys.argv[1:]
    if action=="receipt":
        run([name])
    elif action=="release" and name==PAIR:
        run(ALL,True)
    else:
        raise ValueError("Expected receipt <id> or release v056_pair99")
