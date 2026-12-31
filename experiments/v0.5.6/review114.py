"""Offline acceptance of authenticated V0.5.6 sixth-round numerical receipts."""
from datetime import datetime
import hashlib
import json
import os
import sys
import time
from zipfile import ZipFile

from science_delivery import digest, load, info_for_gate, save
from dump81 import paths
from export114 import configure, BRANCHES as ALL
from review88 import result, BASE, RUNS
from original90 import COMMIT

configure()
FIT, DEV, ROOTS, PAIR, SHADOW = ALL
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
        assert node["attempts"] == 1 and node["script"] == ("src/diagnose115.py" if name==SHADOW else "src/protocol112.py")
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
    if name==SHADOW:
        from shadowcheck115 import audit_shadow
        audit_shadow(c, out, plan, load(p)['files'])
    else:
        from check114 import audit
        audit(d, name, c, out, p, version, items)
    return version, load(work / "events.json")[-1]["at"]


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
        from publish114 import validate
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
    elif action == "release" and name == PAIR:
        run(ALL, True)
    else:
        raise ValueError("Expected receipt <id> or release v056_pair114")
