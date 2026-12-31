"""Optional command diagnostics on immutable scored rollout files. No simulator or model calls."""
import json
import sys
from pathlib import Path

from science_checks import digest,load


def extract(name):
    from red95 import extract as unpack
    assert name in ("v056_dev98","v056_pair99")
    work=Path("runs/research")/name
    state=load(work/"state.json")
    assert state["status"]=="done" and state["plan_sha256"]==digest(work/"plan.json")
    accepted=state["accepted"]["verify"]
    path=work/accepted["path"]/"out/result.json"
    assert accepted["hashes"]["result.json"]==digest(path)
    starts={}
    rows=[r for record in load(path)["result"]["records"] for r in unpack(record,starts)]
    files=("trace87.py","red95.py","explain99.py","sensor65.py","motion64.py")
    fields=("group","training","seed","crossing")
    times=("35","50","65","75","85")
    return dict(task=name,plan=state["plan_sha256"],source=digest(path),
                code={k:digest(Path("src")/k) for k in files},
                rows=[dict({k:r[k] for k in fields},ticks={t:r["ticks"][t] for t in times}) for r in rows])


def compare(name,work,observation,repository):
    import math
    state=load(work/"state.json")
    accepted=state["accepted"]["verify"]
    path=work/accepted["path"]/"out/result.json"
    assert accepted["hashes"]["result.json"]==observation["source"]==digest(path)
    assert observation["task"]==name and observation["plan"]==state["plan_sha256"]==digest(work/"plan.json")
    for k,h in observation["code"].items():
        src,=repository.rglob(k)
        assert digest(src)==h
    rows=[r for b in load(path)["result"]["records"] for r in b["rows"]]
    assert len(rows)==len(observation["rows"])
    for a,b in zip(rows,observation["rows"]):
        assert all(a[k]==b[k] for k in ("group","training","seed"))
        assert a["red"]["crossing"]==b["crossing"]
        assert set(a["red"]["ticks"])==set(b["ticks"])
        for t,v in b["ticks"].items():
            assert all(math.isfinite(f) for f in v.values())
            for k in ("miss","dz"):
                assert abs(v[k]-a["red"]["ticks"][t][k])<.001
    return observation["rows"]


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("keep verification enabled")
    print(json.dumps(extract(sys.argv[1]),sort_keys=True,allow_nan=False,separators=(",",":")))
