"""Descriptive review of all three assignments. CPU read of accepted simulation artifacts only."""
from pathlib import Path
import json
from science_checks import digest,load

RUN="v056_pair99"
COLORS=("red","yellow","green")


def accepted(work):
    s=load(work/"state.json")
    assert s["status"]=="done" and s["plan_sha256"]==digest(work/"plan.json")
    ref=s["accepted"]["verify"]
    path=work/ref["path"]/"out/result.json"
    assert digest(path)==ref["hashes"]["result.json"]
    return path


def extract():
    from trace87 import inspect
    path=accepted(Path("runs/research")/RUN)
    starts={}
    rows=[]
    for b in load(path)["result"]["records"]:
        info=inspect(Path("runs")/b["job"],b,starts)
        assert not any(info["first"].values())
        rows.extend(info["rows"])
    return dict(task=RUN,source=digest(path),rows=rows,script=digest(__file__),
                inspect=digest(Path("src/trace87.py")))


def check(work,observations):
    import math
    path=accepted(work)
    assert observations["task"]==RUN and observations["script"]==digest(__file__)
    assert observations["source"]==digest(path) and observations["inspect"]==digest(Path(__file__).with_name("trace87.py"))
    key=lambda r:(r["group"],r["training"],r["seed"])
    obs=observations["rows"]
    index={(key(r),r["color"]):r for r in obs}
    assert len(index)==len(obs)==840
    for b in load(path)["result"]["records"]:
        for row in b["rows"]:
            for c,color in enumerate(COLORS):
                p=row["pieces"][color]
                r=index[key(row),color]
                assert all(r[k]==p[k] for k in ("empty","passed","event","target"))
                if c==0:
                    assert r["crossing"]==row["red"]["crossing"]
                if r["target"] and r["crossing"] is not None:
                    assert 0<r["delay"]<=270
                    for k in ("initial","stale","offset","guard","track","miss","vertical"):
                        assert math.isfinite(r[k])
                        if c==0:
                            assert abs(r[k]-row["red"][k])<.001
    return obs


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("keep verification enabled")
    print(json.dumps(extract(),sort_keys=True,allow_nan=False,separators=(",",":")))
