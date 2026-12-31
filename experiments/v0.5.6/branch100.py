"""Replay identical physics and history before switching a single actor at the observation boundary."""
import sys
from protocol100 import (ROOT,FORK,OLDDEV,OLD,DEV_ANCHOR,artifact,contract,config,
    bounded,run_many,inputs,execute_schedule,digest)
import runtime100
from schedule68 import sort,checkpt
from fork100 import split

NAMES=("C101","Full")


def spec(n,s):
    k=f"{n}_{s}"
    return dict(policy=n,training=s,key=k,dir=OLD,use="one",weights=artifact(OLD,"fit")[k]["sha"])


def control(n,s):
    return f"{OLDDEV if s==3072 else FORK}_{n}_{s}_0"


def jobs():
    out=[]
    for s in (3072,3073):
        for n in NAMES:
            a=spec(n,s)
            b=spec(NAMES[1-NAMES.index(n)],s)
            if s==3073:
                j=sort(DEV_ANCHOR,control(n,s),n,s,a["weights"],a["key"],OLD,"0")
                out.append(dict(j,use="one"))
            for q in ((21,32,60) if s==3072 else (60,)):
                tag=f"{n}to{b['policy']}q{q}"
                j=sort(DEV_ANCHOR,f"{FORK}_{tag}_{s}_0",tag,s,b["weights"],b["key"],OLD,"0")
                out.append(dict(j,use="one",prefix=a,suffix=b,switch_q=q,control=control(n,s)))
    assert len({j["run"] for j in out})==len(out)==10
    return out


def design():
    tasks=jobs()
    files=inputs([DEV_ANCHOR])+[runtime100.DEV,"src/launch100.sh","src/probe100.py","src/test_fork100.py"]
    for n in NAMES:
        files.extend(f"runs/{control(n,3072)}/{f}" for f in ("config.json","state.npz","deployed.npz"))
        for s in (3072,3073):
            files.append(f"weights/{OLD}/{n}_{s}.pt")
    return contract(FORK,files,dict(unit={},pilot={},fit={},evaluate=dict(episodes=100,
        gpu_seconds=config()["allocation"][FORK]),verify={}),"Separate prefix history from current action errors",
        criterion="All 100 new trajectories and both original 10-root controls. Report exact only for equal observable prefixes; separate mismatches, no exclusions from full counts.",
        hypothesis="Both approach history and the current controller may change green pickup, yellow assignment and red retention. Compare within each prefix first, then across prefixes at a fixed suffix.",
        jobs=tasks,controls=[control(n,3072) for n in NAMES],cuts=[21,32,60],
        control="Unchanged original detector and authority, two genuine actors, independent full rollout from common roots.")


def execute(stage,plan):
    tasks=plan["campaign"]["jobs"]
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_fork100","test_measure96","test_audit93"]],False)
        return dict(unit=True)
    if stage=="pilot":
        return runtime100.verify(tasks)
    if stage=="fit":
        keys={}
        for j in tasks:
            for a in split(j)[1:]:
                if a:
                    keys[a["key"]]=digest(checkpt(a))
                    assert keys[a["key"]]==a["weights"]
        assert len(keys)==4
        return dict(updates=0,weights=keys)
    from fork100 import replay
    return execute_schedule(FORK,stage,tasks,"launch100.sh",replay)
