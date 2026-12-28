"""Cross-check downloaded or remote V0.4 logs. Pure Python, no model or video access."""
from pathlib import Path
import json
import math
import hashlib

HOME=Path(__file__).resolve().parent
if HOME.name=="01_foundation": HOME=HOME.parents[2]
RESULTS=HOME/"results" if (HOME/"results").is_dir() else HOME.parent
RUNS=RESULTS/"runs"
INDEX="extract04_20261226_214940"
FIT="fit04_20261226_215243"
PAIR="eval04_20261226_215651"
ADAPT="adapt04_20261226_220043"
BRIDGE="bridge04_20261226_220603"


def get(path):
    return json.loads(path.read_text(encoding="utf8"))


def trial(run,name,seed):
    stem=RUNS/run/f"{name}_{seed}"
    result=get(stem.with_suffix(".json"))
    log=[json.loads(x) for x in stem.with_suffix(".jsonl").read_text().splitlines()]
    assert 1<=len(log)==result["blocks"]<=160
    assert result["transport"]=="official_client"
    assert result["success"]==(len(log)>=3 and all(t["pass_frame"] for t in log[-3:]))
    for row in log:
        assert row["pass_frame"]==(all(row["placed"]) and row["home"])
        assert len(row["predicted"])==5 and all(len(a)==14 and all(map(math.isfinite,a)) for a in row["predicted"])
    assert all(a["next_state"]==b["observation"] for a,b in zip(log,log[1:]))
    assert any(row["observation"]!=row["next_state"] for row in log)
    if result["success"]:
        assert min(result["contact_samples"])>0 and min(result["peaks_m"])>.045
        assert max(result["speed"])<.01 and min(result["moved_m"])>.05
    assert result["n"]==sum(log[-1]["placed"])
    return result,log


def audit():
    part=RESULTS/"artifacts/v01/split.json"
    index=get(RUNS/INDEX/"index04.json")
    assert hashlib.sha256(part.read_bytes()).hexdigest()==index["split_sha256"]
    split=get(part)["partitions"]
    assert set(map(int,get(RUNS/INDEX/"events.json")))==set(split["train"]+split["val"])
    assert get(RUNS/FIT/"episodes.json")["ids"]==split["val"]
    assert not set(split["test"]).intersection(split["val"]+split["train"])
    for label in (INDEX,FIT,PAIR,ADAPT,BRIDGE):
        assert (RESULTS/f"logs/{label}.exit").read_text().strip()=="0"
    assert get(RUNS/BRIDGE/"bridge_check.json")["max_reset_difference"]<=1e-5
    for run,names,first,report in ((PAIR,("servo","intact"),200,"summary.json"),
                        (ADAPT,("adapted","reference"),300,"adaptation.json"),
                        (BRIDGE,("raw5","endpoint"),400,"refinement.json")):
        for name in names:
            rows=[]
            for seed in range(first,first+10):
                r,log=trial(run,name,seed)
                rows.append(r)
                if first==400 and seed==first:
                    actor=get(RUNS/run/(name+"_actor.json"))
                    assert len(actor)==len(log)
                    for a,b in zip(actor,log):
                        check=[-1] if name=="endpoint" else range(5)
                        for t in check:
                            assert max(abs(x-y) for x,y in zip(a["actor"][t],b["predicted"][t]))<2e-6
            summary=get(RUNS/run/report)[name]
            assert sum(row["success"] for row in rows)==summary["success"]
            assert sum(row["n"] for row in rows)==summary["placed"]
            print(name,summary["success"],"of",len(rows),"placed",summary["placed"],
                  "blocks",sum(row["blocks"] for row in rows))
    print("Verified partitions, inference reset, 60 rollouts, all transitions and sampled Actor traces.")


if __name__=="__main__": audit()
