"""Recheck the causes of missing yellow targets from hash-verified detector outputs."""
from collections import Counter
import hashlib
import json
from protocol100 import PAIR, ROOT, artifact, digest
from science_checks import accept
import science_runner as runner


def audit():
    directory=ROOT/"runs/research"/PAIR
    with runner.lock(directory/"run.lock"), runner.lock(directory/"worker.lock"):
        v=digest(directory/"plan.json")
        plan,state=runner.load(directory,v)
        assert state["status"]=="done" and runner.unchanged(directory,plan,state,v,accept)
        grouped={}
        for batch in artifact(PAIR,"verify")["records"]:
            f=runner.check_path(ROOT, "runs/"+batch["job"]+"/vision100.json")
            raw=f.read_bytes()
            assert hashlib.sha256(raw).hexdigest()==batch["source"]["vision100.json"]
            for row,track in zip(batch["rows"],json.loads(raw)["tracks"],strict=True):
                w=track["decisions"][1]
                assert w["direct"]==row["visual"][1]["direct"]
                if w["direct"]:continue
                block=w["block"]=="consensus"
                paper=w["paper"] in ("primary","consensus")
                assert bool(block and paper)==w["used"]==row["targets"][1]
                key=("recovered" if block and paper else "paper_only" if block else
                     "block_only" if paper else "both")
                grouped.setdefault(row["seed"],Counter())[key]+=1
        total=sum(grouped.values(),Counter())
        assert total==Counter(paper_only=49,block_only=9,both=21,recovered=1),total
        return {**grouped,"total":total}


if __name__=="__main__":
    print(audit())
