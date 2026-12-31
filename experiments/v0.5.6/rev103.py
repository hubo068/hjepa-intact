"""CPU-only correction of the two exchanged labels and dependent projection diagnostic."""
import sys
from protocol100 import p, FIT, FORK, artifact, previous, receipts, config, run_many
import shadowfix103
from science_checks import load

ID="v056_repair103"


def design():
    files=receipts(FIT,"pilot","verify")+receipts(FORK,"verify")+["src/rev103.py","src/test_shadow100.py"]
    for b in artifact(FIT,"pilot")["shadow"]["batches"]:
        files.extend("runs/"+b["job"]+"/"+k for k in b["source"])
        files.append(f'weights/v056_fit97/{b["history"]}_{b["seed"]}.pt')
    plan=previous(ID,files,dict(unit={},pilot={},fit={},evaluate={},verify={}),
        "CPU diagnostic repair only. Frozen simulation, training and old release kept intact.",
        budget_policy=config(),hypothesis="Swapped diagnostic arguments change displayed reference and projection, not issued actions",
        criterion="Recompute both policies on the original histories. Require equality of all unaffected values and exact role swap for raw and reference. No physics or training.")
    for t in plan["tasks"]:
        t["script"]="src/rev103.py"
    return plan


def execute(stage,plan):
    source=artifact(FIT,"pilot")["shadow"]
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","shadowfix103","test_shadow100"]],False)
        return dict(ok=True)
    if stage=="pilot":
        return dict(unchanged=len(source["batches"]))
    if stage=="fit":
        return dict(updates=0)
    if stage=="evaluate":
        return shadowfix103.rebuild(source)
    from pathlib import Path
    value=load(Path("runs/research")/ID/"attempts/evaluate/1/out/result.json")["result"]
    shadowfix103.compare(source,value)
    return value


if __name__=="__main__":
    p.STUDIES[ID]="rev103"
    p.main(sys.argv[1:])
