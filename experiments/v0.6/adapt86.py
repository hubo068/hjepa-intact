"""Bounded hjepa86 fit and independent CPU checkpoint replay."""
import json,os,subprocess,sys
from protocol81 import campaign,ROOT,load,digest,run_many
from hjepa86 import design86

ID="v06_hjepa86"
OUT=ROOT/"runs"/ID
FILE=OUT/"summary86.json"


def design():
    spec=json.loads(json.dumps(design86()))
    files=spec.pop("inputs")
    files=[str(__import__("pathlib").Path(p).relative_to(ROOT)) if p.startswith("/") else p for p in files]
    return campaign(ID,files,dict(unit={},pilot={},fit={"updates":spec["updates"]},evaluate={},verify={}),
      "Retrospective hierarchical action conditioned prediction of red skill outcomes",hypothesis="H-JEPA improves ranking of real recorded continuations over reactive and shuffled predictions",criterion="Red event plus placement, paired within 10 archived held roots. Holm tests. No online planner claim.",study=spec)


def execute(stage,plan):
    spec=plan["campaign"]["study"]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="2")
    if stage=="unit":
        subprocess.run([sys.executable,"-B","-m","unittest","test_hjepa86"],env=env,check=True)
        return dict(tests=True)
    if stage=="pilot":
        assert spec["updates"]>0 and not OUT.exists()
        return dict(prior="v055i",updates=spec["updates"],source_count=len(plan["inputs"]))
    if stage=="evaluate":
        return dict(sha256=digest(FILE),summary=str(FILE.relative_to(ROOT)))
    if stage=="fit" or stage=="verify":
        cmd=[sys.executable,"-B","-u","src/hjepa86.py","--out",str(OUT.relative_to(ROOT))]
        if stage=="verify":
            pre=digest(FILE)
            cmd.append("--verify")
        subprocess.run(cmd,env=env,check=True)
        if stage=="verify": assert digest(FILE)==pre
        assert load(FILE)
        return dict(sha256=digest(FILE),summary=str(FILE.relative_to(ROOT)),verified=stage=="verify")
    raise ValueError(stage)
