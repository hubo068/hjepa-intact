"""Preregister the feedback staircase and the five held-out ten-slot panels."""
import sys,os,random
from pathlib import Path
from protocol72 import ROOT,contract,node,run_many,load,digest
from baseline62 import job,save
from schedule68 import sort,finished

ID="v055i_pilot"
OUT=ROOT/"runs"/ID
PILOT=["Prior50","Hand50","Hand25","Hand0"]
FRESH=random.Random(720512).sample(range(88000000,95000000),50)
ANCHORS=["v055i_seed%d_capture"%i for i in range(5)]
SRC="""test_feedback72.py pilot72.py policy72.py fit72.py probe72.py launch72.sh audit66.py closed65.py
probe68.py schedule68.py deploy68.py sensor65.py score65.py baseline62.py assess67.py
pick51.py train69.py dataset69.py control68.py dynamics69.py net65.py intact.py design65.py
fit65.py pilot68.py bench58.py evidence66.py isaac_evidence.py stats68.py pairs65.py""".split()


def inputs():
    p=["src/"+x for x in SRC]+["cache/v055c/dino65.pt","logs/v055g_fit.json"]
    p+=[str(f.relative_to(ROOT)) for f in (ROOT/"cache/v055f").glob("*.json")]
    return sorted(p)


def design():
    return contract(ID,"Command vs measured TCP at half reference, then 25% and none. Development only.",
        inputs(),[node("unit",[]),node("fit",["unit"],updates=3600),
            node("evaluate",["fit"],episodes=40,captures=50),node("verify",["evaluate"])],
        seed=720,steps=900,batch=192,dev=load(ROOT/"logs/v055c_design.json")["seeds"]["dev"],
        models=[[k,k,"Split",720] for k in PILOT],fresh=FRESH,primary="bridge",
        choice="lowest measured coefficient within one bridge of Hand50 and no extra near episodes",
        main="50 new sealed roots, 721..725, BC I00 Latent Inv Blind Fwd Split, common feedback",
        policy_inputs=["robot","prev","views","ids","skills","goals"],recovery=False)


def prepare(label,items):
    d=ROOT/"runs"/label
    d.mkdir()
    (ROOT/"weights"/label).mkdir()
    save(d/"models.json",items)
    return digest(d/"models.json")


def fit(label):
    run_many([[sys.executable,"-B","-u","src/fit72.py",label,str(r)] for r in range(4)])
    return fits(label)


def fits(label):
    d=ROOT/"runs"/label
    records={}
    seen={}
    for key,v,m,s in load(d/"models.json"):
        item=load(d/(key+".json"))
        assert item["spec"]==[v,m,s] and digest(ROOT/"weights"/label/(key+".pt"))==item["sha"]
        assert item["log"][-1]["step"]==900
        pair=(item["init"],item["draw"])
        assert seen.setdefault(s,pair)==pair
        records[key]=item
    return records


def launch(label,jobs):
    d=ROOT/"runs"/label
    save(d/"schedule.json",jobs)
    run_many([["bash","src/launch72.sh",str(i),label] for i in range(4)])
    assert load(d/"schedule.json")==jobs and all(finished(j) for j in jobs)
    return dict(finished=len(jobs),schedule=digest(d/"schedule.json"))


def schedule():
    rows=[]
    for key,f in fits(ID).items():
        v,m,s=f["spec"]
        j=sort("v055c_dev_capture",ID+"_"+key,key,s,f["sha"],key,ID,"dev")
        rows.append(dict(j,method=m,variant=v))
    for i,anchor in enumerate(ANCHORS):
        rows.append(dict(job(ROOT,"",FRESH[i*10:i*10+10],"capture"),run=anchor))
    return rows


def check(j):
    import numpy as np
    from audit66 import evaluate
    from assess67 import native_error
    d=ROOT/"runs"/j["run"]
    rec=evaluate(j)
    with np.load(d/"state.npz") as b,np.load(d/"deployed.npz") as f,np.load(d/"decisions.npz") as g:
        np.testing.assert_allclose(g["correction"]+f["affine"],f["raw"],atol=1.e-6,rtol=0)
        a=native_error(f["native"],f["sent"],b["links"][20:,:,0])
        assert np.all(a<np.array([.01,.001,.00001]))
        assert np.all((g["index"]-1)//54==(f["ids"]-1)//54)
        if "switch" not in j:np.testing.assert_array_equal(g["index"],f["ids"])
        rec["changed_phase"]=int((g["index"]!=f["ids"]).sum())
        rec["changed_skill"]=int((g["unit"]!=f["skills"]).sum())
        rec["native_error"]=np.asarray(a).tolist()
        rec["source"]["decisions.npz"]=digest(d/"decisions.npz")
    return rec


def execute(stage,p):
    c=p["campaign"]
    if stage=="unit":
        run_many([[sys.executable,"-B","-m","unittest","test_feedback72"]],False)
        earlier=load(ROOT/"logs/v055f_selection.json")["planned"]
        assert len(set(FRESH))==50 and not set(FRESH)&set(sum(earlier,[]))
        return dict(models=prepare(ID,c["models"]))
    if stage=="fit":return fit(ID)
    if stage=="evaluate":return launch(ID,schedule())
    assert stage=="verify" and load(OUT/"schedule.json")==schedule()
    scores={}
    for j in schedule()[:4]:
        assert j["seeds"]==c["dev"]
        r=check(j)
        save(OUT/(j["run"]+".json"),r)
        scores[j["policy"]]={k:sum(bool(a[k]) for a in r["rows"]) for k in ("native","bridge","event","near")}
    b=scores["Hand50"]
    choice=next(k for k in ["Hand0","Hand25","Hand50"] if scores[k]["bridge"]>=b["bridge"]-1
                and scores[k]["near"]<=b["near"])
    result=dict(scores=scores,choice=choice,fit=fits(ID))
    save(OUT/"summary.json",result)
    print(scores,choice)
    return result
