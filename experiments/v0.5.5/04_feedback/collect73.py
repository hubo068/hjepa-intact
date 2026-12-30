"""Freeze single-slot challenges, classify actual outcomes and export imitation masks.

Separate physical evidence from injected command labels. Never use a result
of either attempt as an action input. Each time index refers to the last
measured frame before a five-step action, as in dataset69.
"""
from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from baseline62 import digest, save, job
from design65 import PROJECT, TAGS, LOCK as OLD, read
from teacher73 import START, RELEASE, CLEAR, RETRY, END, conditions, instruction
from objects68 import labels, events, _center
from score51 import COLORS, _tcp
from score65 import _event, _diagnose

PAPERS=("pink", "yellow", "green")
LOG=PROJECT/"logs"
ROOT=PROJECT/"runs"
CACHE=PROJECT/"cache/v055i"
LOCK=LOG/"v055i_retry.json"
REPORT=ROOT/"v055i_retry"
DINO=PROJECT/"cache/v055c/dino65.pt"
SOURCES=("launch73.sh","probe73.py","teacher73.py","collect73.py","bench58.py",
         "controller58.py","sensor65.py","isolate65.py","design65.py","baseline62.py",
         "objects68.py","score51.py","score65.py","auditbase62.py","labels60.py",
         "retry61.py","pick51.py","moves43.py","plan50.py","sort04.py","timing58.py",
         "control44.py","control45.py","assess67.py","interface57.py","scene_isaac04.py",
         "calibrate65.py","bench57.py","fork56.py","replay58.py","measure57.py")


def protocol():
    if PROJECT!=Path("/data/hubo/H-JEPA+INTACT") or not __debug__:
        raise RuntimeError("use the main project with Python assertions enabled")
    assert digest(OLD)=="ea8df541aace18cc93da8d96d36778d8f7db90b31606cbc9f4102fead2c7f8f6"
    groups=read(OLD)["seeds"]
    assert len({s for group in groups.values() for s in group})==100
    batches=[]
    for ix,tag in enumerate(TAGS[:8]):
        seeds=groups[tag]
        assert len(seeds)==10 and (tag.startswith("train") or tag=="dev")
        spec=job(PROJECT,"v055c_"+tag,seeds,"sort")
        anchor=ROOT/spec["anchor"]
        assert read(anchor/"config.json")["job"]["seeds"]==seeds
        assert (LOG/(spec["anchor"]+".exit")).read_text().strip()=="0"
        media={f"{i}_{q:03}_{k}.jpg":digest(anchor/f"{i}_{q:03}_{k}.jpg")
               for i in range(10) for q in range(5) for k in range(3)}
        spec.update(run="v055i_retry_"+tag,tag=tag,challenge=conditions(ix),source="Geometry73",
                    split="train" if ix<7 else "dev",clearance=False,op="retry73",sd=None,
                    edge=False,plus=False,assist=False,fix=False,group="expert_only",
                    media=media)
        batches.append(spec)
    return dict(source={k:digest(PROJECT/"src"/k) for k in SOURCES},dino=digest(DINO),
                original=digest(OLD),jobs=batches,domain="isolated visual expert, injected command only",
                teach="q30..93 active hand after evidence of failure and independent continuous retry success",
                aggregate="keep all 70 train and 10 dev episodes, never include screen or blind data")


def panel(rank):
    assert rank in range(4)
    plan=read(LOCK)
    assert protocol()==plan
    return plan["jobs"][rank::4]


def finished(j):
    out=ROOT/j["run"]
    exitfile=LOG/(j["run"]+".exit")
    if not exitfile.exists() and not out.exists():
        return False
    assert exitfile.read_text().strip()=="0" and read(out/"config.json")["job"]==j
    assert all((out/f).is_file() for f in ("state.npz","actual73.npz","trace.jsonl","views65.zip"))
    return True


def diagnose(arm,block,paper,command,c,case,first,second):
    """Establish first-attempt failure and a new, independent transfer after retry."""
    a=int(c!=1)
    h=arm[:,7*a:7*a+7]
    center=_center(block)
    rel=(center-_tcp(h))*1000
    gap=np.linalg.norm(rel,axis=1)
    z=(center[:,2]-center[19,2])*1000
    closed=h[:,6]<3.2
    initial=slice(START*5, CLEAR*5)
    diagnosis=_diagnose(rel[initial],z[initial],gap[initial],h[initial,6],START*5+1)
    phase=slice(RELEASE*5,CLEAR*5)
    jaw=h[phase,6]
    issued=command[phase,7*a+6]
    proven=diagnosis["first_proof"]
    before=proven is not None and proven<=5*RELEASE
    opened=np.flatnonzero((jaw>4.) & (issued>4.))
    observed_open=(before and len(opened)>0 and diagnosis["first_separation"] is not None
                   and RELEASE*5+1+int(opened[0])<=diagnosis["first_separation"])
    gap_after=bool((gap[phase][-3:]>=40).all())
    kind="no_failure_evidence"
    if first and gap_after:
        if diagnosis["empty"]:
            kind="empty"
        elif diagnosis["slip"]:
            kind="closed_slip"
        elif observed_open:
            kind="wide_open"
    injected=case!="none"
    onset=diagnosis["first_separation"]
    # Requested weak jaw (3.06) is different from a measured opening (>4).
    # Require a recorded hold, then separation, still-closed measured jaws and
    # an actual transmitted change before attributing a slip to the challenge.
    realized=False
    if kind=="closed_slip" and case=="weak" and before and onset>RELEASE*5:
        observed=slice(RELEASE*5,onset)
        realized=bool((command[observed,7*a+6]>=3.).any()
                      and (h[observed,6]>=2.5).any() and closed[observed].all())
    if kind=="empty" and case=="high":
        lift=slice(5*(START+11),5*(START+14))
        realized=bool((_tcp(command[lift,7*a:7*a+7])[:,2]>-.185).all())
    if kind=="wide_open" and case=="open":
        realized=True
    # If an injected attempt fails in another way, preserve and report its
    # measured outcome separately. A never-perturbed control can also fail.
    held=closed & (gap<40.) & (z>=20.)
    held[:5*RETRY]=False
    action=_event(rel,held,held & (gap<25.),np.linalg.norm(center[:,:2]-paper[19,:2],axis=1)*1000.)
    return dict(requested=case,injected=injected,realized=realized,kind=kind,
                observation=diagnosis,visible_first=bool(first),visible_retry=bool(second),
                feedback_jaw_max=float(jaw.max()),independent=action)


def decisions(steps,trial):
    assert len(steps)==118
    c,case=trial
    arm=int(c!=1)
    ids,skills,goals=[],[],[]
    active=False
    for q,row in enumerate(steps):
        meta=row["meta"]
        assert row["q"]==q and meta["c"]==c and meta["case"]==case
        if q in (START,RETRY):
            active=bool(meta["ids"][arm])
        token,level=instruction(q,c,active)
        assert token.tolist()==meta["ids"] and level.tolist()==meta["skills"]
        inject=active and ((case=="high" and START+7<=q<START+18)
                           or (case in ("open","weak") and RELEASE<=q<CLEAR))
        assert meta["injected"]==inject
        if q>=START:
            ids.append(token)
            skills.append(level)
            goals.append(meta["goals"])
    return np.stack(ids),np.stack(skills),np.array(goals)


def teach_mask(row,c):
    valid=(row["kind"]!="no_failure_evidence" and row["visible_first"] and row["visible_retry"]
           and row["independent"]["event"] and row["placed"] and row["home"] and row["near"]==0)
    good=np.zeros((114,2),bool)
    if valid:
        good[CLEAR-START:END-START,int(c!=1)]=True
    return good


def process(j):
    from sensor65 import measurements,tcp
    from score65 import score
    from assess67 import native_error
    assert finished(j)
    d=ROOT/j["run"]
    cfg=read(d/"config.json")
    assert max(read(d/"restore.json").values())<=1.e-4
    with ZipFile(d/"views65.zip") as z:
        assert len(z.namelist())==114*30 and z.testzip() is None
    with np.load(d/"state.npz") as z,np.load(d/"actual73.npz") as h:
        arm,cmd,obj,hits=z["arm"],z["commands"],z["objects"],z["success"]
        assert arm.shape==cmd.shape==(590,10,14) and not z["done"].any()
        sent=h["sent"]
        np.testing.assert_array_equal(sent,cmd[20:].transpose(1,0,2).reshape(10,114,5,14))
        err=native_error(h["native"],sent,z["links"][20:,:,0])
        assert all(u<v for u,v in zip(err,(.01,.001,.00001)))
        views=h["views"]
    with np.load(ROOT/j["anchor"]/"state.npz") as z:
        for actual,k in ((arm,"arm"),(cmd,"commands"),(obj,"objects")):
            np.testing.assert_array_equal(actual[:20],z[k])
    stream=[json.loads(x) for x in (d/"trace.jsonl").read_text().splitlines()]
    assert len(stream)==1180
    poses=[v.transpose(1,0,2).reshape(10,118,5,14) for v in (arm,cmd)]
    robot,prev=measurements(*poses)
    x=dict(robot=robot[:,3:-1],prev=prev[:,3:-1],y=tcp(sent).astype(np.float32),views=views)
    rows=[]
    items=[]
    for i,seed in enumerate(j["seeds"]):
        frames=stream[i::10]
        assert all(t["i"]==i for t in frames)
        np.testing.assert_allclose([r["obs"] for r in frames[4:]],arm[19:-1:5,i],atol=1.e-6,rtol=0.)
        c,case=j["challenge"][i]
        a=int(c!=1)
        ids,skills,goals=decisions(frames,j["challenge"][i])
        names=cfg["objects"]
        block=obj[:,i,names.index(COLORS[c]+"_brick")]
        paper=obj[:,i,names.index(PAPERS[c]+"_paper")]
        row=diagnose(arm[:,i],block,paper,cmd[:,i],c,case,ids[0,a],ids[RETRY-START,a])
        measured=score(arm[:,i],obj[:,i],hits[:,i],names,cfg["home"][i],[k==c for k in range(3)])
        p=measured["pieces"][COLORS[c]]
        row.update(seed=seed,c=c,placed=p["passed"],home=measured["home"],near=measured["near"],
                   stable=p["stable"],released=p["released"],drift_mm=p["drift"],
                   closed_events=events(arm[:,i],obj[:,i],names)[COLORS[c]])
        good=teach_mask(row,c)
        assert (ids[good]>0).all()
        row.update(usable=bool(good.any()),packets=int(good.sum()))
        rows.append(row)
        lab=labels(arm[:,i],obj[:,i],names,ids)
        items.append(dict(ids=ids,skills=skills,goals=goals,teach=good,
                          **{"object_"+k:v for k,v in lab.items()}))
    x.update({k:np.stack([item[k] for item in items]) for k in items[0]})
    x["fix"]=np.ones((10,114),bool)
    assert all(np.isfinite(v).all() and v.shape[:2]==(10,114) for v in x.values())
    out=CACHE/("retry_"+j["tag"]+".npz")
    with out.open("xb") as f:
        np.savez_compressed(f,seed=j["seeds"],**x)
    origin={name:digest(d/name) for name in ("config.json","trace.jsonl","state.npz","actual73.npz","views65.zip")}
    save(out.with_suffix(".json"),dict(rows=rows,source=origin,sha=digest(out),plan=digest(LOCK),
          native_error=err,positives=x["object_lost"].sum((0,1,2)).tolist()))
    print(j["run"],"accepted",Counter(r["kind"] for r in rows if r["usable"]),flush=True)


def load(tags):
    tags=tuple(tags)
    assert tags in (tuple(TAGS[:7]),("dev",))
    data=[]
    for tag in tags:
        src=CACHE/("retry_"+tag+".npz")
        meta=read(src.with_suffix(".json"))
        assert meta["plan"]==digest(LOCK) and meta["sha"]==digest(src)
        with np.load(src) as z:
            sample={k:z[k] for k in z.files}
        assert sample["seed"].tolist()==read(OLD)["seeds"][tag]
        for idx,r in enumerate(meta["rows"]):
            assert r["seed"]==sample["seed"][idx]
            np.testing.assert_array_equal(sample["teach"][idx],teach_mask(r,r["c"]))
        data.append(sample)
    out={k:np.concatenate([s[k] for s in data]) for k in data[0]}
    for step,key in ((1,"next"),(4,"far")):
        j=np.arange(114)+step
        out[key+"_valid"]=np.broadcast_to(j<114,(len(out["seed"]),114)).copy()
        out[key+"_views"]=out["views"][:,np.minimum(j,113)]
        if step==1:
            out[key+"_robot"]=out["robot"][:,np.minimum(j,113)]
    return out


def check():
    assert read(LOCK)==protocol()
    summary={"protocol":digest(LOCK),"batches":{}}
    for spec in read(LOCK)["jobs"]:
        assert finished(spec)
        rec=read(CACHE/("retry_"+spec["tag"]+".json"))
        for k,v in rec["source"].items():
            assert digest(ROOT/spec["run"]/k)==v
        summary["batches"][spec["tag"]]=rec
    for split,tags in (("train",TAGS[:7]),("dev",["dev"])):
        records=[r for tag in tags for r in summary["batches"][tag]["rows"]]
        assert len(records)==10*len(tags)
        x=load(tags)
        def tally(rows):
            return dict(n=len(rows),observed=sum(r["kind"]!="no_failure_evidence" for r in rows),
                        realized=sum(r["realized"] for r in rows),usable=sum(r["usable"] for r in rows),
                        packets=sum(r["packets"] for r in rows))
        summary[split]=dict(tally(records),by_request={v:tally([r for r in records if r["requested"]==v])
                      for v in ("high","open","weak","none")},
                      by_observed={v:tally([r for r in records if r["kind"]==v])
                      for v in ("empty","wide_open","closed_slip","no_failure_evidence")},
                      positives=x["object_lost"].sum((0,1,2)).tolist(),
                      risk=x["object_risk"].sum((0,1,2)).tolist())
        print(split,summary[split],flush=True)
    result=REPORT/"summary.json"
    if result.exists():
        assert read(result)==summary
    else:
        save(result,summary)


def main():
    cmd=sys.argv[1]
    if cmd=="lock":
        spec=protocol()
        if LOCK.exists():
            assert read(LOCK)==spec
        else:
            CACHE.mkdir(exist_ok=True)
            REPORT.mkdir()
            save(LOCK,spec)
        print(digest(LOCK))
    elif cmd=="check":
        check()
    elif cmd=="extract":
        for j in panel(int(sys.argv[2])):
            if not (CACHE/("retry_"+j["tag"]+".json")).exists():
                process(j)
    else:
        raise ValueError(cmd)


if __name__=="__main__":
    main()
