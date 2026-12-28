"""Independent post-run V0.5.3 audit. Only the frozen simulation test panel.

Run at project root with python -B src/audit54.py. No simulator is imported.
The independent unit is the root layout, including both attempts when present.
"""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from audit53 import exact_flip, holm, load, require, settled
from score51 import COLORS, HEIGHT, RADIUS, HOLD, _tcp

LABELS = ("Full","Head","BC","Mean")
CASES = ("clean","early","late","release")
CLASSES = ("held","miss","descent","slip")
OUT = Path("runs/v053_report")
PLAN = Path("logs/v053_plan.json")
DRAWS = 20000
BOOT_SEED = 540001


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save_rows(path, records):
    fields = list(dict.fromkeys(k for r in records for k,v in r.items() if not isinstance(v,(list,dict))))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def panel(plan):
    """Check IDs and matching before opening any trial results or observations."""
    split = plan["split"]
    test = list(split["test"])
    ids = split["train"]+split["val"]+test
    require(len(ids)==len(set(ids)) and len(test)==40,"Expected 40 disjoint held-out layouts")
    jobs = []
    combinations = defaultdict(dict)
    for j in plan["jobs"]:
        if j["split"] == "demo":
            require(not set(test).intersection(j["seeds"]), "Test layout present in demonstrations")
            continue
        require(j["split"]=="test" and j["label"] in LABELS and j["A"] in (7,10),"Bad test job")
        require(j["name"].replace("_","").isalnum() and len(j["seeds"])==len(j["colors"])==len(j["cases"])==10,
                "Invalid batch name or dimensions")
        for i, (s,c,case) in enumerate(zip(j["seeds"],j["colors"],j["cases"])):
            g = j["label"]
            require(s in test and c in (0,2) and case in CASES and g not in combinations[s],
                    f"Unexpected or duplicate test cell {g} {s}")
            combinations[s][g] = (c,case,j["A"],i,tuple(j["deltas"][i]))
        jobs.append(j)
    require(len({j["name"] for j in jobs})==len(jobs)==16,"Expected 16 distinct batches")
    for s in test:
        require(set(combinations[s])==set(LABELS) and len(set(combinations[s].values()))==1,
                f"Unpaired target, case, speed, or slot on layout {s}")
    return jobs, test


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    spans = edges[1::2]-edges[::2]
    hit = np.flatnonzero(spans >= HOLD)
    return (int(spans.max()) if len(spans) else 0,
            int(edges[2*hit[0]]+HOLD) if len(hit) else None)


def measure(poses, centers, color, start, end):
    """Use the same settled Z for BOTH attempts, not the regrasp starting Z.

    The first row of measured.npy is the state AFTER step 1. The attempt
    covers one-based control steps 5*start+1 through 5*end, including the tail.
    """
    a, b = 5*start,5*end
    require(20<=a<b<=len(poses) and b-a>=25, "Malformed attempt length")
    p = np.asarray(centers[a:b],dtype=float)
    h = p[:,:,2]-np.asarray(centers[19,:,2],float)
    hand = _tcp(np.asarray(poses[a:b,7:],float))
    d = np.linalg.norm(p-hand[:,None,:],axis=2)
    valid = (h >= HEIGHT-1e-8) & (d <= RADIUS+1e-8)
    events = [longest(valid[:,k]) for k in range(3)]
    other = [COLORS[k] for k,(span,_) in enumerate(events) if span>=HOLD and color!=k]
    hit, at = events[color]
    multi = longest(valid.sum(1)>1)[0] >= HOLD
    stable = hit >= HOLD and not other and not multi
    tail = valid[-25:,color]
    last = bool(stable and tail[-1])
    strict = bool(stable and tail.all())
    proxy=("held" if tail[-1] else "miss" if not valid[:,color].any()
           else "descent" if d[-1,color]<=RADIUS+1e-8 else "slip")
    return dict(stable=stable, strict=strict, last=last, wrong=bool(other), multi=multi,proxy=proxy,
                wrong_colors="|".join(other), start_step=a+1, end_step=b,
                first_stable_step=(a+at if at else None), longest_steps=hit,
                tail_held_steps=int(tail.sum()), tail_below=int((h[-25:,color]<HEIGHT-1e-8).sum()),
                tail_far=int((d[-25:,color]>RADIUS+1e-8).sum()),
                tail_min_lift_mm=float(h[-25:,color].min()*1000),
                tail_max_dist_mm=float(d[-25:,color].max()*1000),
                last_lift_mm=float(h[-1,color]*1000),last_dist_mm=float(d[-1,color]*1000),
                peak_lift_mm=float(h[:,color].max()*1000), min_dist_mm=float(d[:,color].min()*1000))


def diagnose(seq,centers,measured,c,A,b,e):
    """Post-hoc checks at end of approach, using actual target position."""
    ix=5*(b+A)-1
    reference=centers[ix,c,:2]
    packet=seq[b+A-1]
    info=packet.get("input",{})
    def err(point):
        return float(np.linalg.norm(np.asarray(point)[:2]-reference)*1e3) if point is not None else None
    origin=packet.get("origin")
    raw=packet.get("unclipped_origin")
    distance=float(np.linalg.norm(reference-centers[19,c,:2])*1000)
    hand=_tcp(measured[ix:ix+1,7:].astype(float))[0]
    return dict(approach_base_mm=err(info.get("base")),approach_vision_mm=err(info.get("target")),
                approach_origin_mm=err(origin),approach_free_mm=err(raw),approach_tcp_mm=err(hand),
                move_mm=distance,missing_packets=sum(r.get("input") is None for r in seq[b:e]),
                safety_steps=sum(bool(flag) for r in seq[b:e] for flag in r.get("safety",[])))


def merge(meta, attempts):
    first, last = attempts[0], attempts[-1]
    retry = len(attempts)==2
    initial, final = first["strict"], last["strict"]
    r = dict(**meta, first=first["stable"], first_strict=initial, first_last=first["last"],
             first_wrong=first["wrong"], first_truth=first["truth"], first_pred=first["pred"],
             retry=retry, false_retry=retry and initial, missed_retry=not retry and not initial,
             needed_retry=retry and not initial, retry_stable=retry and last["stable"],
             retry_strict=retry and final, rescued=not initial and final,
             lost=initial and not final, abandoned_last=retry and first["last"] and not last["last"],
             net=int(final)-int(initial), final_stable=last["stable"], final_last=last["last"],
             final=final, final_wrong=last["wrong"], wrong=any(v["wrong"] for v in attempts),
             multi=any(v["multi"] for v in attempts),final_truth=last["truth"],final_pred=last["pred"],
             first_end=first["end_step"], steps=last["end_step"], attempts=len(attempts))
    return r


def inspect_job(job,base):
    root=base/"runs"/job["name"]
    flag=base/"logs"/(job["name"]+".exit")
    if flag.exists():
        require(flag.read_text().strip()=="0","Nonzero batch status")
    config=load(root/"config.json")
    for k in ("label","split","A","cases","colors","seeds","deltas","packets"):
        if k in config:
            require(config[k]==job[k],f"Config mismatch {k} in {root}")
    poses=np.load(root/"measured.npy", allow_pickle=False)
    centers=np.load(root/"centers.npy", allow_pickle=False)
    require(len(poses)==5*job["packets"]==5*(50+2*job["A"])
            and poses.shape==(len(poses),10,14) and centers.shape==(len(poses),10,3,3)
            and np.isfinite(poses).all() and np.isfinite(centers).all(),f"Missing step evidence {root}")
    slots=[[] for _ in range(10)]
    with (root/"trace.jsonl").open(encoding="utf8") as f:
        for row in map(json.loads,f):
            i=row["i"]
            require(0<=i<10 and row["q"]==len(slots[i]),"Discontinuous trace")
            slots[i].append(row)
    results=load(root/"results.json")
    require(len(results)==10, "Missing slot results")
    for i, (slot,record) in enumerate(zip(slots,results)):
        s,c,A=job["seeds"][i],job["colors"][i],job["A"]
        case=job["cases"][i]
        loc=f"{root.name} slot {i}"
        require(record["seed"]==s and record["i"]==i and record["case"]==case and record["color"]==c
                and not record.get("done",False)
                and not record.get("timed",False) and len(slot)*5==len(poses),loc+" reset or truncated")
        np.testing.assert_allclose(np.asarray([r["obs"] for r in slot[1:]]).reshape(-1,14),
                                   poses[4:-1:5,i],rtol=0,atol=1e-5,err_msg=loc)
        placed=np.asarray([[r["objects"][k+"_brick"][:7] for k in COLORS] for r in slot[1:]],float)
        x,y,z,w=np.moveaxis(placed[:,:,3:7],-1,0)
        axis=np.stack([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)],axis=2)
        np.testing.assert_allclose(placed[:,:,:3]+.020*axis,centers[4:-1:5,i],atol=1e-5,rtol=0,err_msg=loc)
        positions=placed[3]
        require(positions.shape==(3,7) and np.isfinite(positions).all(),loc+" invalid settled poses")
        meta=dict(seed=s,slot=i,color=c,label=job["label"],case=case,A=A,run=root.name)
        attempts=[]
        raw=record["attempts"]
        require(len(raw) in (1,2),loc+" unexpected attempt count")
        for ix,att in enumerate(raw):
            b,e=att["start"],att["end"]
            require(b==(4 if ix==0 else raw[0]["end"]+14) and e==b+A+16 and e<=len(slot),
                    loc+" invalid action clock")
            for u,r in enumerate(slot[b:e]):
                v=r.get("input")
                require(r["color"]==c and r["arm"]==1,loc+" target changed")
                if v is not None:
                    require(v["u"]==u and v["retry"]==ix and v["A"]==A,loc+" conditioning mismatch")
            m=measure(poses[:,i],centers[:,i],c,b,e)
            require(bool(att["ok"])==m["strict"],loc+" disagrees with independent 25-step hold check")
            require(att["pred"] in CLASSES and att["truth"]==m["proxy"],loc+" verifier label mismatch")
            require(not ix or not att["inject"],loc+" injected second attempt")
            prob=att.get("prob") or {}
            require(set(prob)==set(CLASSES) and max(prob,key=prob.get)==att["pred"]
                    and abs(sum(prob.values())-1.)<1e-5,loc+" invalid verifier output")
            details=diagnose(slot,centers[:,i],poses[:,i],c,A,b,e)
            events=sum("forced_release" in r.get("events",[]) for r in slot[b:e])
            require(events==(4 if ix==0 and case=="release" else 0),loc+" release schedule mismatch")
            attempts.append(dict(**meta,attempt=ix+1,inject=ix==0 and case!="clean",
                          released=bool(events),pred=att["pred"],truth=att["truth"],
                          **{"p_"+k:prob.get(k) for k in CLASSES},**m,**details))
        require((raw[0]["pred"]!="held")== (len(raw)==2), loc+" wrong retry gate")
        if len(raw)==2:
            require(all(r["stage"]=="back" for r in slot[raw[0]["end"]:raw[1]["start"]]),
                    loc+" invalid return clock")
        else:
            require(all(r["stage"]=="check" and "input" not in r for r in slot[raw[0]["end"]:]),
                    loc+" unexpected extra actions after stop")
        r=merge(meta,attempts)
        r.update(inject=attempts[0]["inject"], full_steps=len(poses))
        if case in ("early","late"):
            q=5 if case=="early" else 4+A-1
            move=centers[5*q,i,c,:2]-centers[5*q-1,i,c,:2]
            r.update(move_mm=float(np.linalg.norm(move)*1000),
                     motion_error_mm=float(np.linalg.norm(move-np.asarray(job["deltas"][i]))*1000))
        yield r, attempts,positions


COUNT = ("first","first_strict","first_last","first_wrong","retry","false_retry","needed_retry",
         "missed_retry","retry_stable","retry_strict","rescued","lost","abandoned_last","net",
         "final_stable","final_last","final","final_wrong","wrong","multi","inject")


def summarize(rows):
    n=len(rows)
    totals={k:sum(int(r[k]) for r in rows) for k in COUNT}
    require(totals["first_strict"]+totals["net"]==totals["final"]
            and totals["rescued"]-totals["lost"]==totals["net"]
            and totals["needed_retry"]+totals["false_retry"]==totals["retry"],"Bad outcome accounting")
    return dict(n=n,**totals,mean_steps=sum(r["steps"] for r in rows)/n if n else None,
                final_rate=totals["final"]/n if n else None,
                recovery_rate=totals["rescued"]/totals["needed_retry"] if totals["needed_retry"] else None)


def compare(left,right,index):
    a=np.asarray(left,int)
    b=np.asarray(right,int)
    require(a.shape==b.shape==(index.shape[1],),"Pair size mismatch")
    d=a-b
    ci=None if np.ptp(d)==0 else np.percentile(d[index].mean(1)*100,[2.5,97.5]).tolist()
    return dict(n=len(a),gain=int((d>0).sum()),loss=int((d<0).sum()),
                joint_win=int((a*b).sum()),joint_loss=int(((1-a)*(1-b)).sum()),
                pp=float(d.mean()*100),ci95_pp=ci,p_exact=exact_flip(d.tolist()))


def effects(table,ids,draws=DRAWS):
    index=np.random.default_rng(BOOT_SEED).integers(len(ids),size=(draws,len(ids)))
    out={}
    def vector(g,k):
        return [table[g,s][k] for s in ids]
    for g in ("Mean","BC","Head"):
        out["Full-"+g]={k:compare(vector("Full",k),vector(g,k),index)
                        for k in ("final","first","first_strict","first_last","final_last","retry")}
    corrected=holm({k:v["final"]["p_exact"] for k,v in out.items()})
    for key,val in corrected.items():
        out[key]["final"]["p_holm"]=val
    for g in LABELS:
        out[g+"-within"]={"final_vs_first_strict":compare(vector(g,"final"),vector(g,"first_strict"),index)}
    return out


def verifier(records):
    pairs=Counter((r["truth"],r["pred"]) for r in records)
    ok=sum(r["truth"]==r["pred"] for r in records)
    return dict(n=len(records),correct=ok,accuracy=ok/len(records) if records else None,
                matrix={t:{p:pairs[t,p] for p in CLASSES} for t in CLASSES})


def audit(base=Path("."),draws=DRAWS):
    base=Path(base)
    jobs,ids=panel(load(base/PLAN))
    rows,attempts=[],[]
    starts=defaultdict(list)
    inputs={}
    models=defaultdict(set)
    verifiers=set()
    for j in jobs:
        name=j["name"]
        config=load(base/"runs"/name/"config.json")
        models[j["label"]].add(config["weights"])
        verifiers.add(config["verifier"])
        inputs[name]={k:digest(base/"runs"/name/k) for k in
                      ("config.json","trace.jsonl","centers.npy","measured.npy","results.json")}
        for r,atts,xyz in inspect_job(j,base):
            starts[r["seed"]].append(xyz)
            attempts.extend(atts)
            rows.append(r)
    require(len(verifiers)==1 and all(len(x)==1 for x in models.values()),"Inconsistent frozen weights")
    table={(r["label"],r["seed"]):r for r in rows}
    require(len(rows)==len(table)==160, "Expected 160 complete paired tests")
    poses=settled(starts)
    matched={r["seed"] for r in poses if r["matched"]}
    def grouped(axis=None,value=None):
        return {g:summarize([table[g,s] for s in ids if axis is None or table[g,s][axis]==value])
                for g in LABELS}
    summary=grouped()
    by_case={k:grouped("case",k) for k in CASES}
    by_speed={k:grouped("A",k) for k in (7,10)}
    by_color={k:grouped("color",k) for k in (0,2)}
    checked={g:{ix:verifier([v for v in attempts if v["label"]==g and v["attempt"]==ix])
                 for ix in (1,2)} for g in LABELS}
    contrasted=effects(table,ids,draws)
    data=dict(tag="v053",layouts=len(ids),n=len(rows),ids=ids,summary=summary,by_case=by_case,
              weights={k:next(iter(m)) for k,m in models.items()},verifier_sha256=next(iter(verifiers)),
              by_speed=by_speed,by_color=by_color,effects=contrasted,settled=poses,n_matched=len(matched),
              verifier=checked,rows=rows,attempts=attempts,inputs=inputs,plan_sha256=digest(base/PLAN),
              protocol=dict(primary="final strict hold on last executed pick; without retry use first pick",
                horizon="5*start+1 through 5*end inclusive; post-choice padding excluded",
                first="15 consecutive steps >=20mm above step 20 and <=40mm from measured right TCP, no stable wrong colour",
                strict="stable plus entire final 25 steps held",last="stable plus final step held",
                inference="paired root bootstrap, exact two-sided signs; Holm only 3 Full contrasts on final",
                draws=draws,bootstrap_seed=BOOT_SEED))
    target=base/OUT
    target.mkdir(exist_ok=True)
    for name,d in (("scores",rows),("attempts",attempts),("settled",poses),
                   ("summary",[dict(label=g,**v) for g,v in summary.items()])):
        save_rows(target/(name+".csv"),d)
    for key,d in (("case",by_case),("speed",by_speed),("color",by_color)):
        save_rows(target/f"by_{key}.csv",[dict(label=g,**{key:k},**v)
                                          for k,group in d.items() for g,v in group.items()])
    save_rows(target/"effects.csv",[dict(contrast=k,endpoint=field,**v,ci_low=(v["ci95_pp"] or [None,None])[0],
              ci_high=(v["ci95_pp"] or [None,None])[1]) for k,part in contrasted.items() for field,v in part.items()])
    save_rows(target/"verifier.csv",[dict(label=g,attempt=ix,truth=t,n=sum(cells.values()),**cells)
              for g,m in checked.items() for ix,conf in m.items() for t,cells in conf["matrix"].items()])
    (target/"scores.json").write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False)+"\n",encoding="utf8")
    return data


if __name__=="__main__":
    scores=audit()
    print("AUDIT54", scores["layouts"], scores["n_matched"], scores["n"])
    for label,m in scores["summary"].items():
        print(label,m)
    for k,contrast in scores["effects"].items():
        if "final" in contrast:
            print(k,contrast["final"])
