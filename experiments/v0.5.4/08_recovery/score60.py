"""Independent physical scoring and command audit for every preregistered episode."""
import csv
from itertools import combinations
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from actions60 import side, NAMES, features
from labels60 import final, read
from study60 import D,L,STEM,digest,save,NEW,METHODS
from metric59 import events
from measure57 import _tcp,xyz,sustained
from interface57 import withdrawal
from value60 import Value60
from pick51 import project
from obscheck59 import reference
from stats60 import analyze
from auditloss60 import audit

COL=("red","yellow","green")


def number(x):
    return bool(x) if isinstance(x,np.bool_) else x.item() if isinstance(x,np.generic) else x


def save_csv(path,rows):
    with path.open("x",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def scored(entry):
    name=entry["name"]
    d=D/name
    cfg,tr,z=events(d)
    j=cfg["job"]
    assert j==entry["job"]==read(L/(name[:-5]+".json"))
    assert (L/(name+".exit")).read_text().strip()=="0" and j["op"]=="eval"
    assert not j["recover"] and not j["fault"] and j["source"]=="Full" and j["sd"]==601
    assert read(d/"starts.json")==[[0,28,56]]*10
    assert digest(D/j["anchor"]/"fork.npz")==j["fork_sha"]
    assert digest(D/j["anchor"]/"state.npz")==j["state_sha"]
    assert digest("weights/v053/Full_601.pt")==read(d/"model.json")["sha"]
    assert max(read(d/"restore.json").values())<=1.e-4
    code=read(d/"code60.json")
    for key in ("loss60","online60","actions60","guard60","value60","worker60","bench60","collect60"):
        assert code[key+".py"]==digest(Path("src")/(key+".py"))
    method=j["method"]
    value=None
    if method in ("obs","intact"):
        assert digest(j["weight"])==j["value_sha"]
        value=Value60(j["weight"])
    episodes=[];pieces=[];starts={}
    for i,trace in enumerate(tr):
        arm=z["arm"][:,i]
        request=z["request"][:,i]
        commands=z["commands"][:,i]
        objects=z["objects"][:,i]
        seed=j["seeds"][i]
        starts[seed]=(j["anchor"],i,objects[20,:,:3])
        meta=dict(seed=seed,method=method,run=name,slot=i)
        sep=0
        aborts=set()
        raises=0
        for q,r in enumerate(trace):
            log=r["meta"]
            if q>=4:
                k=5*q
                projected,flags=project(commands[k-1],request[k:k+5])
                np.testing.assert_allclose(projected,commands[k:k+5],rtol=0.,atol=1.e-9)
                assert flags==r["safe"]
                sep+=sum("separation" in row for row in flags)
                np.testing.assert_allclose(r["obs"],arm[k-1],atol=1.e-6)
            guard=log["guard"]
            assert (guard is not None)==(method in ("guard","intact","obs"))
            if guard:
                if guard["aborted"]:aborts.add(guard["c"])
                raises+=int(guard["changed"])
            if method=="off":assert not (log["choices"] or log["retries"] or log["moves"])
        native=np.ones(590,dtype=bool)
        single=[]
        for c,color in enumerate(COL):
            b=objects[:,cfg["objects"].index(color+"_brick")]
            p=objects[:,cfg["objects"].index(("pink","yellow","green")[c]+"_paper")]
            native&=(np.abs(b[:,:3]-p[:,:3])<[.08,.12,.04]).all(1)&(np.linalg.norm(b[:,7:10],axis=1)<.5)
            sl=side(c)
            goalrow=next(v for v in trace[4+28*c]["meta"]["active"] if v["c"]==c)
            target="goal" in goalrow
            checks=[v for r in trace for v in r["meta"]["checks"] if v["c"]==c]
            assert [v["u"] for v in checks]==list(range(33))
            q0=next((4+28*c+v["u"] for v in checks[23:] if v["recover"] or v["label"]=="dip"),None)
            choices=[(r["q"],v) for r in trace for v in r["meta"]["choices"] if v["c"]==c]
            assert len(choices)==int(target and method!="off" and q0 is not None)
            action="-";label="-";truth="-";fixed="-";zero="-";prob=None;steps=None
            attempts=[v for r in trace for v in r["meta"]["moves"] if v["c"]==c]
            retry=[v for r in trace for v in r["meta"]["retries"] if v["c"]==c]
            begin=(4+28*c)*5
            lo=begin;pickup=115;carry=45
            found=False
            if choices:
                q,v=choices[0]
                assert q==q0 and v["feature_q"]<q and v["u"]==q-4-28*c
                assert bool(np.any(v["actor"]))==(c!=1)
                assert v["feature_q"]==(-1 if c==1 else 26+28*c)
                x=features(c,v["u"],checks[:v["u"]+1],np.array(trace[q]["obs"]),goalrow["goal"])
                np.testing.assert_allclose(x,v["x"],atol=1.e-6)
                label=v["label"]
                assert label==checks[v["u"]]["label"]
                truth=reference(arm,b,c,q,28*c)["truth"]
                action=NAMES[v["action"]]
                fixed=NAMES[v["fixed"]]
                if value:
                    recorded=value.predict(v["x"],v["actor"])
                    assert recorded["action"]==v["action"]
                    for k in ("prob","cost","utility"):
                        np.testing.assert_allclose(recorded[k],v["pred"][k],atol=1.e-7)
                    zero=NAMES[value.predict(v["x"],np.zeros(1024))["action"]]
                    prob=v["pred"]["prob"][v["action"]]
                    steps=v["pred"]["cost"][v["action"]]
                else:assert fixed==action
                assert attempts[0]["start"]==q and all(a["choice"]==v["action"] for a in attempts)
                if action=="relift":lo=q*5;pickup=25;carry=30
                if action=="regrab":
                    lo=q*5+20
                    found=retry[4]["target"] is not None
                    pickup,carry,_=retry[4]["windows"]
            assert bool(retry)==(action=="regrab")
            center=xyz(b,.02)
            held=(np.linalg.norm(center-_tcp(arm[:,sl]),axis=1)<.04)&(center[:,2]-center[19,2]>=.02)
            evidence=bool(target and (action!="regrab" or found) and
                          sustained(held[lo:lo+pickup],15) and sustained(held[lo+pickup:lo+pickup+carry],15))
            status=final(b,p,arm[:,sl])
            row=dict(**meta,color=color,target=target,action=action,label=label,truth=truth,
                     q=choices[0][0] if choices else None,aborted=c in aborts,found=found,evidence=evidence,
                     fixed=fixed,zero=zero,prob=prob,steps=steps,cost=attempts[-1]["cost"] if attempts else 0,**status)
            single.append(row)
        assert np.array_equal(native,z["success"][:,i].astype(bool).reshape(-1))
        home=bool(withdrawal(arm,cfg["home"][i],tolerance=.05)[-10:].all())
        passed=home and all(p["passed"] for p in single)
        strict=passed and all(p["evidence"] for p in single)
        tcp_gap=np.linalg.norm(_tcp(arm[:,:7])-_tcp(arm[:,7:]),axis=1)*1000
        episodes.append(dict(**meta,passed=passed,strict=strict,native=bool(native.any()),home=home,
           sep_steps=sep,aborts=len(aborts),guard_steps=raises,min_tcp_mm=float(tcp_gap.min()),
           choices=sum(p["action"]!="-" for p in single),
           **{p["color"]:p["passed"] for p in single},
           **{p["color"]+"_action":p["action"] for p in single}))
        pieces+=single
    return episodes,pieces,starts


def summarize(episodes,pieces):
    out={}
    for m in METHODS:
        ep=[e for e in episodes if e["method"]==m]
        ps=[p for p in pieces if p["method"]==m and p["action"]!="-"]
        out[m]=dict(**{k:sum(r[k] for r in ep) for k in ("passed","strict","native","home","sep_steps","aborts","choices",*COL)},
                    limits=sum(r["sep_steps"]>0 for r in ep),changed=sum(r["guard_steps"]>0 for r in ep),
                    chosen_runs=sum(r["choices"]>0 for r in ep),
                    chosen_pass=sum(r["passed"] and r["choices"]>0 for r in ep),
                    min_tcp_mm=min(r["min_tcp_mm"] for r in ep),actions=Counter(p["action"] for p in ps),
                    success=Counter(p["action"] for p in ps if p["passed"]),truth=Counter(p["truth"] for p in ps),
                    cause=Counter(p["label"] for p in ps),override=sum(p["action"]!=p["fixed"] for p in ps),
                    zero_changed=sum(p["action"]!=p["zero"] for p in ps if p["zero"]!="-"),
                    slips=Counter(p["action"] for p in ps if p["truth"]=="slip"))
    return out


def run(out):
    plan=read(L/(STEM+"_eval.json"))["jobs"]
    assert len(plan)==24
    raw=[scored(e) for e in plan]
    ep=[e for es,_,_ in raw for e in es]
    ps=[r for _,p,_ in raw for r in p]
    assert len(ep)==240 and len(ps)==720 and set(e["seed"] for e in ep)==set(NEW)
    match=[]
    for s in NEW:
        starts=[z[s] for _,_,z in raw if s in z]
        assert len(starts)==6 and len({a[:2] for a in starts})==1
        mm=max(float(np.linalg.norm(a[2]-b[2],axis=1).max()*1000) for a,b in combinations(starts,2))
        match.append(dict(seed=s,t21_mm=mm,aligned=mm<=1.))
    ids={r["seed"] for r in match if r["aligned"]}
    filtered=[e for e in ep if e["seed"] in ids]
    results=dict(primary=analyze(ep),strict=analyze(ep,"strict"),native=analyze(ep,"native"),
                 aligned=analyze(filtered) if filtered else None,n_aligned=len(ids),
                 groups=summarize(ep,ps),verified_steps=570*len(ep))
    off=[e["name"] for e in plan if e["job"]["method"]=="off"]
    detection=audit(off,include_rows=True)
    out.mkdir(exist_ok=False)
    for f,rows in (("episodes",ep),("pieces",ps),("alignment",match)):save_csv(out/(f+".csv"),rows)
    save(out/"summary.json",results)
    save(out/"off_replay.json",detection)
    print(results["primary"])
    print("aligned",len(ids),"steps",results["verified_steps"])


if __name__=="__main__":run(Path(sys.argv[1]))
