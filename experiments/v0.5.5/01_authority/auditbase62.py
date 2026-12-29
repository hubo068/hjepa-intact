"""Read frozen A runs and export replay-checked [slot, packet, step, channel] arrays.

Only primary and strict use the final stable placement/withdrawal checks. Native
is the official hit at any point. There are no command labels from hidden state.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from baseline62 import digest, protocol, save, SEEDS

EPS = 1.e-6
COLORS = ("red","yellow","green")
PAPERS = ("pink","yellow","green")
AXES = ("x","y","z","roll","pitch","yaw","jaw")
DIMS = tuple(side+"_"+k for side in ("left","right") for k in AXES)
REASONS = {"edge":1,"wrist":2,"height":4,"assist":8,"guard":16,"safety":32}
FLAGS = {"xyz":1,"angle":2,"jaw":4,"boundary":8,"separation":16}
SEGMENTS = ["approach"]*7+["descend"]*3+["align"]+["close"]*2+["squeeze"]+["lift"]*4+["check"]*5


def require(ok,*context):
    if not ok:
        raise ValueError(" ".join(map(str,context)))


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def packets(x):
    """Chronological T,N,... to N,Q,H,... without interleaving slots."""
    return np.swapaxes(x,0,1).reshape(x.shape[1],len(x)//5,5,*x.shape[2:])


def changed(a,b):
    return np.abs(a-b)>EPS


def score(arm,obj,success,names,home,target):
    from measure57 import xyz,sustained
    from score51 import _tcp
    from interface57 import withdrawal
    from labels60 import final
    pieces={}
    native=np.ones(590,bool)
    for c,name in enumerate(COLORS):
        block=obj[:,names.index(name+"_brick")]
        paper=obj[:,names.index(PAPERS[c]+"_paper")]
        hand=arm[:,0:7] if c==1 else arm[:,7:]
        native &= np.all(np.abs(block[:,:3]-paper[:,:3]) < [.08,.12,.04],1)
        native &= np.linalg.norm(block[:,7:10],axis=1)<.5
        p=final(block,paper,hand)
        tip=_tcp(hand)
        center=xyz(block,.020)
        held=(np.linalg.norm(center-tip,axis=1)<.04)&(center[:,2]-center[19,2]>=.020)
        start=5*(4+28*c)
        p.update(target=target[c],pickup=bool(sustained(held[start:start+115],15)),
                 transport=bool(sustained(held[start+115:start+160],15)))
        p["evidence"]=p["target"] and p["pickup"] and p["transport"]
        pieces[name]=p
    np.testing.assert_array_equal(success.reshape(-1).astype(bool),native)
    home_ok=bool(withdrawal(arm,home,tolerance=.05)[-10:].all())
    count=sum(p["passed"] for p in pieces.values())
    passed=home_ok and count==3
    gap=np.linalg.norm(_tcp(arm[:,:7])-_tcp(arm[:,7:]),axis=1)*1000.
    return dict(passed=passed,strict=passed and all(p["evidence"] for p in pieces.values()),
                native=bool(native.any()),home=home_ok,count=count,pieces=pieces,
                min_mm=float(gap.min()),min_step=int(gap.argmin())+1,near=int((gap<105.).sum()))


def trace62(folder,io,config,project,decode,prefix_start=None):
    """Validate and annotate Actor outputs, retaining the full two-arm signal."""
    n=len(config["job"]["seeds"])
    shape=(n,118,5,14)
    a={k:packets(io[src]) for k,src in (
        ("rule_modified","request"),("safety_projected","commands"),("command_sent","command_sent"),
        ("state_measured","arm"),("native_action","native_action"))}
    for k,x in a.items():
        require(x.shape[:3]==shape[:3] and (k=="native_action" or x.shape==shape)
                and np.isfinite(x).all(),folder,k,x.shape)
    for name in ("actor_raw","actor_decoded"):
        a[name]=np.full(shape,np.nan)
    a["actor_valid"]=np.zeros(shape,bool)
    a["override_reason"]=np.zeros(shape,np.uint8)
    a["safety_flags"]=np.zeros(shape[:3],np.uint8)
    a["safety_valid"]=np.ones(shape[:3],bool)
    a["safety_valid"][:,:4]=False
    a["stage"]=np.full((n,118,2),"idle",dtype="U16")
    a["stage"][:,:4]="warmup"
    a["color"]=np.full((n,118,2),-1,np.int8)
    a["observation"]=np.full((n,118,14),np.nan)
    a["shadow_alarm"]=np.zeros((n,118),bool)
    a["guard_changed"]=np.zeros((n,118),bool)
    target=np.zeros((n,3),bool)
    valid=a["actor_valid"]
    reason=a["override_reason"]
    seen=set()
    np.testing.assert_array_equal(a["safety_projected"],a["command_sent"])
    with (folder/"trace.jsonl").open(encoding="utf8") as stream:
        for v in map(json.loads,stream):
            i,q,row=v["i"],v["q"],v["meta"]
            require(0<=i<n and 0<=q<118 and (i,q) not in seen,"clock",i,q)
            seen.add((i,q))
            require(not(row["moves"] or row["choices"] or row["retries"]) and
                    "challenge" not in row and all(not r["trigger"] for r in row["checks"]),
                    "Unexpected intervention",i,q)
            a["shadow_alarm"][i,q]=row["shadow_alarm"] is not None
            a["guard_changed"][i,q]=row["guard"]["changed"]
            # bench58 replays q=0 from the original capture, not the new reset.
            expected=io["arm"][q*5-1,i] if q else (
                config["start"][i] if prefix_start is None else prefix_start[i])
            np.testing.assert_allclose(v["obs"],expected,atol=1.e-6,rtol=0.)
            a["observation"][i,q]=v["obs"]
            req=a["rule_modified"][i,q]
            if q>=4:
                sent,flags=project(a["command_sent"][i,q-1,-1],req)
                np.testing.assert_allclose(sent,a["safety_projected"][i,q],atol=1.e-9,rtol=0.)
                require(v["safe"]==flags,"safety flags",i,q)
                # Flags identify the control step only, never a specific arm.
                a["safety_flags"][i,q]=[sum(FLAGS[k] for k in set(step)) for step in flags]
            else:
                require(not v["safe"],"prefix projector",i,q)
            for r in row["active"]:
                c,u=r["c"],r["u"]
                require(c in range(3) and q==4+28*c+u,"invalid task clock",i,q)
                if u<0:
                    continue
                side=int(c!=1)
                a["stage"][i,q,side]=r["stage"]
                a["color"][i,q,side]=c
                if not u:
                    target[i,c]="goal" in r
                available=bool(side and u<23 and target[i,c])
                require(("normalized" in r)==available,"Actor coverage",i,q,c)
                if not available:
                    continue
                require(r["stage"]==SEGMENTS[u] and r["use_intact"],"stage",i,q,r["stage"])
                channels=(i,q,slice(None),slice(7,14))
                valid[channels]=True
                raw=np.array(r["normalized"],float)
                decoded=np.array(r["raw"],float)
                require(raw.shape==decoded.shape==(5,7) and np.isfinite([raw,decoded]).all(),"raw",i,q)
                # worker59 uses measured TCP and a 15 mm unit from u=18.
                np.testing.assert_allclose(decode(raw,r),decoded,atol=1.e-7,rtol=0.)
                a["actor_raw"][channels]=raw
                a["actor_decoded"][channels]=decoded
                before=decoded
                for key,after in (("edge",r["after_edge"]),("wrist",r["wrist_replay"]),
                                  ("height",r["after_stabilize"]),("assist",r["after_assist"]),
                                  ("guard",req[:,7:])):
                    after=np.asarray(after,float)
                    require(after.shape==(5,7) and np.isfinite(after).all(),key,i,q)
                    edited=changed(after,before)
                    reason[channels] |= edited.astype(np.uint8)*REASONS[key]
                    if key=="guard" and edited.any():
                        require(row["guard"]["changed"],"unexplained guard",i,q)
                    before=after
    require(len(seen)==n*118,"incomplete logs")
    require(int(valid.sum())==int(target[:,[0,2]].sum())*23*5*7,"actor denominator")
    a["target_valid"]=target
    a["override_mask"]=valid & changed(a["actor_decoded"],a["rule_modified"])
    a["safety_mask"]=a["safety_valid"][...,None] & changed(a["rule_modified"],a["safety_projected"])
    reason |= a["safety_mask"].astype(np.uint8)*REASONS["safety"]
    a["net_mask"]=valid & changed(a["actor_decoded"],a["command_sent"])
    a["step"]=np.arange(1,591).reshape(118,5)
    a["seed"]=np.asarray(config["job"]["seeds"])
    return a


def decode62(raw,r):
    from space53 import SCALE,decode
    z=raw.copy()
    if r["u"]>=18:
        z[:,:3]*=.015/SCALE
    return decode(z,r["origin"])


def process(root,base,plan):
    from pick51 import project
    folder=root/"runs"/(base+"_sort")
    cfg=read(folder/"config.json")
    j=cfg["job"]
    require(j==read(root/"logs"/(folder.name+".json")) and j["group"]=="A" and
            j["source"]=="Full" and j["sd"]==601 and not j["fault"] and not j["recover"]
            and j["time"]=="base" and j["packets"]==118 and abs(cfg["dt"]-1/30)<1.e-7,
            "baseline configuration",base)
    require(read(folder/"model.json")["sha"]==plan["weights"],"weight change")
    require(max(read(folder/"restore.json").values())<=1.e-4,"prefix restore")
    prior=folder.parent/j["anchor"]
    for name in (folder.name,prior.name):
        require((root/"logs"/(name+".exit")).read_text().strip()=="0","job",name)
    for key,name in (("tx_sha","tx62.npz"),("state_sha","state.npz"),("fork_sha","fork.npz")):
        require(j[key]==digest(prior/name),"prefix hash",name)
    with np.load(folder/"state.npz",allow_pickle=False) as z, np.load(folder/"tx62.npz",allow_pickle=False) as tx:
        io={k:z[k] for k in ("arm","objects","request","commands","success","done")}
        io.update({k:tx[k] for k in ("command_sent","native_action")})
    require(not io["done"].any() and np.isfinite(io["objects"]).all(),"incomplete run",base)
    prefix=read(prior/"config.json")
    require(prefix["job"]["seeds"]==j["seeds"] and prefix["job"]["packets"]==4,"prefix seeds")
    a=trace62(folder,io,cfg,project,decode62,prefix["start"])
    trials=[]
    for i,s in enumerate(j["seeds"]):
        result=score(io["arm"][:,i],io["objects"][:,i],io["success"][:,i],cfg["objects"],
                     cfg["home"][i],a["target_valid"][i].tolist())
        trials.append(dict(batch=base,slot=i,seed=s,**result))
    return a,trials,{name:digest(folder/name) for name in
                     ("config.json","model.json","trace.jsonl","state.npz","tx62.npz")}


def edits(a,scope):
    """Rates are relative to actual Actor output or full projector exposure, separately."""
    def tally(mask):
        return dict(dimensions=int(mask.sum()), steps=int(mask.any(-1).sum()),
                    packets=int(mask.any((-1,-2)).sum()))
    v=a["actor_valid"] & scope[...,None]
    task=a["override_mask"] & v
    limit=a["safety_mask"] & v
    net=a["net_mask"] & v
    def counts(mask,den):
        n,d=tally(mask),tally(den)
        return dict(**n,rates={k:n[k]/d[k] if d[k] else None for k in n})
    by_axis={}
    for i,k in enumerate(DIMS):
        n=int(v[...,i].sum())
        by_axis[k]=dict(outputs=n,task=int(task[...,i].sum()),safety=int(limit[...,i].sum()),
                        net=int(net[...,i].sum()),task_rate=float(task[...,i].sum()/n) if n else None)
    return dict(outputs=tally(v),task=counts(task,v),safety=counts(limit,v),net=counts(net,v),
                reasons={k:tally(v & ((a["override_reason"]&bit)!=0)) for k,bit in REASONS.items()},
                by_axis=by_axis)


def summarize(a,trials):
    all_steps=np.ones(a["safety_valid"].shape,bool)
    stages=a["stage"][:,:,1,None]
    def projection(scope):
        valid=a["safety_valid"] & scope
        mask=a["safety_mask"] & valid[...,None]
        return dict(steps=int(valid.sum()),edited_steps=int(mask.any(-1).sum()),
                    dimensions=int(valid.sum())*14,edited_dimensions=int(mask.sum()),
                    by_axis={k:int(mask[...,i].sum()) for i,k in enumerate(DIMS)},
                    flags={k:int((valid & ((a["safety_flags"]&bit)!=0)).sum()) for k,bit in FLAGS.items()})
    fifth=np.arange(5)==4
    return dict(layouts=len(trials),passed=sum(t["passed"] for t in trials),
                strict=sum(t["strict"] for t in trials),native=sum(t["native"] for t in trials),
                home=sum(t["home"] for t in trials),near_layouts=sum(t["near"]>0 for t in trials),
                near_steps=sum(t["near"] for t in trials),min_mm=min(t["min_mm"] for t in trials),
                color_passed={c:sum(t["pieces"][c]["passed"] for t in trials) for c in COLORS},
                targets=a["target_valid"].sum(0).tolist(),
                total_dimensions=int(a["actor_valid"].size),
                unavailable_dimensions=int((~a["actor_valid"]).sum()),
                actor=edits(a,all_steps),substep={str(k+1):edits(a,np.arange(5)==k) for k in range(5)},
                segment={s:dict(all=edits(a,stages==s),fifth=edits(a,(stages==s)&fifth))
                         for s in dict.fromkeys(SEGMENTS)},
                actor_color={COLORS[c]:edits(a,a["color"][:,:,1,None]==c) for c in (0,2)},
                projector_all=projection(all_steps),projector_fifth=projection(fifth),
                guard_packets=int(a["guard_changed"].sum()),shadow_alarm_packets=int(a["shadow_alarm"].sum()))


def audit(root,tag):
    spec=protocol(root,tag)
    require(spec==read(root/"logs"/(tag+"_start.json")),"protocol mismatch")
    arrays,trials,hashes=[],[],{}
    for base in spec["batches"]:
        block,episodes,hashes[base]=process(root,base,spec)
        arrays.append(block)
        trials.extend(episodes)
    require([t["seed"] for t in trials]==SEEDS,"layout mismatch")
    a={k:np.concatenate([block[k] for block in arrays]) if k!="step" else arrays[0][k] for k in arrays[0]}
    report=summarize(a,trials)
    report.update(protocol=spec,source_sha256=hashes,override_bits=REASONS,safety_bits=FLAGS,
        tolerance=EPS,dimensions=DIMS,arrays={k:list(x.shape) for k,x in a.items()},
        semantics=[
        "Rows follow the fixed paired layout order. Packet q has physical steps 5q+1 through 5q+5.",
        "actor_raw uses V053 normalized right TCP, rotation vector and closure coordinates.",
        "actor_decoded uses wrist XYZ, Euler xyz radians and jaw. Actor fields are NaN outside actor_valid.",
        "rule_modified is the actual request after task rules. override_mask measures its change from decoded.",
        "Masks compare numeric command coordinates at absolute tolerance 1e-6, not geodesic pose distances.",
        "safety_projected uses pick51.project. The first four warmup packets bypass this projector.",
        "command_sent is the observed pose argument to the official converter. native_action is env.step input.",
        "observation is the causal pre-packet state. state_measured is the measured post-step state.",
        "Reasons can overlap. Wrist correction is reconstructed with timing58.attitude. Safety flags name steps only.",
        "Unexposed left-hand and transport channels never enter Actor denominators. Net includes safety.",
        "An alarm is a shadow observation. It cannot trigger a recovery. Repeated alarm packets are not attempts.",
        "Strict adds 15 consecutive held controls in each pickup and transport window for every target.",
        "Near means measured inter-TCP distance under 105 mm, not confirmed contact."])
    out=root/"runs"/(tag+"_report")
    out.mkdir()
    with (out/"packets.npz").open("xb") as f:
        np.savez_compressed(f,**a)
    save(out/"episodes.json",trials)
    with (out/"episodes.csv").open("x",encoding="utf8",newline="") as f:
        fields=[k for k in trials[0] if k!="pieces"]+list(COLORS)
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        for e in trials:
            writer.writerow(dict(e,**{c:e["pieces"][c]["passed"] for c in COLORS}))
    report["files"]={name:digest(out/name) for name in ("packets.npz","episodes.json","episodes.csv")}
    save(out/"summary.json",report)
    print(out,report["passed"],report["strict"],report["actor"]["task"],flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag",nargs="?",default="v055a")
    audit(Path.cwd(),parser.parse_args().tag)
