"""CPU-only conversion of the *previous* off-policy first alerts.

Run from the project root: python -B src/legacy61.py
The archive supplies unmodified slot snapshots and the current five-step
nominal request. No post-request observation, action, object label or reward
is used to reconstruct the policy. Missing RGB is held from the past only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from zipfile import ZipFile

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"

import cv2
import numpy as np
from actions60 import side
from block57 import Controller as Pickup
from controller58 import paper
from controller59 import assist
from clearance58 import raise_mm
from guard61 import Guard61
from live61 import Live61, SLOTS
from loss60 import Loss60
from moves43 import path, place
from pick51 import project
from sort04 import detect
from timing58 import stabilize, tcp
from trial54 import demo_path

D = Path("runs")
L = Path("logs")
ANCHORS = [0,28,56]


def need(ok, *where):
    if not ok:
        raise ValueError(" | ".join(map(str,where)))


def digest(file):
    # Full archival checksums are solely for provenance, not policy inputs.
    h = hashlib.sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def save(file, record):
    with file.open("x",encoding="utf-8") as f:
        json.dump(record,f,indent=1,allow_nan=False)


def equal(a,b,*where,tol=1.e-6):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0,err_msg=" | ".join(map(str,where)))


def prefix(archive, field, count, slot):
    """Read exactly the C-order prefix of a numeric [T,N,D] NPY member."""
    with archive.open(field+".npy") as f:
        version = np.lib.format.read_magic(f)
        need(version in ((1,0),(2,0)),field,version)
        get = (np.lib.format.read_array_header_1_0 if version==(1,0)
               else np.lib.format.read_array_header_2_0)
        shape,fortran,dtype = get(f)
        need(not fortran and dtype.kind=="f" and shape==(590,10,14)
             and 0<count<=shape[0],field,shape,dtype)
        batch = np.frombuffer(f.read(count*140*dtype.itemsize),dtype=dtype)
        return batch.reshape(count,10,14)[:,slot].copy()


def logged(src, slot, q):
    """No later packet is parsed, even for an unrelated slot."""
    trace = []
    with (src/"trace.jsonl").open() as stream:
        for line in stream:
            row=json.loads(line)
            need(row["q"]<=q,"trace order")
            if row["i"]!=slot:
                continue
            need(row["q"]==len(trace),"clock",src,slot,row["q"])
            trace.append(row)
            if row["q"]==q:
                break
    need(len(trace)==q+1,src,slot,"truncated")
    with ZipFile(src/"state.npz") as archive:
        arm = prefix(archive,"arm",5*q,slot)
        cmd = prefix(archive,"commands",5*q,slot)
        # This is the pre-actuation request at the alert, which was already
        # computed when the fork was made. Never read its projected outcome.
        req = prefix(archive,"request",5*(q+1),slot).reshape(q+1,5,14)
    for t in range(1,q+1):
        equal(trace[t]["obs"],arm[5*t-1],"observation",slot,t)
        if t>=4 and t<q:
            sent,_=project(cmd[5*t-1],req[t])
            equal(sent,cmd[5*t:5*t+5],"pre-alert projection",slot,t)
    return trace,cmd,req


def photos(folder, slot, t, images):
    ims=[]
    for k in range(3):
        file=folder/f"{slot}_{t:03}_{k}.jpg"
        blob=file.read_bytes()
        im=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
        need(im is not None,"bad rgb",file)
        ims.append(im[:,:,::-1])
        images[str(file)]=hashlib.sha256(blob).hexdigest()
    return ims,detect(ims[0])


def init(src, cfg, slot):
    # Do not construct a Worker, call Isaac or load any learned controller.
    ctrl=object.__new__(Live61)
    ctrl.home=np.asarray(cfg["home"][slot],float)[None]
    ctrl.n=1
    ctrl.parts=[[]]
    for c in range(3):
        p=Pickup(src,dict(colors=[c],arms=[int(c!=1)],A=7,net=False),ctrl.home,
                 cfg["dt"],"cpu")
        p.lock={}
        ctrl.parts[0].append(p)
    ctrl.j=dict(op="finish")
    ctrl.anchors=[ANCHORS.copy()]
    ctrl.history=[[]]
    ctrl.sensors=[[Loss60(int(c!=1),c) for c in range(3)]]
    ctrl.trials=[[None]*3]
    ctrl.locks=[[{} for _ in range(3)]]
    ctrl.codes=np.zeros((1,3,1024),np.float32)
    ctrl.latest=np.full((1,3),-1,int)
    ctrl.checks=[[[] for _ in range(3)]]
    ctrl.bases=[{}]
    ctrl.guards=[Guard61(ctrl.home[0])]
    ctrl.moves=[{}]
    ctrl.fired=[False]
    return ctrl


def replay_check(ctrl, v, state):
    c,u=v["c"],v["u"]
    e=v["evidence"]
    hand=state[side(c)]
    equal(e["jaw"],hand[6],"jaw",c,u)
    equal(e["height_mm"],1000*(tcp(hand)[2]+.220),"height",c,u,tol=.001)
    out=ctrl.sensors[0][c]._update(u,e["height_mm"],e["jaw"],e["front_score"],
       150. if e["gap_mm"] is None else e["gap_mm"],e["nearest_mm"],e["offset_y_mm"],
       e["pad"],e["edge"],e["wrist_valid"])
    need(not v["trigger"] and v["label"]==out["label"] and v["recover"]==out["recover"]
         and e["reason"]==out["evidence"]["reason"],"loss replay",c,u)


def active(ctrl, t, obs, ims, det, last, requested, r, notes):
    """Restore per-colour planner state from observations and closed plans."""
    c,u=r["c"],r["u"]
    p=t-ANCHORS[c]
    need(p==u+4 and 0<=p<58,"phase",c,p,u)
    sl=side(c)
    pick=ctrl.parts[0][c]
    need(len(pick.det[0])==p,"stage history",t,c)
    pick.det[0].append(det.copy())
    if c!=1 and u<23:
        stage="settle" if u<0 else pick.stages[u]
        pick.track[0].read(p,obs,ims,det,stage,c)
    if u<0:
        return
    if "goal" not in r:
        need(0 not in pick.goal,"lost plan",c,t)
        return
    if not u:
        pick.base[0]=np.asarray(r["pick"],np.float32)
        pick.goal[0]=np.asarray(r["goal"],float)
        if c!=1:
            # Reference only: Full consumes the logged visual target. This
            # unused geometric fallback depends on held RGB when not saved.
            pick.geo[0]=demo_path(pick.det[0][-3:],c,pick.base[0],last,pick.A)
            pick.track[0].target=pick.base[0].copy()
        else:
            # The yellow first pickup is already over in every such case.
            # Only fill poses one packet at a time, from prior requests.
            pick.geo[0]=np.zeros((23,5,7))
    equal(pick.goal[0],r["goal"],"goal",c,u)
    pick.target[0]=np.asarray(r["pick"],np.float32)
    if u<23:
        if c==1:
            pick.geo[0][u]=requested[:,sl]
            packet=requested[:,sl].copy()
        else:
            raw=np.asarray(r["raw"],float)
            aligned,_=pick.ed[0].step(obs,pick.target[0],raw,u,7)
            equal(aligned,r["after_edge"],"edge",c,u)
            if u==14:
                pick.lock["angles"]=last[sl][3:6].copy()
            if u==18:
                pick.lock["z"]=float(tcp(last[sl])[2])
            packet=stabilize(aligned,u,pick.lock,"both")
            notes["raw_packets"]+=1
        packet=assist(packet,last[sl],ctrl.locks[0][c],u,"steady" if c==2 else "free")
        equal(packet,requested[:,sl],"pickup",c,u)
        return
    if u==23:
        st=last[sl].copy()
        route=place(pick.goal[0],close=st[6],carry=45,z=-.184)
        home=ctrl.home[0,sl]
        route+=[("retreat",40,home),("wait",25,home)]
        pick.carry[0]=path(st,route)
    k=5*(u-23)
    trail=pick.carry[0][k:k+5]
    if not trail:
        return
    need(r["stage"]==trail[0][0],"carry stage",c,u)
    packet=np.stack([v for _,v in trail])
    if c!=2 and r["stage"] in ("clear","retreat"):
        rise=raise_mm((p-43)*5+np.arange(1,6))
        equal(rise,r["rise_mm"],"clearance",c,u)
        packet[:,2]+=.001*rise
    equal(packet,requested[:,sl],"carry",c,u)
    notes["carry_packets"]+=1

def controller(src, cfg, rec, notes):
    """Rebuild one observational state. This function never sees a fork."""
    i,q,c=rec["slot"],rec["q"],rec["c"]
    trace,cmd,req=logged(src,i,q)
    anchor=D/cfg["job"]["anchor"]
    ctrl=init(src,cfg,i)
    equal(ctrl.home[0],rec["home"],"home")
    equal(cmd[-1],rec["last"],"last")
    need(q>=27+28*c and q<=36+28*c,"decision window",q,c)
    hist=ctrl.history[0]
    notes.update(images={},rgb_source=[],codes={},raw_packets=0,carry_packets=0,
                 observations=q+1,checked_packets=q-4)
    for t,frame in enumerate(trace):
        row=frame["meta"]
        need(not row["moves"] and not row["retries"] and not row["choices"]
             and row["guard"] is None,"prior intervention",src,i,t)
        obs=np.asarray(frame["obs"],float)
        last=cmd[5*t-1] if t else np.asarray(cfg["start"][i])
        if t<=4 or t%10==0:
            stamped=t
            ims,det=photos(anchor if t<=4 else src,i,t,notes["images"])
        notes["rgb_source"].append(stamped)
        hist.append(det.copy())
        if t==4:
            need(row["anchors"]==ANCHORS,"anchor clock")
            for colour,pick in enumerate(ctrl.parts[0]):
                pick.paper_memory=[paper(hist,colour)]
                pick.recent=[hist]  # maintain the live list, not a snapshot
        for a in row["active"]:
            active(ctrl,t,obs,ims,det,last,req[t],a,notes)
        for v in row["checks"]:
            replay_check(ctrl,v,obs)
            # At carry entry the prior captured the last pickup code.
            # At this alert refresh from the exact signed archive instead.
            color=v["c"]
            if v["u"]==23 or (t==q and color==c):
                f=src/f"code_{t}.npz"
                with np.load(f,allow_pickle=False) as z:
                    actor,packet=z["actor"][i],int(z["packet"][i])
                expected=26+28*color if color!=1 and 0 in ctrl.parts[0][color].goal else -1
                need(actor.shape==(1024,) and packet==expected and packet<t and
                     np.isfinite(actor).all() and bool(np.any(actor))==(packet>=0),
                     "code/clock",f,i,expected,packet)
                ctrl.codes[0,color]=actor
                ctrl.latest[0,color]=packet
                notes["codes"][f.name]=digest(f)
        event=ctrl.choose(0,t,obs,last,row)
        need((event is not None)==(t==q),"not first alarm",src,i,t,q)
    need(event["c"]==c and event["alarm"] and event["label"]==rec["label"],
         "alert mismatch",src,i)
    equal(ctrl.bases[0][c],rec["base"],"carry base")
    equal(event["goal"],rec["goal"],"destination")
    equal(event["x"],rec["x"],"features",tol=1.e-9)
    event.update(x=rec["x"],goal=rec["goal"])
    ctrl.bases[0][c]=np.array(rec["base"])
    ctrl.fired[0]=True
    # No prior yellow trajectory can be partly through its pickup in these
    # twelve slots. A later, unused right Actor code is not fabricated.
    need(not (32<=q<55),"partial yellow",q)
    notes["partial_right"]=[a["c"] for a in row["active"] if "normalized" in a]
    cache={key:getattr(ctrl,key) for key in SLOTS}
    return cache,q,np.array(rec["last"]),obs,req[q].copy(),row,event


def copy_fork(src,dest,i,q):
    # Pure slot extraction: no physics values are sent to controller().
    with np.load(src/f"fork_{q}.npz",allow_pickle=False) as z:
        physical={key:z[key][i].copy() for key in z.files}
    need(int(physical["episode"])==5*q,"fork clock",src,i)
    with dest.open("xb") as f:
        np.savez(f,**physical)
    with np.load(dest,allow_pickle=False) as z:
        need(set(z.files)==set(physical),"snapshot keys")
        for key,x in physical.items():
            np.testing.assert_array_equal(x,z[key])


def slot(src,cfg,rec,out):
    i,q=rec["slot"],rec["q"]
    notes=dict(slot=i,seed=rec["seed"],c=rec["c"],q=q)
    blob=controller(src,cfg,rec,notes)
    control=out/f"control_{i}.pkl"
    with control.open("xb") as f:
        pickle.dump(blob,f,protocol=5)
    physical=out/f"physical_{i}.npz"
    copy_fork(src,physical,i,q)
    event=dict(**blob[-1],slot=i,q=q,seed=rec["seed"],challenge=[-1,"none"],
               ctrl_sha=digest(control),phy_sha=digest(physical))
    # Check the actual consumer API for all actions without executing a tick.
    for action in range(6):
        obj,t,last,obs,packet,row,ev=Live61.resume(out,event,None)
        need(t==q and len(obj.history[0])==q+1,"resume",src,i)
        result=obj.control(0,t,obs,last,packet,row,ev,action)
        need(result.shape==(5,14) and np.isfinite(result).all(),"first packet",src,i,action)
    save(out/f"event_{i}.json",event)
    notes.update(ctrl_sha=event["ctrl_sha"],phy_sha=event["phy_sha"],first_actions_checked=6)
    print("READY",src.name,i,q,event["c"],event["label"],flush=True)
    return notes


def run(report):
    # Join only eligibility metadata. Drop all scores, truth and hindsight.
    fields=("seed","q","c","label","feature_q")
    held=report/"heldout.json"
    expected={r["id"]:{k:r[k] for k in fields} for r in read(held)["records"]}
    need(len(expected)==12,"heldout count")
    plan={r["name"]:r["job"] for r in read(L/"v054d_heldout.json")["jobs"]}
    final=[D/f"v054e_legacy{g}" for g in range(4)]
    need(not any(p.exists() for p in final),"output directory exists",final)
    seen=set()
    with TemporaryDirectory(prefix=".legacy61-",dir=D) as tmp:
        for g,dest in enumerate(final):
            file=L/f"v054d_gpu{g}_13.json"
            j=read(file)
            name=file.stem+"_sort"
            need(plan[name]==j and j["split"]=="heldout" and j["rank"]==0
                 and len(j["cases"])==10,"legacy job",file)
            src=D/j["parent"]
            files={"config.json","trace.jsonl","state.npz"}
            for r in j["cases"]:
                if r:
                    files.update((f"fork_{r['q']}.npz",f"code_{r['q']}.npz"))
            need(files==set(j["hashes"]),"archive manifest")
            for f,h in j["hashes"].items():
                need(digest(src/f)==h,"archived hash",src,f)
            cfg=read(src/"config.json")
            job=cfg["job"]
            need(job["method"]=="off" and job["source"]=="Full" and job["sd"]==601
                 and job["seeds"]==j["seeds"] and not job["recover"] and not job["fault"]
                 and job["time"]=="base" and job["assist"]=="steady" and job["fix"]=="both"
                 and job["edge"] and job["clearance"] and job["packets"]==118,
                 "different nominal policy",src)
            anchor=D/job["anchor"]
            need(read(anchor/"config.json")["job"]["seeds"]==job["seeds"],"anchor slots")
            out=Path(tmp)/dest.name
            out.mkdir()
            # Retain the exact source config for external kinematic scoring.
            (out/"config.json").write_bytes((src/"config.json").read_bytes())
            notes=[]
            for i,r in enumerate(j["cases"]):
                if not r:
                    continue
                key=name+"_"+str(i)
                h=expected.pop(key)
                need(i==r["slot"] and r["alert"] and r["seed"]==j["seeds"][i]
                     and r["seed"] not in seen and all(r[k]==h[k] for k in fields[:-1])
                     and h["feature_q"]==(-1 if r["c"]==1 else 26+28*r["c"]),
                     "event metadata",key)
                seen.add(r["seed"])
                notes.append(slot(src,cfg,r,out))
            save(out/"audit.json",dict(parent=src.name,anchor=anchor.name,
                plan=file.name,plan_sha=digest(file),heldout_sha=digest(held),
                source_hashes=j["hashes"],builder_sha=digest(Path(__file__)),
                norm_sha=digest(Path("artifacts/v01/norm.json")),slots=notes,
                limits=[
                "Same slot of the archived physical export. PhysX contact warm starts were not exported.",
                "No post-alert measurements. At q only the pre-action request, observation and decision are used.",
                "RGB at 0..4 and multiples of 10. Other frames repeat the latest saved frame at or before t.",
                "Use logged targets, Actor packets and grip evidence. Visual stream and unused geometric references are approximate.",
                "The partial incoming pickup has no exported hidden code until the next inference. No decision uses that missing code.",
                "The prior was off. Start a fresh guard at the alert. This is a retrospective diagnostic, not a fresh trial."]))
        need(not expected and len(seen)==12,"missing event")
        for dest in final:
            (Path(tmp)/dest.name).rename(dest)
    print("COMPLETE",len(seen),"legacy first alerts",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,default=D/"v054d_report")
    args=parser.parse_args()
    cv2.setNumThreads(1)
    run(args.report)
