"""CPU-only trace replay for complete V0.5.4 regrasp trials.

Run python -B src/check59.py RUN [RUN ...] from the A10 project root.
Replay begins with the archived measurements, visual decisions and normalized
predictions. It does not claim to regenerate unrecorded images or visual features.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from controller59 import assist, perturb
from verifygrip59 import Grip59
from retry59 import backoff
from timing58 import line, stabilize, tcp
from edge56 import EdgeCorrector
from control44 import profile
from plan50 import choose_pose
from moves43 import path, grab, place
from pick51 import project
from sort04 import interpolate
from space53 import SCALE, decode

D = Path("runs")
L = Path("logs")
START = (0, 28, 56)
PICK = [35,15,5,10,5,20,25]
STAGE = [s for s,n in zip(("approach","descend","align","close","squeeze","lift","check"),PICK)
         for _ in range(n//5)]
EPS = 2e-7


def need(ok, *msg):
    if not ok:
        raise ValueError(" | ".join(map(str,msg)))


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):
            h.update(part)
    return h.hexdigest()


def equal(a,b,label,tol=EPS):
    a,b = np.asarray(a),np.asarray(b)
    need(a.shape==b.shape,label,a.shape,b.shape)
    error = float(np.max(np.abs(a-b)))
    need(error<=tol,label,error)
    return error


def changed(a,b):
    return int(np.max(np.abs(a-b)) > 1.e-6)


def weight(d,j):
    mode,sd = j["source"],j["sd"]
    if mode=="Geo":
        need(sd==0 and not (d/"model.json").exists(),"unexpected geometry network")
        return None
    need(mode in ("Full","Head","BC","End") and sd in (601,602,603),"source/seed")
    meta = read(d/"model.json")
    key = f"{mode}_{sd}"
    folder = "v054b" if mode=="End" else "v053"
    if mode=="End":
        doc = (read(D/"v054b_endpoint"/"summary.json") if sd==601
               else read(D/"v054c_endpoint"/"summary.json")["metrics"][key])
    else:
        doc = read(D/"v053_fit"/"summary.json")["metrics"][key]
    need(meta["source"]==mode and meta["sha"]==doc["sha256"]==
         sha(Path("weights")/folder/(key+".pt")),"model SHA",key)
    return meta["sha"]


def arm(c):
    return slice(0,7) if c==1 else slice(7,14)


def angles(p,c):
    # Detections of neighbours are not logged each packet. Enumerate the
    # scheduler's three legal cases and require a matching trajectory.
    nearby = [[],[p+np.array([.01,0.])],[p+np.array([0.,.01])]]
    return set(choose_pose(p,int(c!=1),c,others,"specified","geometry",0,True)
               for others in nearby)


def tip(p,pitch,yaw):
    x = p.copy()
    if pitch<80:x[0]-=.003
    elif yaw==105:x[1]+=.004
    elif abs(yaw)==90:x[1]+=.0015*(1 if yaw>0 else -1)
    return x


def geometry(c,last,base,observed):
    candidates = []
    for pitch,yaw in sorted(angles(base[:2],c)):
        steps = profile(grab(tip(base[:2],pitch,yaw),pitch,yaw),PICK)
        a = np.stack([v for _,v in path(last,steps)]).reshape(23,5,7)
        candidates.append(a)
    # The first pickup packet is never overridden or assisted.
    matches = [x for x in candidates if np.max(np.abs(x[0]-observed))<=EPS]
    need(len(matches)==1,"geometric pickup hypothesis",c,len(matches))
    return matches[0]


def rise(steps):
    ramp = np.clip(np.minimum(steps/20., (50-steps)/15.),0,1)
    return .115*np.sin(.5*np.pi*ramp)**2


def expected_windows(u,plus=False):
    """Reconstruct the frozen trial's retry budget, independently of the live planner."""
    need(20<=u<=32,"retry start outside the detection window",u)
    if u<=22:
        return (70,45,35)
    if plus:
        if u<=27:return (70,25,30)
        if u==28:return (70,25,25)
        if u<=30:return (65,20,25)
    else:
        if u<=28:return (65,25,30)
        if u<=30:return (60,20,30)
    return (55,20,25)


def repeat_path(last,home,c,goal,u,target,plus=False):
    if target is None:
        return np.vstack([interpolate(last,home,30),np.tile(home,(120,1))]).reshape(-1,5,7)
    # retry59 uses the mean of two float32 camera targets.
    camera = np.asarray(target["camera"],np.float32)
    pitch,yaw = target["pitch"],target["yaw"]
    need(camera.shape==(3,) and .005<camera[0]<.235 and -.62<camera[1]<.09
         and abs(camera[2]+.22)<EPS and (pitch,yaw) in angles(camera[:2],c),"retry target")
    p = tip(camera[:2],pitch,yaw)
    equal(p,target["tip"],"retry camera offset")
    n,m,r = expected_windows(u,plus)
    approach = {70:20,65:15,55:10}[n] if plus else (20 if n>60 else 15)
    squeeze = 0 if n==55 else 5
    check = 10 if plus else n-approach-35-squeeze
    seq = profile(grab(p,pitch,yaw),[approach,10,0,10,squeeze,15,check])
    seq += profile(place(goal,close=1.9,z=-.184),[m,5,0,5,0,5])
    seq += [("retreat",r-15,home)]
    moves = np.stack([x for _,x in path(last,[z for z in seq if z[1]])])
    need(len(moves)==n+m+r,"retry duration")
    if c!=2:
        k = r-10
        moves[-k:,2] += rise(50*np.arange(1,k+1)/k)
    return moves.reshape(-1,5,7)


def indexed(rows):
    out = {r["c"]:r for r in rows}
    need(len(rows)==len(out) and set(out)<=set(range(3)),"duplicate or invalid colour")
    return out


class Audit:
    def __init__(self,j,home):
        self.j,self.home = j,home
        self.plus = j.get("plus",False)
        need(type(self.plus) is bool,"invalid plus flag")
        guard = Grip59
        if self.plus:
            from gripplus59 import GripPlus59
            guard = GripPlus59
        self.edges = [EdgeCorrector() for _ in START]
        self.guards = [guard(int(c!=1),c) for c in range(3)]
        self.lock,self.extra = [{} for _ in START],[{} for _ in START]
        self.goals,self.base,self.geos,self.carry,self.retry = {},{},{},{},{}
        self.stats = Counter()
        self.errors = dict(observation=0.,normalized=0.,edge=0.,request=0.,projection=0.)

    def close(self,x,y,label,tol=EPS):
        self.errors[label] = max(self.errors[label], equal(x,y,label,tol))

    def motion(self,c,u,r,last,state,source):
        raw = np.asarray(r["raw"],float)
        pick = np.asarray(r["pick"],float)
        origin = tcp(state[7:]) if u>=18 else pick
        equal(r["origin"],origin,"reference frame")
        if source=="Geo":
            need("normalized" not in r and "endpoint" not in r,"geometric prediction")
            expected = self.geos[c][u].copy()
            expected[:,:3] += pick-self.base[c]
        else:
            v = np.asarray(r["normalized"],float)
            need(v.shape==((7,) if source=="End" else (5,7)),"normalized shape")
            v = v.reshape(-1,7).copy()
            if u>=18:
                v[:,:3]*=.015/SCALE
            expected = decode(v,origin)
            if source=="End":
                equal(expected[0],r["endpoint"],"endpoint")
                expected = line(last,expected[0])
            else:
                need("endpoint" not in r,"unexpected endpoint")
        self.close(expected,raw,"normalized")
        aligned,info = self.edges[c].step(state,pick,raw,u,7)
        self.close(aligned,r["after_edge"],"edge")
        for k,val in info.items():
            if isinstance(val,(bool,str)):
                need(r["edge"][k]==val,"edge",k)
            else:
                equal(r["edge"][k],val,k,1e-5)
        effective = aligned if self.j["edge"] else raw
        if u==14:self.lock[c]["angles"] = last[3:6].copy()
        if u==18:self.lock[c]["z"] = float(tcp(last)[2])
        fixed = stabilize(effective,u,self.lock[c],self.j["fix"])
        self.stats["pickup_packets"]+=1
        self.stats["edge_adjusted"]+=changed(effective,raw)
        self.stats["stabilized"]+=changed(fixed,effective)
        return fixed

    def check_grip(self,v,c,u,state):
        e = v["evidence"]
        s = state[arm(c)]
        equal([e["height_mm"],e["jaw"]],[(tcp(s)[2]+.220)*1000,s[6]],"grip proprioception",1.e-5)
        check = self.guards[c]._update(u,e["height_mm"],e["jaw"],e["front_score"],
                     150. if e["gap_mm"] is None else e["gap_mm"],e["nearest_mm"],
                     e["offset_y_mm"],e["pad"],e["edge"],e["wrist_valid"])
        need(v["u"]==u and check["label"]==v["label"] and check["recover"]==v["recover"]
             and check["evidence"]==e,"grip history",c,u)
        eligible = 20<=u<=32 and c in self.goals and check["recover"]
        trigger = eligible and self.j["recover"]
        need(v["eligible"]==eligible and v["trigger"]==trigger,"trigger gate",c,u)
        self.stats["checks"]+=1
        if trigger:
            self.stats["retry_starts"]+=1
            self.retry[c] = dict(q=START[c]+4+u,u=u,why=v["label"],target=None)

    def replace(self,c,q,last,note):
        info = self.retry[c]
        k = q-info["q"]
        u = info["u"]
        need(note["start"]==info["q"] and note["u"]==u and note["k"]==k
             and note["why"]==info["why"] and tuple(note["windows"])==expected_windows(u,self.plus),
             "retry ownership",c,k)
        home = self.home[arm(c)]
        if k==0:
            info["packet"] = backoff(last,home)
        if k==4:
            info["target"] = note["target"]
            info["packet"] = repeat_path(last,home,c,self.goals[c],u,info["target"],self.plus)
            self.stats["no_relocalization"] += int(info["target"] is None)
        need(info["target"]==note["target"],"retry target changed",c,k)
        seq = info["packet"]
        t = k if k<4 else k-4
        self.stats["retry_arm_packets"]+=1
        return seq[t] if t<len(seq) else np.tile(home,(5,1))


    def normal(self,c,u,r,last,state,req):
        source = self.j["source"]
        right = c!=1
        enabled = u>=0 and "goal" in r
        predicted = enabled and right and u<23
        need(r["a"]==int(right) and r["u"]==u and ("raw" in r)==predicted
             and bool(r["use_intact"])==(predicted and source in ("Head","Full")),"active fields",c,u)
        if u<0:
            need(r["stage"]=="settle" and not enabled,"warm stage")
            return None
        if u==0 and enabled:
            self.goals[c] = np.asarray(r["goal"],float)
            self.base[c] = np.asarray(r["pick"],float)
            if not right or source=="Geo":
                observed = np.asarray(r["raw"]) if right else req
                self.geos[c] = geometry(c,last,self.base[c],observed)
        need(enabled==(c in self.goals),"missing or newly added goal",c,u)
        if not enabled:
            need(r["stage"]==("idle" if u==0 else "no_target"),"invalid no-target stage")
            return None
        equal(r["goal"],self.goals[c],"changed destination")
        if u<23:
            need(r["stage"]==STAGE[u],"pickup stage",c,u)
            if right:
                return self.motion(c,u,r,last,state,source)
            return self.geos[c][u].copy()
        if u==23:
            seq = place(self.goals[c],close=last[-1],carry=45,z=-.184)
            home = self.home[arm(c)]
            self.carry[c] = path(last,seq+[("retreat",40,home),("wait",25,home)])
        k = (u-23)*5
        group = self.carry[c][k:k+5]
        need(len(group)==5 and all(s==r["stage"] for s,_ in group),"transfer phase")
        cmd = np.stack([v for _,v in group])
        clear = c!=2 and 39<=u<=48
        need(("pre_clearance_z" in r)==("rise_mm" in r)==clear,"clearance eligibility")
        if clear:
            dz = rise((u-39)*5+np.arange(1,6))
            equal(cmd[:,2],r["pre_clearance_z"],"clearance base")
            equal(dz*1000,r["rise_mm"],"clearance rise")
            cmd[:,2]+=dz
            self.stats["clearance_planned"]+=1
        return cmd

    def packet(self,i,q,row,x,start):
        l = q*5
        sl = slice(l,l+5)
        req,cmd = x["request"][sl,i],x["commands"][sl,i]
        state = np.asarray(row["obs"],float)
        self.close(state,x["arm"][l-1,i] if q else start,"observation",1e-6)
        m = row["meta"]
        active = indexed(m["active"])
        need(set(active)=={c for c,h in enumerate(START) if h<=q<h+58},"active clock")
        checks,adj,retries = (indexed(m[key]) for key in ("checks","adjust","retries"))
        if q<4:
            need(not (checks or adj or retries or row["safe"]),"warm-up effects")
            self.close(req,cmd,"projection")
            return
        if q==4:
            need(m["anchors"]==list(START),"unexpected anchor times")
        last = x["commands"][l-1,i]
        expected = np.tile(last,(5,1))
        owners = set()
        effective = None
        for c,h in enumerate(START):
            u = q-h-4
            a = arm(c)
            base = self.normal(c,u,active[c],last[a],state,req[:,a]) if c in active else None
            if u<0 or (c==0 and q>=60):
                continue
            if c not in self.retry and u<=32:
                self.check_grip(checks.pop(c),c,u,state)
            right_pick = c!=1 and 0<=u<23 and base is not None
            if c in self.retry:
                owner = int(c!=1)
                need(owner not in owners,"two retry owners of one arm")
                owners.add(owner)
                expected[:,a] = self.replace(c,q,last[a],retries.pop(c))
                if right_pick:
                    self.stats["overridden_pickups"]+=1
                continue
            if base is None:
                continue
            out = base
            if c!=2 and 39<=u<=48:
                self.stats["clearance_applied"]+=1
            if u<23:
                mode = self.j["assist"] if c==2 else "free"
                out = assist(base.copy(),last[a],self.extra[c],u,mode)
                self.stats["assisted"]+=changed(out,base)
                case = "none"
                if self.j.get("fault") and c!=1:
                    case = ("miss","slip","dip")[(i+c+self.j.get("offset",0))%3]
                    before = out.copy()
                    out = perturb(out,u,case)
                    self.stats["injected"]+=changed(out,before)
                if not np.array_equal(out,base):
                    note = adj.pop(c)
                    need(note["case"]==case and note["mode"]==mode and note["u"]==u,"intervention stage")
                    equal(note["before"],base,"pre-intervention")
            if right_pick:
                effective = active[c]
            expected[:,a] = out
        need(not (checks or adj or retries),"unmatched records",list(checks),list(adj),list(retries))
        self.stats["simultaneous_retry_packets"]+=int(len(owners)==2)
        self.close(expected,req,"request")
        projected, flags = project(last,req)
        self.close(projected,cmd,"projection",1.e-8)
        need(row["safe"]==flags,"projection flags",row["safe"],flags)
        self.stats["reprojected_steps"]+=5
        self.stats["limited_steps"]+=sum(map(bool,flags))
        self.stats["limited_packets"]+=int(any(flags))
        if effective is not None:
            self.stats["effective_pickups"]+=1
            self.stats["limited_pickups"]+=changed(cmd[:,7:],req[:,7:])
            self.stats["modified_pickups"]+=changed(req[:,7:],effective["raw"])
            self.stats["issued_changed_pickups"]+=changed(cmd[:,7:],effective["raw"])


def check(name):
    """Audit a completed batch in place, writing nothing. Raise on the first mismatch."""
    need(re.fullmatch(r"v054c_g[0-3]_[0-9]{2}_sort",name),"unexpected batch identifier")
    d = D/name
    need((L/(name+".exit")).read_text().strip()=="0","unfinished batch",name)
    cfg = read(d/"config.json")
    j = cfg["job"]
    need(j==read(L/(name[:-5]+".json")) and cfg["task"]=="sort_blocks" and j["mode"]=="sort"
         and j["extend"] and j["clearance"] and j["fix"]=="both" and j["time"]=="base"
         and j["packets"]==118 and abs(cfg["dt"]-1/30)<1.e-7 and cfg["limit"]==600,"job clock",name)
    n = len(j["seeds"])
    need(n>0 and n==len(set(j["seeds"])),"duplicate layouts")
    need(re.fullmatch(r"v054[a-z0-9]+_g[0-3]_[0-9]{2}_capture",j["anchor"]),"unknown anchor name")
    anchor = D/j["anchor"]
    origin = read(anchor/"config.json")
    need(origin["job"]["seeds"]==j["seeds"] and origin["objects"]==cfg["objects"]
         and cfg["home"]==origin["home"],"anchor configuration")
    need(sha(anchor/"fork.npz")==j["fork_sha"] and sha(anchor/"state.npz")==j["state_sha"],"prefix SHA")
    errors = read(d/"restore.json")
    with np.load(anchor/"fork.npz",allow_pickle=False) as f:
        need(set(errors)==set(f.files),"incomplete restoration audit")
    restore = max(errors.values())
    need(all(0<=v<=1.e-4 for v in errors.values()),"restore residuals")
    model_sha = weight(d,j)
    with np.load(d/"state.npz",allow_pickle=False) as data:
        x = {key:data[key] for key in data.files}
    need(x["arm"].shape==x["commands"].shape==x["request"].shape==(590,n,14)
         and x["done"].shape==(590,n,2) and x["success"].shape==(590,n)
         and all(t.shape[:2]==(590,n) and np.isfinite(t).all() for t in x.values()),"malformed state")
    with np.load(anchor/"state.npz",allow_pickle=False) as prefix:
        need(set(prefix.files)==set(x) and not prefix["done"].any(),"prefix fields")
        for k in prefix.files:
            need(np.array_equal(prefix[k],x[k][:20]),"prefix mismatch",k)
    result = read(d/"result.json")
    need(result["steps"]==590 and len(result["seconds"])==114
         and result["resets"]==int(x["done"].any((0,2)).sum())
         and result["success"]==int(x["success"].any(0).sum()),"recorded clock/count mismatch")
    need(not x["done"].any(),"unexpected reset prevents complete single-episode audit")
    need(read(d/"starts.json")==[list(START)]*n,"anchors")
    audits = [Audit(j,np.asarray(home,float)) for home in cfg["home"]]
    count = 0
    with (d/"trace.jsonl").open(encoding="utf8") as f:
        for line_ in f:
            r = json.loads(line_)
            q,i = divmod(count,n)
            need((r["q"],r["i"])==(q,i) and q<118,"trace clock",name,q,i)
            try:
                audits[i].packet(i,q,r,x,origin["start"][i])
            except Exception as exc:
                raise ValueError(f"{name} slot={i} q={q}: {exc}") from exc
            count+=1
    need(count==118*n,"missing packets",count)
    counts = Counter()
    for a in audits:
        counts.update(a.stats)
    for k in ("pickup_packets effective_pickups overridden_pickups limited_pickups modified_pickups "
              "issued_changed_pickups reprojected_steps limited_steps limited_packets checks retry_starts "
              "no_relocalization retry_arm_packets simultaneous_retry_packets clearance_planned "
              "clearance_applied assisted injected stabilized edge_adjusted").split():
        counts.setdefault(k,0)
    need(counts["pickup_packets"]==counts["effective_pickups"]+counts["overridden_pickups"],"pickup accounting")
    need(counts["reprojected_steps"]==570*n,"step accounting")
    return dict(run=name,source=j["source"],sd=j["sd"],plus=audits[0].plus,
                slots=n,steps_per_slot=590,prefix_steps=20,
                model_sha256=model_sha,restore_max=float(restore),packets=count,
                max_error={k:max(a.errors[k] for a in audits) for k in audits[0].errors},
                effective_predictions=counts["effective_pickups"] if j["source"]!="Geo" else 0,
                **dict(counts))


if __name__=="__main__":
    for name in sys.argv[1:]:
        print(json.dumps(check(name),allow_nan=False),flush=True)
