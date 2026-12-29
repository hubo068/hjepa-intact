"""Audit physical onset of joint-limited drops and a separate post-screen experiment."""
import sys
import numpy as np
from scipy.spatial.transform import Rotation

from audit66 import ROOT, OUT, COLORS, evaluate
from baseline62 import save, digest
from branch67 import PLAN, PROJECT, panel, read
from evidence66 import uninterrupted, OBS
from motion64 import xyz, _tcp
from plan66 import PLAN as ORIGINAL

DEST = ROOT/"v055e_margin"


def native_error(native, sent, base):
    """Undo the fixed root translation. Verify both absolute IK targets."""
    n = native.reshape(-1,2,8).astype(float)
    c = sent.transpose(1,2,0,3).reshape(-1,2,7)
    err = n[:,:,:3]+base.reshape(-1,1,3)-c[:,:,:3]
    rotation = Rotation.from_quat(n[:,:,3:7].reshape(-1,4))
    expected = Rotation.from_euler("xyz",c[:,:,3:6].reshape(-1,3))
    return [float(np.linalg.norm(err,axis=-1).max()*1000),
            float(np.rad2deg((rotation*expected.inv()).magnitude()).max()),
            float(abs(n[:,:,7]-c[:,:,6]).max())]


def earliest(mask, first):
    hit = np.flatnonzero(mask)
    return int(hit[0]+first) if len(hit) else None


def one(job, scores):
    d = ROOT/job["run"]
    cfg = read(d/"config.json")
    assert cfg["job"]==job and cfg["body"][0]=="base"
    assert cfg["joint"][4:6]==["left_arm_joint3","right_arm_joint3"]
    with np.load(d/"state.npz") as z, np.load(d/"deployed.npz") as h:
        a, obj, target, q = (z[k] for k in ("arm","objects","joint_target","joints"))
        sent = z["commands"]
        residual = native_error(h["native"],h["sent"],z["links"][20:,:,0])
        raw = h["raw"].reshape(10,570,2,7)
        first = {k:h[k][:,0].copy() for k in OBS}
    rows = []
    for i,r in enumerate(scores):
        assert r["seed"] == job["seeds"][i]
        rec = {k:r[k] for k in ("seed","group","training","native","passed","bridge","event","min_mm")}
        rec.update(panel=job["panel"],adjusted=job.get("adjusted",False),colors={})
        for c, name in enumerate(COLORS):
            k = int(c!=1)
            p = r["pieces"][name]
            center = xyz(obj[:,i,cfg["objects"].index(name+"_brick")],.020)
            hand = a[:,i,7*k:7*k+7]
            tip = _tcp(hand)
            command = _tcp(sent[:,i,7*k:7*k+7])
            z0 = center[19,2]
            lo = 90+140*c
            window = slice(lo,lo+90)
            measured = q[window,i,4+k]
            wanted = target[window,i,4+k]
            gap = np.linalg.norm(center-tip,axis=1)*1000
            z = (center[:,2]-z0)*1000
            held = (gap<40.) & (z>=20.) & (hand[:,6]<3.2)
            steady = uninterrupted(p["first_proof"],lo+1,held[window])
            near = earliest(measured < -2.782,lo+1)
            need = earliest(wanted < -2.812,lo+1)
            detail = dict(limit=near,beyond=need,min_q=float(measured.min()),min_requested=float(wanted.min()),
                          steady=steady,proof=p["first_proof"],dip=p["first_dip"],slip=p["first_slip"],
                          empty=p["empty"],bridge=p["bridge"],target=p["target"],passed=p["passed"])
            if p["dip"] or (r["seed"]==75781589 and c==2):
                trace = []
                for t in range(lo,lo+90):
                    trace.append([t+1,float((raw[i,t-20,k,2]-z0)*1000),float((command[t,2]-z0)*1000),
                                  float((tip[t,2]-z0)*1000),float(z[t]),float(gap[t]),float(hand[t,6]),
                                  float(q[t,i,4+k]),float(target[t,i,4+k])])
                detail.update(trace=trace)
            rec["colors"][name] = detail
        rows.append(rec)
    return rows,residual,first


def check(jobs, originals):
    refs = {}
    peaks = np.zeros(3)
    mx = {k:0. for k in OBS}
    rows = []
    for job in jobs:
        if originals:
            scores = read(OUT/(job["run"]+".json"))["rows"]
        else:
            path = DEST/(job["run"]+".json")
            if not path.exists():
                save(path,evaluate(job))
            audit = read(path)
            assert all(digest(ROOT/job["run"]/k)==v for k,v in audit["source"].items())
            scores = audit["rows"]
        rr, error, first = one(job,scores)
        rows.extend(rr)
        peaks = np.maximum(peaks,error)
        ref = refs.setdefault(job["panel"],first)
        for k,v in first.items():
            mx[k] = max(mx[k],float(np.abs(v.astype(float)-ref[k]).max()))
    print("verified",len(rows),peaks,mx,flush=True)
    return dict(rows=rows,native_max=peaks.tolist(),first_max=mx)


def run():
    orig = read(ORIGINAL)["batches"]
    jobs = [j for rank in range(4) for j in panel(rank) if j["mode"]!="capture"]
    assert len(jobs)==16
    primary = check(orig,True)
    new = check(jobs,False)
    previous = {(r["seed"],r["group"]):r for r in primary["rows"] if r["training"]==651}
    seen = set()
    for r in new["rows"]:
        entry = r["seed"],r["group"],r["adjusted"]
        assert entry not in seen
        seen.add(entry)
        if r["panel"].startswith("screen"):
            assert entry[:2] in previous and r["adjusted"]
        else:
            assert r["seed"] in read(PLAN)["fresh"]
    for seed in read(PLAN)["fresh"]:
        for g in ("BC","Split"):
            assert all((seed,g,flag) in seen for flag in (False,True))
    for j in orig:
        if j["training"]!=651 or j["policy"] not in read(PLAN)["groups"]:
            continue
        other = next(k for k in jobs if (k["policy"],k["panel"])==(j["policy"],j["panel"]))
        assert all(other[k]==j[k] for k in ("anchor","fork_sha","state_sha","tx_sha"))
        with np.load(ROOT/j["run"]/"deployed.npz") as a, np.load(ROOT/other["run"]/"deployed.npz") as b:
            for k in OBS:
                np.testing.assert_allclose(a[k][:,0],b[k][:,0],rtol=0.,atol=1.e-6)
    save(DEST/"analysis.json",dict(primary=primary,new=new,plan=digest(PLAN),
         trace=["step","raw_mm","sent_mm","hand_mm","block_mm","gap_mm","jaw","joint3","request3"]))


if __name__=="__main__":
    if sys.argv[1]=="sample":
        j = next(j for j in read(ORIGINAL)["batches"] if j["run"]=="v055d_I11_651_screen0")
        print(check([j],True)["rows"][j["seeds"].index(75781589)]["colors"]["green"]["trace"][54])
    elif sys.argv[1]=="score":
        run()
    else:
        raise ValueError(sys.argv[1])
