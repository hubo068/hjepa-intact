"""Independent right-hand verifier. Train at the project root with
python -u src/verifier54.py. Online functions need only NumPy.

Only frame() receives observations. truth() labels the final physical state
offline, not the official task score or the earlier 15-step success metric.
"""
from pathlib import Path
import csv
import json
from collections import Counter
import numpy as np

CLASSES = ("held", "miss", "descent", "slip")
Q = (18, 21, 24, 27)
BASE = ("height_mm", "jaw", "front_inner", "front_outer", "front_other",
        "front_y", "det_conf", "det_gap", "wrist_center", "wrist_region",
        "wrist_other", "wrist_y", "wrist_spread")
NAMES = [f"{k}_{t}" for t in ("now", "prior_peak", "change") for k in BASE]
NAMES += ["jaw_min", "jaw_reopen", "height_gain", "height_loss"]
WEIGHTS = Path("weights/v053/verifier.json")
OUT = Path("runs/v053_verifier")


def _tcp(pose):
    p = np.asarray(pose, float)
    b, a = p[..., 11], p[..., 12]
    direction = np.stack([np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), -np.sin(b)], -1)
    return p[..., 7:10] + .154*direction


def truth(centers, measured, color):
    """Terminal proximity + height proxy. A miss includes wrong colour.

    Prior evidence requires simultaneous elevation and proximity. Horizontal
    motion alone does not count as a drop. No use of commanded trajectories.
    """
    p, m = np.asarray(centers, float), np.asarray(measured, float)
    if (color not in (0, 2) or len(p)<21 or p.shape != (len(p),3,3)
            or m.shape != (len(p),14) or not np.isfinite(p).all() or not np.isfinite(m).all()):
        raise ValueError("expected matching finite centres and states, including warm-up")
    c = p[20:,color]
    high = c[:,2]-p[19,color,2] >= .020-1e-8
    near = np.linalg.norm(c-_tcp(m[20:]),axis=1) <= .040+1e-8
    evidence = high & near
    if evidence[-1]:
        return "held"
    if not evidence.any():
        return "miss"
    return "descent" if near[-1] else "slip"


def _mask(img, color):
    # Saturated red versus yellow-green, suppressing the teal paper.
    r,g,b = np.moveaxis(img.astype(np.int32),2,0)
    red = (r>=40) & (10*r>12*g+50) & (10*r>11*b+50)
    green = (g>=40) & (20*g>21*r+60) & (10*g>12*b+50)
    return (red,green) if color==0 else (green,red)


def frame(state, det, front, right, color):
    """Single observation. Images in HWC uint8 RGB, front detector [3,2,3]."""
    s, d = np.asarray(state,float), np.asarray(det,float)
    if (s.shape!=(14,) or d.shape!=(3,2,3) or color not in (0,2)
            or not np.isfinite(s).all() or not np.isfinite(d).all()):
        raise ValueError("invalid sensor input")
    for im in (front,right):
        if im.ndim!=3 or im.shape[-1]!=3 or im.dtype!=np.uint8 or min(im.shape[:2])<8:
            raise ValueError("expected uint8 RGB cameras")
    tip = _tcp(s)
    # Project the *measured* pad into the calibrated front camera. Work on
    # a fixed-size patch in physical units rather than encoding layout XY.
    x,y,z = tip-[-.23765,-.25918,.287]
    depth = max(.1, .57357379*x-.8191539*z)
    f = 686.209386/depth
    u,v = 640-f*y, 360-f*(.8191539*x+.57357379*z)
    axis = np.linspace(-.060,.060,41)
    h,w = front.shape[:2]
    ix,iy = np.rint((u+f*axis)*w/1280).astype(int), np.rint((v+f*axis)*h/720).astype(int)
    face = front[np.clip(iy,0,h-1)[:,None],np.clip(ix,0,w-1)]
    face[(iy[:,None]<0)|(iy[:,None]>=h)|(ix<0)|(ix>=w)] = 0
    a,b = _mask(face,color)
    i,j = np.nonzero(a)
    fy = float(i.mean()-20) if len(i) else 0.
    dx,dy,conf = d[color,0]
    gap = min(150.,np.hypot(dx*1280-u,dy*720-v)/f*1000) if conf>.0 else 150.
    h,w = right.shape[:2]
    wrist = right[(np.arange(60)*h//60)[:,None],np.arange(80)*w//80]
    wr,wo = _mask(wrist,color)
    reg = wr[15:57,14:66]
    wi,wj = np.nonzero(reg)
    wy = float(wi.mean()-24) if len(wi) else 0.
    spread = float(np.hypot(wi.std(),wj.std())) if len(wi)>1 else 0.
    return np.array([(tip[2]+.220)*1000, s[13], a[11:30,11:30].mean(),
                     a.mean(), b.mean(), fy,conf,gap,wr[27:51,27:53].mean(),
                     reg.mean(), wo[15:57,14:66].mean(),wy,spread])


def _features(frames):
    if len(frames)<10:
        raise ValueError("need 10 packet observations ending at the decision")
    a=np.array([frames[i] for i in (-10,-7,-4,-1)],float)
    if a.shape!=(4,len(BASE)) or not np.isfinite(a).all():
        raise ValueError("invalid observation sequence")
    return np.r_[a[-1],a[:-1].max(0),a[-1]-a[-2],a[:,1].min(),
                 a[-1,1]-a[:,1].min(),a[-1,0]-a[0,0],a[:,0].max()-a[-1,0]]


def _softmax(z):
    u=np.exp(z-np.max(z,axis=-1,keepdims=True))
    return u/u.sum(axis=-1,keepdims=True)


def _prob(model,x):
    if model["features"]!=NAMES or model["classes"]!=list(CLASSES):
        raise ValueError("incompatible verifier")
    z=np.clip((x-model["mean"])/model["std"],-4,4)
    return _softmax(z@np.array(model["coef"])+model["intercept"])


def predict(model,frames):
    """Normalized class scores, not calibrated probabilities."""
    return dict(zip(CLASSES,map(float,_prob(model,_features(frames)))))


def fit(x,y,only_robot=False):
    """Deterministic L2 multinomial logistic regression, train-only scaling."""
    mu=x.mean(0)
    sd=np.maximum(x.std(0),.001)
    z=np.clip((x-mu)/sd,-4.,4.)
    if only_robot:
        z[:,[not k.startswith(("height","jaw")) for k in NAMES]]=0.
    hot=np.eye(4)[y]
    counts=hot.sum(0)
    weights=1/np.sqrt(counts[y])
    weights/=weights.sum()
    b=np.log(np.maximum(counts,.01)/len(y))
    W=np.zeros((len(NAMES),4))
    for i in range(800):
        grad=(_softmax(z@W+b)-hot)*weights[:,None]
        W-=.16*(z.T@grad+.008*W)
        b-=.16*grad.sum(0)
    return dict(version="v053",classes=list(CLASSES),features=NAMES,mean=mu.tolist(),
                std=sd.tolist(),coef=W.tolist(),intercept=b.tolist(),counts=counts.astype(int).tolist(),
                loss="inverse sqrt class frequency logistic regression, L2=0.008, clip=4")


def _read(p):
    return Path(p).read_bytes().decode("utf-8")


def _jobs():
    def load(name):
        return json.loads(_read("logs/"+name+".json"))
    prior=[j for j in load("v052p_plan")["jobs"] if j["split"]=="test"]
    refs=load("v052p_ref_start")["jobs"]
    reruns=load("v052far_start")["repeat"]
    far=load("v052far_plan")["jobs"]
    assert list(map(len,[prior,refs,reruns,far]))==[40,8,4,20]
    seen=set()
    rng=np.random.default_rng(54021)
    for panel,jobs in (("prior",prior+refs+reruns),("far",far)):
        seeds=sorted({s for j in jobs for s in j["seeds"]})
        assert len(seeds)==20 and not seen.intersection(seeds)
        seen.update(seeds)
        fold={int(s):i%4 for i,s in enumerate(rng.permutation(seeds))}
        for job in jobs:
            yield panel,job,fold


def _samples(panel,j,fold):
    import cv2
    path=Path("runs")/j["name"]
    a=np.load(path/"measured.npy",allow_pickle=False)
    p=np.load(path/"centers.npy",allow_pickle=False)
    assert a.shape==(140,10,14) and p.shape==(140,10,3,3)
    traces=[{} for _ in range(10)]
    with (path/"trace.jsonl").open() as f:
        for row in map(json.loads,f):
            if row["q"] in Q:
                traces[row["i"]][row["q"]]=row
    for i,seed in enumerate(j["seeds"]):
        color=j["color"] # assigned colour, even for deliberate swaps
        frames=[None]*10
        for q in Q:
            row=traces[i][q]
            np.testing.assert_allclose(row["obs"],a[q*5-1,i],rtol=0,atol=1e-5)
            def rgb(cam):
                f=path/f"{i}_{q:03}_{cam}.jpg"
                return cv2.cvtColor(cv2.imread(str(f)),cv2.COLOR_BGR2RGB)
            frames[q-18]=frame(row["obs"],row["det"],rgb(0),rgb(2),color)
        label=truth(p[:135,i],a[:135,i],color)
        meta=dict(seed=seed,panel=panel,method=j["label"],color=color,fold=fold[seed],
                  split="val" if fold[seed]==0 else "train",truth=label)
        yield meta,_features(frames)


def metrics(y,pred):
    m=np.zeros((4,4),int)
    np.add.at(m,(y,pred),1)
    n=m.sum(1)
    recall=np.diag(m)/np.maximum(n,1)
    return dict(n=len(y),counts=dict(zip(CLASSES,n.tolist())),confusion=m.tolist(),
                accuracy=float((y==pred).mean()) if len(y) else None,
                recall={k:float(r) if c else None for k,c,r in zip(CLASSES,n,recall)},
                balanced_present=float(recall[n>0].mean()) if len(y) else None,
                false_held=int(m[1:,0].sum()), missed_held=int(m[0,1:].sum()))


def _csv(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    import cv2
    cv2.setNumThreads(1)
    rows=[]
    xx=[]
    for panel,j,fold in _jobs():
        for meta,x in _samples(panel,j,fold):
            rows.append(meta)
            xx.append(x)
        if len(rows)%100==0:print("observations",len(rows),flush=True)
    assert len(rows)==len({(r["method"],r["seed"],r["color"]) for r in rows})==720
    x=np.stack(xx)
    y=np.array([CLASSES.index(r["truth"]) for r in rows])
    fold=np.array([r["fold"] for r in rows])
    ids=np.array([r["seed"] for r in rows])
    method=np.array([r["method"] for r in rows])
    mask=fold==0
    assert len(set(ids[mask]))==10 and not set(ids[mask])&set(ids[~mask])
    oof=np.zeros((len(rows),4))
    robot=np.zeros_like(oof)
    for k in range(4):
        hold=fold==k
        for dest,ablate in ((oof,False),(robot,True)):
            net=fit(x[~hold],y[~hold],ablate)
            dest[hold]=_prob(net,x[hold])
            if k==0 and not ablate:model=net
    scores=_prob(model,x)
    assert np.allclose(scores[mask],oof[mask])
    for r,prob,rp in zip(rows,oof,robot):
        r.update(pred=CLASSES[prob.argmax()],robot_pred=CLASSES[rp.argmax()],
                 **{"p_"+k:float(v) for k,v in zip(CLASSES,prob)})
    report=dict(classes=list(CLASSES),description="Rows=true, columns=predicted. Target at step 135. Four layout folds, 5 prior + 5 far layouts each. Deploy fit excludes fold 0. OOF scores always exclude the scored layout. Swap is an intentional negative control. Scores are not calibrated.",
                layout_ids={str(k):sorted(map(int,set(ids[fold==k]))) for k in range(4)},
                train=metrics(y[~mask],scores[~mask].argmax(1)),
                val=metrics(y[mask],scores[mask].argmax(1)),
                oof=metrics(y,oof.argmax(1)),robot_oof=metrics(y,robot.argmax(1)))
    groups={"all":np.ones(len(y),bool),"non_swap":method!="Swap",
            "non_swap_non_old":~np.isin(method,["Swap","Old"])}
    groups.update({g:method==g for g in sorted(set(method))})
    groups.update({name:np.array([r["panel"]==name for r in rows]) for name in ("prior","far")})
    confusion=[]
    report["groups"]={}
    for name,idx in groups.items():
        grouped={}
        for split,subset,output in (("val",mask,oof),("oof",fold>=0,oof),("robot_oof",fold>=0,robot)):
            use=idx & subset
            m=metrics(y[use],output[use].argmax(1))
            grouped[split]=m
            for i,k in enumerate(CLASSES):
                confusion.append(dict(group=name,split=split,truth=k,**dict(zip(CLASSES,m["confusion"][i]))))
        report["groups"][name]=grouped
    OUT.mkdir(parents=True,exist_ok=True)
    WEIGHTS.parent.mkdir(parents=True,exist_ok=True)
    _csv("predictions.csv",rows)
    _csv("confusion.csv",confusion)
    for path,record in ((OUT/"summary.json",report),(WEIGHTS,model)):
        path.write_text(json.dumps(record,indent=1,allow_nan=False)+"\n",encoding="utf8")
    for field in ("train","val","oof","robot_oof"):print(field,report[field])
    print("non_swap",report["groups"]["non_swap"]["oof"])


if __name__=="__main__":
    main()
