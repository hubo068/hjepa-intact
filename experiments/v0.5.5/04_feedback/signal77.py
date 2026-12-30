"""Train-only, CPU long-history shadow alarms for closed-gripper separation.

Inputs are already available on a deployed five-step policy. No future command,
current physical hold, intervention tag or clock token enters the predictor.
Offline labels, masks and event timing are used only by training and scoring.
"""
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np

from metrics74 import require, validate, score, threshold, platt, sigmoid, HORIZONS, FP_PER_EPISODE

SEED = 7700
FOLDS, TREES, DEPTH, LEAF, PACKETS = 7, 64, 14, 5, 6
SCALE = np.array([.15, .26, .16, 1., 1., 1., 1.], np.float32)
FIELDS = ("robot", "prev", "ids", "goals", "views")
NAMES = ("Risk74", "More", "Signal77")


def digest(p):
    with Path(p).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def save(p, data):
    with Path(p).open("x", encoding="utf8") as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False)


def arr(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    a = np.asarray(x, np.float32)
    require(np.isfinite(a).all(), "invalid observation")
    return a


def norm(x):
    return np.linalg.norm(x, axis=-1)


def quat(rotvec):
    # Normalized quaternion from measured rotation vectors. Wrapped wrist
    # representations give the same orientation change up to a sign.
    theta = norm(rotvec)[..., None]
    return np.concatenate((rotvec * .5 * np.sinc(theta/(2*np.pi)), np.cos(theta*.5)), -1)


def cos_change(a, b):
    return 1 - (a*b).sum(-1) / np.maximum(1.e-8, norm(a)*norm(b))


class Sensors:
    """Streaming features. A colour change clears that arm's history."""
    def __init__(self):
        self.buffer = deque(maxlen=PACKETS)

    def step(self, robot, prev, ids, goals, views):
        robot, prev, ids, goals, views = map(arr, (robot, prev, ids, goals, views))
        n = len(ids)
        require(robot.shape == (n,5,28) and prev.shape == (n,5,14)
                and ids.shape == (n,2) and goals.shape == (n,2,4)
                and views.shape == (n,3,384), "wrong sensor axes")
        require(not self.buffer or len(self.buffer[-1][0]) == n, "reset after batch change")
        # Retain only active arm and colour, never the within-colour index.
        c = np.where(ids > 0, 1+(ids-1)//54, 0)
        x = robot[..., :14].reshape(n, 5, 2, 7).transpose(0,2,1,3) * SCALE
        u = prev.reshape(n, 5, 2, 7).transpose(0,2,1,3) * SCALE
        self.buffer.append((c.copy(), x, u, views.copy()))
        m, req, wrist, front = [], [], [], []
        alive = np.ones_like(c, bool)
        for k in range(PACKETS):
            label, xx, uu, v = self.buffer[-min(k+1, len(self.buffer))]
            alive &= label == c
            vw = v[:,1:]
            vf = np.broadcast_to(v[:,:1], vw.shape)
            if k:
                xx = np.where(alive[...,None,None], xx, m[-1])
                uu = np.where(alive[...,None,None], uu, req[-1])
                vw = np.where(alive[...,None], vw, wrist[-1])
                vf = np.where(alive[...,None], vf, front[-1])
            m.append(xx)
            req.append(uu)
            wrist.append(vw)
            front.append(vf)
        state = np.concatenate(m[::-1], 2)
        action = np.concatenate(req[::-1], 2)
        pos, jaw = state[..., :3], state[..., 6]
        err = action-state
        gap = err[..., 6]
        speed = np.diff(pos, axis=2)*30.
        q = quat(state[..., 3:6])
        # Geodesic sampled displacement rate, robust to quaternion sign.
        omega = 60*np.arccos(np.clip(np.abs((q[:,:,1:]*q[:,:,:-1]).sum(-1)),0.,1.))
        target = pos[..., :2]
        src = norm(target-goals[:,:,None,:2])
        dst = norm(target-goals[:,:,None,2:])
        terms = [pos[:,:,-1,2], src[:,:,-1], dst[:,:,-1], jaw[:,:,-1], gap[:,:,-1],
                 action[:,:,-1,6], norm(err[:,:,-1,:3])]
        # Current, medium and long causal history at 30 Hz.
        for steps in (5, 15, 30):
            sl = slice(-steps, None)
            motion = speed[:,:,-(steps-1):]
            v = norm(motion)
            angular = omega[:,:,-(steps-1):]
            acceleration = norm(np.diff(motion,axis=2))*30.
            dz = pos[:,:,-1,2] - pos[:,:,-steps,2]
            slide = norm(target[:,:,-1]-target[:,:,-steps])
            residual = norm(err[:,:,sl,:3])
            gj = gap[:,:,sl]
            grip = jaw[:,:,sl]
            peak = grip.argmax(2)
            ref = np.take_along_axis(gj, peak[...,None], axis=2)[...,0]
            terms.extend((dz, slide, src[:,:,-1]-src[:,:,-steps], dst[:,:,-1]-dst[:,:,-steps],
                          v.mean(-1), v.max(-1), v.std(-1), angular.mean(-1), angular.max(-1),
                          acceleration.max(-1), acceleration.mean(-1),
                          jaw[:,:,-1]-jaw[:,:,-steps], grip.min(-1), grip.max(-1)-grip[:,:,-1],
                          grip.std(-1), gj.mean(-1), gj.std(-1), gj.max(-1)-gj[:,:,-1],
                          gj[:,:,-1]-ref, residual.max(-1), residual.mean(-1),
                          residual[:,:,-1]-residual[:,:,0],
                          np.max(np.abs(np.diff(grip,axis=2)),axis=2),
                          np.min(src[:,:,sl],axis=-1)))
        for k in (1, 2, 3, 5):
            local = cos_change(wrist[0], wrist[k])
            context = cos_change(front[0], front[k])
            delta = wrist[0]-wrist[k]
            terms.extend((local, context, local-context, norm(delta),
                          np.mean(np.abs(delta),axis=-1),
                          local/(.01+norm(pos[:,:,-1]-pos[:,:,-1-5*k]))))
        return arr(np.stack(terms,-1))


def make_features(d):
    sensors = Sensors()
    return np.stack([sensors.step(*(d[k][:,t] for k in FIELDS))
                     for t in range(d["ids"].shape[1])], axis=1)


def pack_forest(forest):
    """Export only numeric tree arrays. No pickled sklearn estimators."""
    starts, rows = [], []
    offset=0
    for tree in forest.estimators_:
        t = tree.tree_
        starts.append(offset)
        leaf = t.children_left < 0
        left = np.where(leaf,np.arange(t.node_count),t.children_left) + offset
        right = np.where(leaf,np.arange(t.node_count),t.children_right) + offset
        frac = t.value[:,0,1]/t.value[:,0,:].sum(1)
        rows.append(np.stack((left,right,np.maximum(t.feature,0),t.threshold,frac),1))
        offset += t.node_count
    return np.array(starts,np.int32), np.concatenate(rows)


def predict_forest(x, starts, rows):
    """Evaluate the compact trees with sklearn's <= threshold convention."""
    child = rows[:,:2].astype(np.int32)
    feature = rows[:,2].astype(np.int32)
    cut = rows[:,3]
    pieces=[]
    for i in range(0, len(x), 1024):
        a = x[i:i+1024]
        idx = np.broadcast_to(starts,(len(a),len(starts)))
        batch = np.arange(len(a))[:,None]
        for _ in range(DEPTH):
            branch = a[batch,feature[idx]] > cut[idx]
            idx = child[idx,branch.astype(np.int32)]
        require(np.array_equal(child[idx,0],idx), "incomplete tree")
        pieces.append(rows[idx,4].mean(1))
    return np.concatenate(pieces) if pieces else np.empty(0)


def logits(x, weights, fold):
    raw=[]
    for j in range(3):
        key = f"f{fold}_{j}"
        p = predict_forest(x,weights[key+"_starts"],weights[key+"_trees"])
        raw.append(np.log((p+.01)/(1.01-p)))
    return np.stack(raw,-1)


def calibrated(logit, params):
    p = sigmoid(logit*params[:,0]+params[:,1])
    held = p[...,2]
    conditional = np.stack((np.minimum(p[...,0],p[...,1]),p[...,1]),-1)
    return conditional,held,conditional*held[...,None]


def calibrate(oof, active, risk, lost):
    params = np.stack([platt(oof[...,j][risk],lost[...,j][risk]) for j in range(2)] +
                      [platt(oof[...,2][active],risk[active])])
    conditional,held,joint = calibrated(oof,params)
    cuts=[]
    for j,h in enumerate(HORIZONS):
        valid=active & ((np.arange(20,590,5)+h)<=590)[None,:,None]
        cuts.append(threshold(joint[...,j][valid],lost[...,j][valid],int(FP_PER_EPISODE*len(active))))
    return params,np.array(cuts),conditional,held


def train(d, keys, out):
    from sklearn.ensemble import ExtraTreesClassifier
    import sklearn
    validate(d)
    require(len(d["seed"])==140 and len(keys)==FOLDS and
            np.array_equal(d["seed"][:70],d["seed"][70:]), "same regular/intervention training roots")
    x=make_features(d)
    active=d["ids"]>0
    require(np.array_equal(d["object_risk"][...,0],d["object_risk"][...,1]), "horizon support")
    held=d["object_risk"][...,1].astype(bool)
    lost=d["object_lost"].astype(bool)
    regular=np.broadcast_to((np.arange(len(active))<70)[:,None,None],active.shape)
    seen=np.zeros(len(active),int)
    oof=np.zeros((*active.shape,3))
    weights={}
    train_log=[]
    for fold,roots in enumerate(keys):
        val=np.isin(d["seed"],roots)
        seen+=val
        test=active & val[:,None,None]
        require(len(roots)==10 and int(val.sum())==20, "fold split")
        stats=[]
        for j in range(3):
            take=(held if j<2 else active) & ~val[:,None,None]
            y=(lost[...,j] if j<2 else held)[take]
            clean=regular[take]
            require(y.any() and not y.all(), "missing class")
            # Equal total weights for the two sources of positives when both
            # occur in a fold. No source tag enters the features or threshold.
            balance=np.ones(len(y))
            if j<2:
                groups=[y & clean, y & ~clean]
                present=[g for g in groups if g.any()]
                for g in present:
                    balance[g] = (~y).sum() / (len(present)*g.sum())
            model=ExtraTreesClassifier(n_estimators=TREES,max_depth=DEPTH,min_samples_leaf=LEAF,
                                       max_features="sqrt",random_state=SEED+fold*3+j,n_jobs=1)
            model.fit(x[take],y,sample_weight=balance)
            stats.append(dict(n=len(y),clean_pos=int((y&clean).sum()),altered_pos=int((y&~clean).sum())))
            key=f"f{fold}_{j}"
            starts,rows=pack_forest(model)
            weights[key+"_starts"]=starts
            weights[key+"_trees"]=rows
            probe=x[test][:256]
            np.testing.assert_allclose(predict_forest(probe,starts,rows),
                                       model.predict_proba(probe)[:,1],rtol=1e-10,atol=1e-10)
        oof[test]=logits(x[test],weights,fold)
        train_log.append(dict(excluded=roots,heads=stats))
    require((seen==1).all(),"fold leakage")
    params,cuts,cond,hold=calibrate(oof,active,held,lost)
    alarms=(cond*hold[...,None]>cuts)&active[...,None]
    calibration=score(d,cond,hold,alarms)
    require(all(calibration[str(h)]["active"]["fp_per_episode"]<=FP_PER_EPISODE for h in HORIZONS),
            "training calibration alert budget")
    with (out/"signal77.npz").open("xb") as stream:
        np.savez_compressed(stream,**weights,cal=params,cut=cuts,training_roots=d["seed"][:70])
    with (out/"oof77.npz").open("xb") as stream:
        np.savez_compressed(stream,logits=oof,alarms=alarms,ids=d["ids"],layout=d["seed"],
                            lost=lost,held=held)
    return dict(folds=train_log,platt=params.tolist(),threshold=cuts.tolist(),calibration=calibration,
                seed=SEED,trees=TREES,depth=DEPTH,leaf=LEAF,features=x.shape[-1],
                sklearn=sklearn.__version__,numpy=np.__version__)


class Signal77:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as z:
            self.w={k:z[k] for k in z.files}
        self.roots=set(self.w["training_roots"].tolist())
        require(len(self.roots)==70 and self.w["cut"].shape==(2,), "wrong alarm artifact")
        self.reset()

    def reset(self):
        self.sensors=Sensors()

    def estimate(self,x,ids):
        active=arr(ids)>0
        raw=np.zeros((*active.shape,3))
        a=x[active]
        for f in range(FOLDS):
            raw[active]+=logits(a,self.w,f)/FOLDS
        p,hold,joint=calibrated(raw,self.w["cal"])
        return p,hold,(joint>self.w["cut"])&active[...,None]

    def predict(self,robot,prev,ids,goals,views):
        """Streaming CPU [batch,arm,horizon] conditional probability and alert."""
        x=self.sensors.step(robot,prev,ids,goals,views)
        p,_,alarm=self.estimate(x,ids)
        return p,alarm


def panel(path,d,events,out,name,training=None,verify=False,prior=False):
    d=strip(d)
    validate(d)
    if prior:
        from hazard74 import Risk74,feature_batch
        import torch
        model=Risk74(path)
        p,held,alerts=[a.numpy() for a in model.estimate(feature_batch(d),torch.as_tensor(d["ids"]))]
    else:
        model=Signal77(path)
        require(not set(d["seed"])&model.roots,"training layout overlap")
        p,held,alerts=model.estimate(make_features(d),d["ids"])
    data=dict(layout=d["seed"],ids=d["ids"],loss=d["object_lost"],risk=d["object_risk"],
              probability=p,hold=held,alert=alerts)
    if training is not None:
        data["seed"]=np.asarray(training)
    raw=out/(name+".npz")
    if not verify:
        with raw.open("xb") as stream:
            np.savez_compressed(stream,**data)
    with np.load(raw,allow_pickle=False) as z:
        require(set(data)==set(z.files),"fields")
        for k,v in data.items():
            np.testing.assert_array_equal(z[k],v)
        labels=dict(seed=z["layout"],ids=z["ids"],object_lost=z["loss"],object_risk=z["risk"])
        metrics=score(labels,z["probability"],z["hold"],z["alert"],events)
    metrics["data_sha"]=digest(raw)
    metrics["model_sha"]=digest(path)
    metrics["target"]=bool(metrics["20"]["physical"]["warned"]>=1 and
                           metrics["20"]["active"]["fp_per_episode"]<=FP_PER_EPISODE)
    if training is not None:
        metrics["per_seed"]={}
        for seed in sorted(set(training)):
            take=np.asarray(training)==seed
            part=score({k:v[take] for k,v in labels.items()},p[take],held[take],alerts[take],
                       [e for e,m in zip(events,take) if m])["20"]
            metrics["per_seed"][str(seed)]=dict(risk=part["risk"],all_fp=part["active"]["fp"],
                                                 events=part["physical"]["events"],
                                                 warned=part["physical"]["warned"])
    return metrics


def strip(d):
    return {k:d[k] for k in (*FIELDS,"object_lost","object_risk","seed")}


def verified_json(summary,results,verify):
    if not verify:
        save(summary,results)
    require(results==read(summary),"changed alarm evidence")
    return results


def run(out,verify=False):
    import torch
    from hazard74 import train_sources,panels
    torch.set_num_threads(2)
    out=Path(out)
    summary=out/"summary77.json"
    model=out/"signal77.npz"
    if not verify:
        out.mkdir(parents=True,exist_ok=False)
    d,keys,roots=train_sources(False)
    validate(d)
    if not verify:
        fit=train(d,keys,out)
    else:
        fit=read(summary)["fit"]
        with np.load(out/"oof77.npz") as z:
            for k,key in (("layout","seed"),("ids","ids"),("lost","object_lost")):
                np.testing.assert_array_equal(z[k],d[key])
            np.testing.assert_array_equal(z["held"],d["object_risk"][...,1])
            params,cuts,cond,hold=calibrate(z["logits"],z["ids"]>0,z["held"],z["lost"])
            np.testing.assert_array_equal(params,np.array(fit["platt"]))
            np.testing.assert_array_equal(cuts,np.array(fit["threshold"]))
            np.testing.assert_array_equal((cond*hold[...,None]>cuts)&(z["ids"]>0)[...,None],z["alarms"])
            require(score(d,cond,hold,z["alarms"])==fit["calibration"],"changed OOF score")
        saved=Signal77(model)
        np.testing.assert_array_equal(params,saved.w["cal"])
        np.testing.assert_array_equal(cuts,saved.w["cut"])
    results={}
    for name,d,events,seeds in panels(False,True):
        require(not set(d["seed"])&roots,"held-out split overlap")
        row=panel(model,d,events,out,name,seeds,verify)
        t=row["20"]
        if name=="historical_split":
            require((t["risk"]["positives"],t["risk"]["n"],t["physical"]["events"])==(30,7730,11),
                    "historical denominator")
        results[name]=row
        print(name,t["risk"],"events",t["physical"]["warned"],"active FP per episode",
              t["active"]["fp_per_episode"],flush=True)
    return verified_json(summary,dict(fit=fit,results=results,model_sha=digest(model),
                         oof_sha=digest(out/"oof77.npz")),verify)


def records(jobs):
    """Only read explicitly supplied, already completed ten-slot Isaac jobs."""
    from predict69 import logged
    from schedule68 import finished
    items,ev,training,inputs=[],[],[],{}
    for j in jobs:
        require(j["run"] not in inputs and finished(j) and len(j["seeds"])==10,"incomplete or duplicate job")
        path=Path("runs")/j["run"]
        inputs[j["run"]]={k:digest(path/k) for k in ("deployed.npz","state.npz","config.json")}
        batch,events=logged(j)
        items.append(strip(dict(batch,seed=np.asarray(j["seeds"]))))
        ev.extend(events)
        training.extend([j["training"]]*len(events))
    require(items and len(items)==len(inputs),"empty jobs")
    d={k:np.concatenate([a[k] for a in items]) for k in items[0]}
    require(len(set(zip(d["seed"],training)))==len(training),"duplicate job rows")
    return d,ev,training,inputs


def evaluate_jobs(path,jobs,out,verify=False):
    out=Path(out)
    d,ev,training,inputs=records(jobs)
    if not verify:
        out.mkdir(parents=True,exist_ok=False)
    result=panel(Path(path),d,ev,out,"Signal77",training,verify)
    return verified_json(out/"summary_external.json",dict(inputs=inputs,results=result),verify)


def eval_all(jobs,out,verify=False):
    """Matched retrospective shadow evaluation. Never modify decisions or fit."""
    import torch
    torch.set_num_threads(2)
    jobs=sorted(jobs,key=lambda j:(j["training"],j["run"]))
    require(len(jobs)==25 and all(j["method"]=="Split" and "switch" not in j for j in jobs),
            "expected exactly 25 primary Split batches")
    d,events,training,inputs=records(jobs)
    unique=set(d["seed"].tolist())
    require(len(unique)==50 and set(training)==set(range(721,726)) and len(training)==250,
            "primary Split coverage")
    for t in sorted(set(training)):
        require(set(d["seed"][np.asarray(training)==t])==unique,"unpaired layouts")
    out=Path(out)
    paths={"Risk74":Path("runs/v055i_risk/hazard74.pt"),
           "More":Path("runs/v055i_more/hazard74.pt"),
           "Signal77":Path("runs/v055i_signal/signal77.npz")}
    require(not unique&Signal77(paths["Signal77"]).roots,"fresh data overlap")
    for name,path in paths.items():
        if name=="Signal77":
            meta=read(path.parent/"summary77.json")
            expected=meta["model_sha"]
        else:
            meta=read(path.parent/"summary74.json")
            expected=meta["files"]["hazard74.pt"]
        require(digest(path)==expected,"changed alarm model "+name)
    if not verify:
        out.mkdir(parents=True,exist_ok=False)
    results={name:panel(paths[name],d,events,out,name,training,verify,name!="Signal77") for name in NAMES}
    counts={(r["20"]["risk"]["positives"],r["20"]["physical"]["events"]) for r in results.values()}
    require(len(counts)==1,"different event denominators")
    return verified_json(out/"summary_fresh.json",dict(results=results,inputs=inputs,
                layouts=50,episodes=250,seeds=sorted(set(training)),
                scope="shadow alarms on identical physical trajectories, no control action"),verify)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--verify",action="store_true")
    a=parser.parse_args()
    run(a.out,a.verify)
