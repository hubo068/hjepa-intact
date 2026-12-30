"""Train-only calibration and event accounting for the causal risk branch."""
import numpy as np

HORIZONS = (5, 20)
COLORS = ("red", "yellow", "green")
DECISIONS = np.arange(20, 590, 5)
FP_PER_EPISODE = 1.


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sigmoid(x):
    return 1/(1 + np.exp(-np.clip(np.asarray(x, float), -60, 60)))


def platt(x, y):
    """Fit regularized monotone logistic calibration on out-of-fold logits."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    require(x.shape == y.shape and np.isfinite(x).all() and 0 < y.sum() < len(y), "training support")
    # Allow a weak positive slope even on near-uninformative five-step scores.
    log_prior = np.log(y.mean()/(1 - y.mean()))
    a = np.stack((x, np.ones_like(x)), -1)
    b = np.array([0., log_prior])
    for _ in range(30):
        p = sigmoid(a @ b)
        grad = a.T @ (p-y) + b*np.array([1., 0.])
        hessian = (a.T*(p*(1-p))) @ a + np.diag([1., 1.e-8])
        step = np.linalg.solve(hessian, grad)
        b -= step / max(1., abs(step).max())
        if b[0] < 1.e-3:
            # With constrained slope, only the intercept needs fitting.
            b[:] = [1.e-3, log_prior]
            for _ in range(8):
                p = sigmoid(a @ b)
                b[1] -= (p-y).sum() / (p*(1-p)).sum()
            break
        if abs(step).max() < 1.e-8:
            break
    require(np.isfinite(b).all(), "invalid calibration")
    return b


def threshold(scores, y, allowed):
    """Largest permitted false count in the training split. Ties are conservative."""
    negatives = np.asarray(scores)[~np.asarray(y, bool)]
    require(len(negatives)>allowed>=0 and np.isfinite(negatives).all(), "FP budget")
    # Strict >, including when scores tie.
    return float(np.sort(negatives)[-1-int(allowed)])


def validate(d):
    shape = (len(d["seed"]), len(DECISIONS), 2)
    ids, r, y = d["ids"], d["object_risk"], d["object_lost"]
    require(ids.shape==shape and r.shape==y.shape==shape+(2,), "label shape")
    require(np.isin(r, (0,1)).all() and np.isin(y, (0,1)).all(), "invalid labels")
    require((y <= r).all() and (r <= (ids>0)[...,None]).all(), "label coverage")
    for j,h in enumerate(HORIZONS):
        require(not r[:,DECISIONS+h>590,:,j].any(), "future unavailable")
    both = (r[...,0]>0) & (r[...,1]>0)
    require((y[...,0][both] <= y[...,1][both]).all(), "inconsistent horizons")


def confusion(y, p, hit, mask):
    y, p, hit = (np.asarray(x)[mask] for x in (y,p,hit))
    require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(), "bad probability")
    pos = int(y.sum())
    tp = int((hit & y).sum())
    fp = int(hit.sum()) - tp
    return dict(n=len(y), positives=pos, tp=tp, fp=fp, fn=pos-tp, tn=len(y)-pos-fp,
                recall=tp/pos if pos else None, precision=tp/(tp+fp) if tp+fp else None,
                brier=float(((p-y)**2).mean()) if len(y) else None)


def by_event(ids, y, pred, events, horizon):
    """Every confirmed closed separation, including those with no valid at-risk window.

    Assign a positive to the first subsequent confirmed loss for the same
    colour. No matching across arms, demonstrations or repeated grasps.
    """
    require(len(ids)==len(events), "event cohort")
    evidence=[]
    for i,ev in enumerate(events):
        require(set(ev)==set(COLORS), "physical event fields")
        seen = np.zeros_like(y[i])
        for c, color in enumerate(COLORS):
            arm=int(c!=1)
            active=(ids[i,:,arm]-1)//54 == c
            previous=0
            for step in ev[color]:
                require(previous < step <= 590, "repeated or invalid separation")
                lead=step-DECISIONS
                m=active & y[i,:,arm] & (DECISIONS>=previous) & (lead>0) & (lead<=horizon)
                seen[m,arm]=True
                detected=lead[m & pred[i,:,arm]]
                evidence.append(dict(episode=i,color=color,step=int(step),positive_windows=int(m.sum()),
                                     first_lead=int(detected.max()) if len(detected) else None))
                previous=step
        require(np.array_equal(y[i],seen), "lost window not attributable to physical event")
    leads=[e["first_lead"] for e in evidence if e["first_lead"] is not None]
    return dict(events=len(evidence),coverable=sum(r["positive_windows"]>0 for r in evidence),
                warned=len(leads),missed=len(evidence)-len(leads),
                median_lead_steps=float(np.median(leads)) if leads else None, records=evidence)


def score(d, conditional, held, alerts, events=None):
    validate(d)
    n = len(d["seed"])
    require(conditional.shape==alerts.shape==d["object_risk"].shape and
            held.shape==d["ids"].shape, "score dimensions")
    out=dict(episodes=n,layouts=len(np.unique(d["seed"])))
    for j,h in enumerate(HORIZONS):
        valid=(d["ids"]>0) & (DECISIONS[None,:,None]+h<=590)
        risk=d["object_risk"][...,j].astype(bool)
        y=d["object_lost"][...,j].astype(bool)
        p, hit=conditional[...,j], alerts[...,j].astype(bool)
        # Only the evaluator can restrict to a physically proven hold.
        truth=confusion(y,p,hit,risk)
        all_active=confusion(y,p*held,hit,valid)
        all_active["fp_per_episode"]=all_active["fp"]/n
        out[str(h)]=dict(risk=truth,active=all_active,half=confusion(y,p,p>=.5,risk))
        if events is not None:
            out[str(h)]["physical"]=by_event(d["ids"],y,hit,events,h)
    return out
