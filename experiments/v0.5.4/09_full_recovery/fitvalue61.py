"""Fit six fixed-seed recovery models from fully executed six-way branches.

python -B src/fitvalue61.py data.jsonl NEW_OUTPUT_DIRECTORY
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import value61 as V


SEEDS = (6101, 6102, 6103)
EPOCHS, LR, L2 = 150, .015, .004
LOSS_WEIGHTS = (1., .5, .35, .15)
OUTCOMES = ("success", "piece", "count", "cost")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixed(x):
    """Indices 3:8 encode held, dip, empty, slip, unknown before the decision."""
    labels = x[:, 3:8]
    V.require(np.isin(labels, [0,1]).all() and np.all(labels.sum(1) == 1),
              "Expected a one-hot observation label at x[3:8]")
    return np.array([0,1,3,3,0])[labels.argmax(1)]


def load(path):
    pools = {"train":[], "val":[]}
    ids, layouts = set(), {}
    fields = ("seed", "id", "x", "actor", *OUTCOMES)
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            loc = f"line {line_no}"
            V.require(isinstance(row, dict) and row.get("split") in pools and row.keys() >= set(fields),
                      loc+" expected complete development records")
            seed, key, part = row["seed"], row["id"], row["split"]
            V.require(type(key) is str and key.strip() and key not in ids, loc+" invalid or repeated id")
            ids.add(key)
            V.require(type(seed) is int and layouts.setdefault(seed, part) == part,
                      loc+" invalid or overlapping layout")
            x = V.array(row["x"], (V.OBS,), loc+" x")
            actor = V.array(row["actor"], (V.ACTOR,), loc+" actor")
            whole, piece = (np.asarray(row[k]) for k in OUTCOMES[:2])
            for y in (whole, piece):
                V.require(y.shape == (V.N,) and y.dtype.kind in "biuf" and np.isin(y,[0,1]).all(),
                          loc+" expected six binary outcomes")
            count = V.array(row["count"], (V.N,), loc+" count")
            cost = V.array(row["cost"], (V.N,), loc+" cost")
            V.require(np.isin(count, [0,1,2,3]).all() and np.all(count >= 3*whole)
                      and np.all((piece <= count) & (count <= piece+2)), loc+" inconsistent final outcomes")
            V.require(np.all((cost >= 0) & (cost <= V.MAX_STEPS)), loc+" invalid action steps")
            pools[part].append((seed, key, x, actor, whole.astype(float), piece.astype(float), count, cost))
    V.require(all(pools.values()), "Expected nonempty training and validation pools")
    def pack(pool):
        rows = sorted(pool, key=lambda r:r[:2])
        data = dict(zip(fields, map(np.stack, zip(*rows))))
        fixed(data["x"])
        return data
    return pack(pools["train"]), pack(pools["val"])


def projection(h):
    """Training activations only, excluding the all-zero left-arm sentinel."""
    h = h[np.any(h != 0, axis=1)]
    center = h.mean(0) if len(h) else np.zeros(V.ACTOR)
    axes = np.zeros((V.ACTOR, V.RANK))
    if len(h) > 1:
        _, s, vt = np.linalg.svd(h-center, full_matrices=False)
        rank = min(V.RANK, int((s > max(1e-9, s[0]*1e-8)).sum()))
        if rank:
            basis = vt[:rank].T
            sign = np.sign(basis[np.abs(basis).argmax(0), np.arange(rank)])
            axes[:, :rank] = basis*sign*np.sqrt(len(h))/np.maximum(s[:rank], .10*s[0])
    return center, axes


def targets(data):
    y, t, n = (data[k] for k in OUTCOMES[:3])
    # Only failed episodes need conditional labels for partial completion.
    return np.stack((y, t, (n-t)/2.), 2), np.stack((np.ones_like(y), 1.-y, 1.-y), 2)


def objective(par, z, y, valid, cost_z):
    logits, estimate, h = V.forward(par, z)
    weights = valid*np.asarray(LOSS_WEIGHTS[:3])
    bce = np.logaddexp(0., logits)-y*logits
    d = (estimate-cost_z)*(par["cost_sd"] > 0)
    loss = (weights*bce).sum()/d.size + .5*LOSS_WEIGHTS[3]*np.mean(d*d)
    dy = (V.sigmoid(logits)-y)*weights*par["mask"]
    delta = np.concatenate([dy, LOSS_WEIGHTS[3]*d[:, :, None]], 2)/d.size
    dh = np.einsum("nao,awo->naw", delta, par["out"])*(1.-h*h)
    grad = dict(w=z.T @ dh.sum(1), embedding=dh.sum(0), out=np.einsum("naw,nao->awo", h, delta))
    for k in grad:
        loss += .5*L2*np.sum(par[k]**2)
        grad[k] += L2*par[k]
    return float(loss), grad


def fit(train, group, seed, pca=None):
    x, h, c = (train[k] for k in ("x","actor","cost"))
    V.require(len(x) and group in V.GROUPS, "Empty training set or unknown group")
    rng = np.random.default_rng(seed)
    center, axes = np.zeros(V.ACTOR), np.zeros((V.ACTOR,V.RANK))
    if group == "intact":
        center, axes = projection(h) if pca is None else pca
    y, valid = targets(train)
    # Missing and single-class targets remain at a finite smoothed prior.
    prior = ((valid*y).sum(0)+.5)/(valid.sum(0)+1.)
    varies = np.where(valid, y, -1.).max(0) > np.where(valid, y, 2.).min(0)
    par = dict(mean=x.mean(0), scale=np.maximum(x.std(0), 1e-5), center=center, axes=axes,
               prior=prior, mask=varies.astype(float), cost_mean=c.mean(0),
               cost_sd=np.where(np.ptp(c, axis=0) > 1e-8, np.maximum(c.std(0), 1.), 0.))
    for k, scale in (("w",.09), ("embedding",.05), ("out",.07)):
        par[k] = rng.normal(0., scale, V.SHAPES[k])
    z = V.inputs(group, par, x, h)
    cost_z = (c-par["cost_mean"])/np.maximum(1., par["cost_sd"])
    m, v, trace = {}, {}, []
    for epoch in range(1, EPOCHS+1):
        loss, grad = objective(par, z, y, valid, cost_z)
        V.require(np.isfinite(loss), "Nonfinite training loss")
        if epoch in (1, 25, 75, EPOCHS):
            trace.append(dict(epoch=epoch, loss=loss))
        for k,g in grad.items():
            m[k] = .9*m.get(k,0)+.1*g
            v[k] = .999*v.get(k,0)+.001*g*g
            par[k] -= LR*(m[k]/(1.-.9**epoch))/(np.sqrt(v[k]/(1.-.999**epoch))+1e-8)
    return par, trace


def observed(data):
    return V.utility(*(data[k] for k in OUTCOMES))


def by_layout(data, values):
    return np.array([values[data["seed"] == s].mean() for s in np.unique(data["seed"])])


def evaluate(data, actions):
    ix = np.arange(len(actions)), actions
    y, t, n, c = (data[k][ix] for k in OUTCOMES)
    u = observed(data)
    return dict(n=len(actions), layouts=len(np.unique(data["seed"])), successes=int(y.sum()),
                rate=float(y.mean()), layout_rate=float(by_layout(data,y).mean()),
                piece_successes=int(t.sum()), mean_count=float(n.mean()), mean_steps=float(c.mean()),
                mean_utility=float(u[ix].mean()), mean_regret=float((u.max(1)-u[ix]).mean()),
                counts={a:int((actions == i).sum()) for i,a in enumerate(V.ACTIONS)})


def paired(data, a, b):
    ix = np.arange(len(a))
    def diff(v):
        return v[ix,a] - v[ix,b]
    d = diff(data["success"])
    return dict(changed=int((a != b).sum()), wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                ties=int((d == 0).sum()), delta_rate=float(d.mean()),
                delta_layout_rate=float(by_layout(data,d).mean()),
                delta_piece=float(diff(data["piece"]).mean()), delta_count=float(diff(data["count"]).mean()),
                delta_steps=float(diff(data["cost"]).mean()), delta_utility=float(diff(observed(data)).mean()))


def errors(data, pred):
    y,t,n,c = (data[k] for k in OUTCOMES)
    p,b,r,h = pred
    return dict(brier=float(np.mean((p-y)**2)), piece_brier=float(np.mean((b-t)**2)),
                count_mae=float(abs(r-n).mean()), cost_mae=float(abs(h-c).mean()))


def run(path, out):
    path, out = Path(path), Path(out)
    train, val = load(path)
    out.mkdir(exist_ok=False, parents=True)
    pca = projection(train["actor"])
    cfg = dict(version=V.VERSION, actions=V.ACTIONS, seeds=SEEDS, epochs=EPOCHS, lr=LR, l2=L2,
               loss_weights=LOSS_WEIGHTS, width=V.WIDTH, rank=V.RANK, features=V.OBS, actor_dim=V.ACTOR,
               effective_rank=int(np.count_nonzero(np.any(pca[1]!=0, axis=0))),
               scoring=V.SCORING, data_sha256=sha(path),
               code={k:sha(Path(__file__).with_name(k)) for k in ("value61.py","fitvalue61.py")},
               protocol="Full-batch Adam. Whole-task BCE, conditional target and other piece fraction "
               "BCE on failed episodes, standardized step MSE. Train-only normalization and PCA. "
               "Fixed epochs, no validation selection. Brier and MAE use all six outcomes per state. "
               "First maximum wins. Paired outcomes count states. Layout rates average within layout first. "
               "Seed averages reuse the same validation states and do not increase sample size.")
    info = {k:dict(n=len(d["x"]), seeds=np.unique(d["seed"]).tolist(),
                   actor_present=int(np.any(d["actor"] != 0,axis=1).sum()),
                   successes=d["success"].sum(0).astype(int).tolist(),
                   piece_successes=d["piece"].sum(0).astype(int).tolist(),
                   mean_count=d["count"].mean(0).tolist(), mean_cost=d["cost"].mean(0).tolist())
            for k,d in (("train", train), ("val", val))}
    x,h = val["x"], val["actor"]
    const = [train[k].mean(0) for k in OUTCOMES]
    choices = dict(fixed=fixed(x), constant=np.full(len(x), V.utility(*const).argmax()),
                   hindsight=observed(val).argmax(1))
    report = dict(config=cfg, data=info, metrics={}, paired={}, seed_means={},
                  always={a:evaluate(val, np.full(len(x),i)) for i,a in enumerate(V.ACTIONS)},
                  **{k:evaluate(val,v) for k,v in choices.items()})
    report["constant"].update(errors(val,const))
    for seed in SEEDS:
        for group in V.GROUPS:
            key = f"{group}_{seed}"
            par, trace = fit(train, group, seed, pca)
            dest = out/(key+".npz")
            np.savez_compressed(dest, version=V.VERSION, actions=V.ACTIONS, group=group, seed=seed,
                                scoring=V.SCORING, max_steps=V.MAX_STEPS, **par)
            model = V.Value61(dest)
            *pred, scores = model.batch(x,h)
            choice = choices[key] = scores.argmax(1)
            for xi, hi, i in zip(x,h,choice):
                V.require(model.predict(xi,hi)["action"] == i, "Single and batched actions disagree")
            metrics = dict(selected=evaluate(val, choice), trace=trace, sha256=sha(dest), **errors(val,pred))
            metrics["vs_fixed"] = paired(val, choice, choices["fixed"])
            if group == "intact":
                zero = model.batch(x, np.zeros_like(h))[-1].argmax(1)
                metrics["zero_actor"] = dict(selected=evaluate(val,zero), intact_vs_zero=paired(val,choice,zero))
                report["paired"][str(seed)] = paired(val,choice,choices[f"obs_{seed}"])
            report["metrics"][key] = metrics
            print(key, metrics["selected"], "Brier", metrics["brier"])
    for group in V.GROUPS:
        ms = [report["metrics"][f"{group}_{s}"] for s in SEEDS]
        report["seed_means"][group] = {
            k:float(np.mean([m["selected"][k] for m in ms]))
            for k in ("successes","rate","layout_rate","piece_successes","mean_count","mean_steps","mean_utility")}
        report["seed_means"][group].update({k:float(np.mean([m[k] for m in ms]))
                                          for k in ("brier","piece_brier","count_mae","cost_mae")})
    report["decisions"] = [dict(id=str(key), seed=int(s), **{k:int(a[i]) for k,a in choices.items()})
                           for i,(key,s) in enumerate(zip(val["id"], val["seed"]))]
    with (out/"summary.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.jsonl, args.out)
