"""Train the three-action success and travel model on development data only.

From the project root:
    OPENBLAS_NUM_THREADS=1 python -B src/fitvalue56.py --self-test
    OPENBLAS_NUM_THREADS=1 python -B src/fitvalue56.py --data cache/v56/branches.jsonl
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import value56 as V


SEEDS = (601, 602, 603)
EPOCHS = 240
DIST_WEIGHT = .10
LR = .012


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
        f.write("\n")


def read_data(path):
    """Require one pair of speeds per layout, both in the same partition."""
    groups = {"train": [], "val": []}
    cells = set()
    partitions = {}
    with path.open(encoding="utf8") as f:
        for i, line in enumerate(f, 1):
            r = json.loads(line)
            if r.get("split") not in groups:
                raise ValueError(f"Development-only JSONL required at line {i}")
            s, a = r["seed"], r["A"]
            if type(s) is not int or type(a) is not int or a not in (7, 10):
                raise ValueError(f"Bad layout/speed at line {i}")
            if partitions.setdefault(s, r["split"]) != r["split"] or (s, a) in cells:
                raise ValueError(f"Overlapping or duplicate layout/speed at line {i}")
            cells.add((s, a))
            for k in V.ACTIONS:
                d = r["branches"][k]
                if (type(d["ok"]) is not bool or d["steps"] != V.steps(k, a)
                        or not np.isfinite(d["mm"]) or d["mm"] < 0.):
                    raise ValueError(f"Invalid {k} outcome at line {i}")
            groups[r["split"]].append(r)
    if len(cells) != 2 * len(partitions) or not all(groups.values()):
        raise ValueError("Each development layout needs both speeds and a unique partition")
    return tuple(sorted(group, key=lambda r: (r["seed"], r["A"])) for group in groups.values())


def arrays(rows):
    x = np.stack([V.features(r["first"], r["A"]) for r in rows])
    h = np.array([r["hidden"] for r in rows], float)
    if h.shape != (len(rows), V.HIDDEN) or not np.isfinite(h).all():
        raise ValueError("Missing 1024-dimensional actor features")

    def targets(k):
        return np.asarray([[r["branches"][a][k] for a in V.ACTIONS] for r in rows], float)

    return dict(x=x, h=h, ok=targets("ok"), mm=targets("mm"), steps=targets("steps"))


def projection(h):
    """Actor PCA on training data only. Small singular directions are damped."""
    center = h.mean(0)
    _, s, vt = np.linalg.svd(h - center, full_matrices=False)
    rank = min(V.RANK, int((s > 1e-8).sum()))
    axes = np.zeros((V.HIDDEN, V.RANK))
    if rank:
        directions = vt[:rank].T
        sign = np.sign(directions[np.abs(directions).argmax(0), np.arange(rank)])
        axes[:, :rank] = directions * sign * np.sqrt(len(h)) / np.maximum(s[:rank], .08 * s[0])
    return dict(center=center.tolist(), projection=axes.tolist(), rank=rank)


def shuffle_index(n, seed):
    """Derange whole training layouts while preserving both speed columns."""
    if n < 4 or n % 2:
        raise ValueError("At least two paired training layouts needed")
    order = np.random.default_rng(seed + 560000).permutation(n // 2)
    index = np.arange(n // 2)
    index[order] = np.roll(order, 1)
    return (2 * index[:, None] + [0, 1]).ravel()


def fit(train, pca, group, seed):
    """Full-batch Adam. All three variants share draws and network shapes."""
    x, h, ok, mm = (train[k] for k in ("x", "h", "ok", "mm"))
    scale = np.maximum(x.std(0), .005)
    scale[:5] = np.maximum(scale[:5], .08)
    mm_mean = mm.mean(0)
    mm_scale = np.maximum(mm.std(0), 20.)
    model = dict(version=V.VERSION, actions=list(V.ACTIONS), features=list(V.NAMES),
                 group=group, seed=seed, cost=V.COST, mean=x.mean(0).tolist(),
                 scale=scale.tolist(), mm_mean=mm_mean.tolist(), mm_scale=mm_scale.tolist())
    if group != "Obs":
        model.update(pca)
    if group == "Shuffle":
        # Training intervention only. Inference always uses this observation.
        index = shuffle_index(len(h), seed)
        h = h[index]
        model["shuffle_sha"] = hashlib.sha256(index.astype("<i8").tobytes()).hexdigest()
    z = V.normalize(model, x, h)
    y = (mm - mm_mean) / mm_scale
    rng = np.random.default_rng(seed)
    prior = (ok.sum(0) + .5) / (len(ok) + 1.)
    bias0 = np.r_[np.log(prior / (1. - prior)), np.zeros(3)]
    params = dict(w=rng.normal(0., .08, (z.shape[1], V.WIDTH)), b=np.zeros(V.WIDTH),
                  out=rng.normal(0., .04, (V.WIDTH, 6)), bias=bias0.copy(), skip=np.zeros((5, 6)))
    first = {k: np.zeros_like(v) for k, v in params.items()}
    second = {k: np.zeros_like(v) for k, v in params.items()}
    trace = []
    for it in range(1, EPOCHS + 1):
        layer, p, d = V.forward(params, z)
        if it == 1 or it % 60 == 0:
            trace.append(dict(epoch=it, bce=log_loss(ok, p),
                              standardized_mse=float(np.mean((d - y)**2))))
        # Equal weight for every fully observed state/action pair. Each
        # probability is Bernoulli, since multiple recoveries may succeed.
        delta = np.column_stack((p - ok, DIST_WEIGHT * (d - y))) / ok.size
        trunk = (delta @ params["out"].T) * (1. - layer**2)
        grads = dict(w=z.T @ trunk, b=trunk.sum(0), out=layer.T @ delta,
                     bias=delta.sum(0), skip=z[:, :5].T @ delta)
        for k, v in params.items():
            grad = grads[k] + (.002 if k == "skip" else .008) * (v - (bias0 if k == "bias" else 0.))
            first[k] = .9 * first[k] + .1 * grad
            second[k] = .999 * second[k] + .001 * grad**2
            v -= LR * (first[k] / (1. - .9**it)) / (np.sqrt(second[k] / (1. - .999**it)) + 1e-8)
    model.update({k: v.tolist() for k, v in params.items()})
    return model, trace


def log_loss(y, p):
    p = np.clip(p, 1e-10, 1. - 1e-10)
    return float(-np.mean(y * np.log(p) + (1. - y) * np.log1p(-p)))


def selected(data, choice):
    """Evaluate choices using the three recorded branch outcomes, before gating."""
    idx = np.arange(len(choice)), choice
    u = V.utility(data["ok"], data["steps"], data["mm"])
    return dict(n=len(choice), choices={k: int((choice == i).sum()) for i, k in enumerate(V.ACTIONS)},
                success=int(data["ok"][idx].sum()), mean_steps=float(data["steps"][idx].mean()),
                mean_mm=float(data["mm"][idx].mean()), mean_utility=float(u[idx].mean()),
                regret_to_hindsight=float(np.mean(u.max(1) - u[idx])))


def score(data, p, mm):
    ok, true_mm = data["ok"], data["mm"]
    choice = V.utility(p, data["steps"], mm).argmax(1)
    by_action = {}
    for i, k in enumerate(V.ACTIONS):
        by_action[k] = dict(n=len(p), ok=int(ok[:, i].sum()), mean_p=float(p[:, i].mean()),
                            brier=float(np.mean((p[:, i] - ok[:, i])**2)),
                            nll=log_loss(ok[:, i], p[:, i]),
                            mean_mm=float(true_mm[:, i].mean()), predicted_mm=float(mm[:, i].mean()),
                            mae_mm=float(np.abs(true_mm[:, i] - mm[:, i]).mean()))
    return dict(by_action=by_action, brier=float(np.mean((p - ok)**2)), nll=log_loss(ok, p),
                mae_mm=float(np.abs(true_mm - mm).mean()), selected=selected(data, choice)), choice


def evaluate(model, val, rows, decisions):
    p, mm = V.batch(model, val["x"], val["h"])
    metrics, choices = score(val, p, mm)
    for i, r in enumerate(rows):
        scores = V.predict(model, r["first"], r["hidden"], r["A"])
        for key, expected in (("p", p[i]), ("mm", mm[i]), ("steps", val["steps"][i])):
            np.testing.assert_allclose([scores[a][key] for a in V.ACTIONS], expected,
                                       rtol=1e-9, atol=1e-9)
        if V.choose(scores) != V.ACTIONS[choices[i]]:
            raise ValueError("Offline/deployment action mismatch")
        item = dict(seed=r["seed"], A=r["A"], group=model["group"], sd=model["seed"],
                    choice=V.choose(scores))
        for a in V.ACTIONS:
            item.update({f"{a}_{key}": value for key, value in scores[a].items()})
            item.update({f"{a}_actual_{key}": r["branches"][a][key] for key in ("ok", "mm")})
        decisions.append(item)
    fixed_mm = np.broadcast_to(model["mm_mean"], mm.shape)
    fixed_choice = V.utility(p, val["steps"], fixed_mm).argmax(1)
    metrics["train_mean_distance"] = dict(**selected(val, fixed_choice),
                                          changed=int((choices != fixed_choice).sum()))
    if model["group"] == "INTACT":
        at_mean = np.broadcast_to(model["center"], val["h"].shape)
        alt, changed = score(val, *V.batch(model, val["x"], at_mean))
        metrics["train_mean_hidden"] = dict(**alt, changed=int((choices != changed).sum()))
    return metrics


def run(data, weights, out):
    train_rows, val_rows = read_data(data)
    train, val = arrays(train_rows), arrays(val_rows)
    pca = projection(train["h"])
    weights.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    src = Path(__file__).resolve().parent
    cfg = dict(version=V.VERSION, actions=list(V.ACTIONS), groups=list(V.GROUPS), seeds=list(SEEDS),
               cost=V.COST, epochs=EPOCHS, width=V.WIDTH, rank=pca["rank"],
               distance_weight=DIST_WEIGHT, lr=LR, data_sha=digest(data),
               sizes=dict(train=len(train_rows), val=len(val_rows)),
               train_layouts=sorted({r["seed"] for r in train_rows}),
               val_layouts=sorted({r["seed"] for r in val_rows}),
               code={k: digest(src / k) for k in ("value56.py", "fitvalue56.py")},
               protocol="All development states, no hold gate. Independent BCE for three actions "
                        "plus half weighted standardized distance MSE. Shuffle deranges paired "
                        "training activations only. Validation choices are scored against recorded "
                        "branches. Hindsight uses outcomes unavailable to deployed policies.")
    prior = {k: train[k].mean(0) for k in ("ok", "mm")}
    null, _ = score(val, *(np.broadcast_to(prior[k], val[k].shape) for k in ("ok", "mm")))
    null["train_means"] = {k: dict(p=float(prior["ok"][i]), mm=float(prior["mm"][i]))
                           for i, k in enumerate(V.ACTIONS)}
    fixed = {a: selected(val, np.full(len(val_rows), i)) for i, a in enumerate(V.ACTIONS)}
    actual = V.utility(val["ok"], val["steps"], val["mm"])
    summary = dict(config=cfg, empirical=null, fixed=fixed, hindsight=selected(val, actual.argmax(1)),
                   metrics={})
    decisions = []
    for sd in SEEDS:
        for group in V.GROUPS:
            name = f"{group}_{sd}"
            model, trace = fit(train, pca, group, sd)
            path = weights / (name + ".json")
            save(path, model)
            loaded = json.loads(path.read_text(encoding="utf8"))
            validation = evaluate(loaded, val, val_rows, decisions)
            summary["metrics"][name] = dict(sha256=digest(path), trace=trace, validation=validation)
            print(name, validation["brier"], validation["mae_mm"], validation["selected"], flush=True)
    path = out / "validation.csv"
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    summary["validation_sha"] = digest(path)
    save(out / "summary.json", summary)
    print("FITVALUE56_DONE", len(train_rows), len(val_rows), flush=True)
    return summary


def self_test():
    """Synthetic checks only. No project data, weights or reports are opened."""
    from tempfile import TemporaryDirectory

    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Expected rejection")

    rows = []
    for layout in range(18):
        for a in (7, 10):
            h = np.zeros(V.HIDDEN)
            h[layout % 3] = 1.
            first = dict(prob=dict.fromkeys(V.CLASSES, .25), frames=np.zeros((10, 29)).tolist())
            branches = {k: dict(ok=i == layout % 3, steps=V.steps(k, a),
                                mm=float(50 + 600 * i + 20 * (layout % 3)))
                        for i, k in enumerate(V.ACTIONS)}
            rows.append(dict(seed=layout, A=a, split="train" if layout < 12 else "val",
                             hidden=h.tolist(), first=first, branches=branches))
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = root / "dev.jsonl"
        weights = root / "weights"

        def write(records):
            data.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf8")

        write([dict(rows[0], split="test")])
        reject(lambda: read_data(data))
        write([dict(rows[0], split="val")] + rows[1:])
        reject(lambda: read_data(data))
        write(rows + [rows[0]])
        reject(lambda: read_data(data))
        write(rows)
        s = run(data, weights, root / "out")
        assert len(s["metrics"]) == 9 and s["config"]["sizes"] == {"train": 24, "val": 12}
        assert s["metrics"]["INTACT_601"]["validation"]["selected"]["success"] == 12
        assert s["metrics"]["Obs_601"]["validation"]["selected"]["success"] == 4
        assert s["metrics"]["INTACT_601"]["validation"]["train_mean_hidden"]["changed"] > 0
        m = json.loads((weights / "INTACT_601.json").read_text(encoding="utf8"))
        train = arrays(rows[:24])
        replica, _ = fit(train, projection(train["h"]), "INTACT", 601)
        assert replica == m
        f, h = rows[0]["first"], rows[0]["hidden"]
        before = V.predict(m, f, h, 7)
        assert before == V.predict(m, dict(f, truth="slip", ok=False, seed=444, case="low"), h, 7)
        reject(lambda: V.predict(m, f, None, 7))
        reject(lambda: V.predict(m, f, h, 8))
        reject(lambda: V.predict(m, dict(f, frames=[]), h, 7))
        idx = shuffle_index(24, 601)
        assert np.all(idx != np.arange(24)) and np.all(idx % 2 == np.arange(24) % 2)
        assert np.all(idx[::2] + 1 == idx[1::2]) and len(set(idx)) == 24
        assert abs(V.utility(1., 250, 1000.) - .93) < 1e-10
        assert V.steps("search", 10) == 250 and V.steps("relocate", 7) == 235
    print("SELF_TEST_VALUE56_OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("cache/v56/branches.jsonl"))
    parser.add_argument("--weights", type=Path, default=Path("weights/v56"))
    parser.add_argument("--out", type=Path, default=Path("runs/v56_fit"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args.data, args.weights, args.out)
