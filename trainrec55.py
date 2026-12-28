"""CPU recovery-policy experiment. Run from the A10 project root.

Only the expert action inferred from the physical label is a training target.
Observed recovery results are descriptive. They do not provide counterfactual
outcomes for unchosen actions. No test data or test-time code is loaded here.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

import recovery55 as rec


DATA = Path("cache/v53b/recovery.json")
OUT = Path("runs/v53b_recovery")
WEIGHTS = Path("weights/v53b")
SEEDS = (601, 602, 603)
STEPS = 240
EXPERT = dict(held="accept", miss="relocate", descent="lift", slip="search")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=1, allow_nan=False)
        f.write("\n")


def split(rows):
    if not rows or any(r["split"] not in ("train", "val") for r in rows):
        raise ValueError("Only development layouts may enter the recovery fit")
    tr, va = ([r for r in rows if r["split"] == key] for key in ("train", "val"))
    if not tr or not va or {r["seed"] for r in tr} & {r["seed"] for r in va}:
        raise ValueError("Require nonempty, disjoint train and validation layouts")
    return tr, va


def arrays(rows):
    x = np.stack([rec.features(r["probs"], r["frames"]) for r in rows])
    h = np.asarray([r["hidden"] for r in rows], float)
    if h.shape != (len(rows), rec.HIDDEN) or not np.isfinite(h).all():
        raise ValueError("Missing or invalid decision-frame activations")
    y = np.array([rec.ACTIONS.index(EXPERT[r["truth"]]) for r in rows])
    layout = np.array([r["seed"] for r in rows])
    return x, h, y, layout


def projection(h):
    """Train-only PCA with a scale floor. Pad missing directions with zeros."""
    center = h.mean(0)
    centered = h - center
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    dim = min(rec.RANK, int((s > 1e-8).sum()))
    basis = np.zeros((rec.HIDDEN, rec.RANK))
    if dim:
        axes = vt[:dim].T
        sign = np.sign(axes[np.abs(axes).argmax(0), np.arange(dim)])
        basis[:, :dim] = axes * sign * np.sqrt(len(h)) / np.maximum(s[:dim], s[0] * .08)
    return dict(center=center.tolist(), projection=basis.tolist(), rank=dim)


def fit(data, group, seed, pca=None):
    x, h, y, layout = data
    scale = np.maximum(x.std(0), .005)
    scale[:4] = np.maximum(scale[:4], .08)
    model = dict(version=rec.VERSION, group=group, seed=seed, features=list(rec.NAMES),
                 actions=list(rec.ACTIONS), mean=x.mean(0).tolist(), scale=scale.tolist())
    if group == "Joint":
        model.update(projection(h) if pca is None else pca)
    u = rec.inputs(model, x, h)
    hot = np.eye(len(rec.ACTIONS))[y]
    # Equal base weight per layout, then damped inverse frequency per action.
    _, idx, n = np.unique(layout, return_inverse=True, return_counts=True)
    weight = 1. / n[idx.reshape(-1)]
    freq = weight @ hot
    weight /= np.sqrt(freq[y])
    weight /= weight.sum()
    # Identical initialization, optimizer and data in Obs and Joint. Obs
    # receives a constant zero block in place of the actor representation.
    rng = np.random.default_rng(seed)
    params = dict(w=rng.normal(0., .08, (u.shape[1], rec.WIDTH)),
                  b=np.zeros(rec.WIDTH), out=rng.normal(0., .04, (rec.WIDTH, 4)),
                  bias=np.zeros(4), skip=np.zeros((4, 4)))
    first = {k: np.zeros_like(v) for k, v in params.items()}
    second = {k: np.zeros_like(v) for k, v in params.items()}
    losses = []
    for step in range(1, STEPS + 1):
        layer, p = rec.forward(params, u)
        if step == 1 or step % 60 == 0:
            losses.append(float(-weight @ np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))
        d = (p - hot) * weight[:, None]
        g = (d @ params["out"].T) * (1. - layer**2)
        grads = dict(w=u.T @ g, b=g.sum(0), out=layer.T @ d,
                     bias=d.sum(0), skip=u[:, :4].T @ d)
        for k, v in params.items():
            # The learned verifier readout is regularized less than the
            # high-dimensional visual/activation branch. No fixed mapping.
            grad = grads[k] + (.002 if k == "skip" else .01) * v
            first[k] = .9 * first[k] + .1 * grad
            second[k] = .999 * second[k] + .001 * grad**2
            v -= .012 * (first[k] / (1. - .9**step)) / (
                np.sqrt(second[k] / (1. - .999**step)) + 1e-8)
    model.update({k: v.tolist() for k, v in params.items()})
    model.update(steps=STEPS, counts=hot.sum(0).astype(int).tolist(), train_nll=losses)
    return model


def metrics(rows, y, chosen):
    matrix = np.zeros((4, 4), int)
    np.add.at(matrix, (y, chosen), 1)
    totals = matrix.sum(1)
    recalls = np.diag(matrix) / np.maximum(1, totals)
    strict = np.array([bool(r["ok"]) for r in rows])
    accept = chosen == rec.ACTIONS.index("accept")
    matched = [r for r, a in zip(rows, chosen) if r.get("action") == rec.ACTIONS[a]
               and a != rec.ACTIONS.index("accept") and r.get("recovered") is not None]
    return dict(n=len(rows), confusion=matrix.tolist(), accuracy=float((y == chosen).mean()),
                balanced_present=float(recalls[totals > 0].mean()),
                recall={k: float(v) if n else None for k, v, n in zip(rec.ACTIONS, recalls, totals)},
                false_accept_by_status=int(matrix[1:, 0].sum()),
                false_accept_by_strict=int((~strict & accept).sum()),
                extra_recovery_by_strict=int((strict & ~accept).sum()),
                observed_nonaccept_matches=len(matched),
                successes_on_observed_matches=sum(bool(r["recovered"]) for r in matched))


def evaluate(model, data, rows, predictions, name):
    x, h, y, _ = data
    scores = rec.forward(model, rec.inputs(model, x, h))[1]
    # Exercise JSON-compatible online interface against batch training code.
    for i, r in enumerate(rows):
        online = rec.predict(model, r["probs"], r["frames"], r["hidden"])
        np.testing.assert_allclose(list(online.values()), scores[i], atol=1e-10, rtol=1e-9)
    chosen = scores.argmax(1)
    result = metrics(rows, y, chosen)
    for row, a in zip(predictions, chosen):
        row[name] = rec.ACTIONS[a]
    if model["group"] == "Joint":
        for intervention, fixed in (("raw_zero", np.zeros_like(h)),
                                    ("train_mean", np.broadcast_to(model["center"], h.shape))):
            change = rec.forward(model, rec.inputs(model, x, fixed))[1]
            ablated = change.argmax(1)
            result[intervention] = dict(**metrics(rows, y, ablated),
                decisions_changed=int((ablated != chosen).sum()),
                mean_total_variation=float(np.abs(scores - change).sum(1).mean() / 2))
            for row, a in zip(predictions, ablated):
                row[name + "_" + intervention] = rec.ACTIONS[a]
    return result


def main():
    tr, va = split(json.loads(DATA.read_text(encoding="utf8")))
    train, val = arrays(tr), arrays(va)
    pca = projection(train[1])
    source = Path(__file__).resolve().parent
    config = dict(version=rec.VERSION, seeds=list(SEEDS), steps=STEPS, actions=list(rec.ACTIONS),
                  supervision=EXPERT, input_sha=sha(DATA), width=rec.WIDTH, rank=pca["rank"],
                  train_layouts=sorted({r["seed"] for r in tr}),
                  val_layouts=sorted({r["seed"] for r in va}),
                  code={k: sha(source / k) for k in ("trainrec55.py", "recovery55.py")},
                  interpretation="Agreement with an expert mapping. Execution outcomes are only "
                  "available for the logged actions. Raw zero is out of distribution. The "
                  "train-mean intervention zeros the centered actor channels. No test layouts.")
    summary = dict(config=config, metrics={})
    predicted = [dict(index=i, seed=r["seed"], truth=r["truth"], strict=r["ok"],
                      expert=EXPERT[r["truth"]], logged=r.get("action"),
                      outcome=r.get("recovered")) for i, r in enumerate(va)]
    baseline = np.array([rec.ACTIONS.index(EXPERT[rec.CLASSES[i]]) for i in val[0][:, :4].argmax(1)])
    summary["verifier_mapping"] = metrics(va, val[2], baseline)
    for row, a in zip(predicted, baseline):
        row["verifier_mapping"] = rec.ACTIONS[a]
    OUT.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for group in ("Obs", "Joint"):
            model = fit(train, group, seed, pca)
            name = f"{group}_{seed}"
            dest = WEIGHTS / (name + ".json")
            write(dest, model)
            saved = json.loads(dest.read_text(encoding="utf8"))
            validation = evaluate(saved, val, va, predicted, name)
            train_actions = rec.forward(saved, rec.inputs(saved, *train[:2]))[1].argmax(1)
            summary["metrics"][name] = dict(sha256=sha(dest), train=metrics(tr, train[2], train_actions),
                                             validation=validation, train_nll=saved["train_nll"])
            print(name, "validation", validation["accuracy"], validation["balanced_present"], flush=True)
    path = OUT / "validation.csv"
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(predicted[0]))
        writer.writeheader()
        writer.writerows(predicted)
    summary["validation_sha"] = sha(path)
    write(OUT / "summary.json", summary)
    print("TRAINREC55_DONE", len(tr), len(va), flush=True)


if __name__ == "__main__":
    main()
