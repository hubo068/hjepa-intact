"""Fit a small logistic recovery head from existing v044 physical rollouts only."""
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from scipy.special import expit

from worker45 import HEAD, SENSORS, ACTOR, actor, features, logits, tcp

RUNS = HEAD.parent.parent
PROBLEMS = (49270, 58570, 69676)
COLORS = ('red', 'yellow', 'green')
THRESHOLD = .50


def label(row):
    """Assign supervision from simultaneous object centres, regardless of hue."""
    arm = np.array(row['obs']).reshape(2, 7)[row['arm']]
    pad = tcp(arm)
    centers = []
    for c in COLORS:
        obj = row['objects'][c+'_brick']
        centers.append(np.array(obj[:3]) + Rotation.from_quat(obj[3:7]).apply([0., 0., .020]))
    centers = np.array(centers)
    d = np.linalg.norm(centers-pad, axis=1)
    h = centers[:, 2] + .220
    held = (d <= .040) & (h >= .018)
    return int(not held.any()), d, h


def samples(root, missing):
    if not root.name.startswith('v044_'):
        raise ValueError('expected a v044 source')
    cfg = json.loads((root/'config.json').read_text())
    prev, homes = {}, {}
    with (root/'trace.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line)
            i, q = r['i'], r['q']
            last = prev.get(i)
            prev[i] = r
            if q == 0:
                homes[i] = np.array(r['obs'])
                continue
            if last is None or last['q'] != q-1:
                raise ValueError(f'discontinuous trace {root.name} {i} {q}')
            # Stage refers to the command ABOUT TO BE SENT. Carry feedback is
            # observed one packet later, including before the first lower packet.
            if any(e['kind']=='grasp' for e in r['events']):
                phase = 'grasp'
            elif last['stage'] == 'carry':
                phase = 'carry'
            else:
                continue
            paths = [root/f'{i}_{q:03}_{j}.jpg' for j in range(3)]
            if not all(p.is_file() for p in paths):
                missing[phase] += 1
                continue
            arm = r['arm']
            if last['arm'] != arm:
                raise ValueError('arm changed between candidate and feedback')
            g = 7*arm + 6
            gap = r['obs'][g]-last['sent'][-1][g]
            y, d, h = label(r)
            meta = dict(run=root.name, i=i, q=q, seed=cfg['seeds'][i], case=cfg['cases'][i],
                        arm=arm, phase=phase, recover=y, gap=gap,
                        distance_mm=(d*1000).tolist(), lift_mm=(h*1000).tolist())
            yield meta, paths, (r['obs'], homes[i], arm, gap, phase, r['wrist'][arm])


def fit(x, y, seeds):
    # Repeated perturbations of one layout are correlated. Reduce their weight
    # within each class and give the two classes equal total training weight.
    if set(y) != {0, 1}:
        raise ValueError('training fold needs both classes')
    counts = Counter(zip(seeds, y))
    weights = np.array([1./np.sqrt(counts[k]) for k in zip(seeds, y)])
    for cls in (0, 1):
        weights[y == cls] *= .5/weights[y == cls].sum()
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-6] = 1.
    z = np.clip((x-mean)/scale, -4., 4.)
    def loss(t):
        logit = z @ t[:-1] + t[-1]
        err = weights*(expit(logit)-y)
        value = weights @ (np.logaddexp(0., logit)-y*logit) + .005*t[:-1]@t[:-1]
        return value, np.r_[z.T @ err + .01*t[:-1], err.sum()]
    opt = minimize(loss, np.zeros(z.shape[1]+1), jac=True, method='L-BFGS-B')
    if not opt.success:
        raise RuntimeError(str(opt.message))
    return dict(mean=mean, scale=scale, coef=opt.x[:-1], bias=opt.x[-1], threshold=THRESHOLD)


def counts(y, prob):
    pred = prob >= THRESHOLD
    pos = y == 1
    tp, fp = int(sum(pred & pos)), int(sum(pred & ~pos))
    tn, fn = int(sum(~pred & ~pos)), int(sum(~pred & pos))
    return dict(n=len(y), tp=tp, fp=fp, tn=tn, fn=fn,
                recall=tp/(tp+fn) if tp+fn else None,
                false_alarm_rate=fp/(fp+tn) if fp+tn else None,
                precision=tp/(tp+fp) if tp+fp else None)


def heldout(x, y, seeds, groups):
    out = np.full(len(y), np.nan)
    for group in groups:
        test = np.isin(seeds, group)
        if not test.any():
            continue
        train = ~test
        head = fit(x[train], y[train], seeds[train])
        out[test] = expit(logits(head, x[test]))
    return out


def evaluate(rows, out):
    x = np.array([r['features'] for r in rows])
    y = np.array([r['recover'] for r in rows])
    seeds = np.array([r['seed'] for r in rows])
    keys = np.unique(seeds).tolist()
    info = {}
    for name, xx in [('sensors', x[:, :len(SENSORS)]), ('intact', x)]:
        pred = heldout(xx, y, seeds, [[s] for s in keys])
        old = heldout(xx, y, seeds, [PROBLEMS])
        if not np.isfinite(pred).all():
            raise ValueError('incomplete out-of-fold predictions')
        for r, p, q in zip(rows, pred, old):
            r[name+'_oof'] = float(p)
            if np.isfinite(q):
                r[name+'_problem_holdout'] = float(q)
        subsets = {}
        for key in ('grasp', 'carry', 'weak', 'wrong', 'blind_retry', 'miss'):
            mask = np.array([key in (r['phase'], r['case']) for r in rows])
            subsets[key] = counts(y[mask], pred[mask])
        by_seed = {s:counts(y[seeds==s], pred[seeds==s]) for s in keys}
        problems = {s:counts(y[seeds==s], old[seeds==s]) for s in PROBLEMS}
        head = fit(xx, y, seeds)
        names = (SENSORS+ACTOR)[:xx.shape[1]]
        np.savez(out/('head.npz' if name == 'intact' else 'sensors.npz'), names=np.asarray(names), **head)
        info[name] = dict(oof=counts(y, pred), subsets=subsets, by_seed=by_seed,
                          problems_joint_holdout=problems,
                          coefficients=dict(zip(names, head['coef'].tolist())))
        print(name, info[name]['oof'], 'problem seeds', problems, flush=True)
    return info


def main():
    cv2.setNumThreads(1)
    out = HEAD.parent
    out.mkdir(exist_ok=True)
    if (out/'head.npz').exists():
        raise FileExistsError('head already exists')
    live = actor()
    rows, missing = [], Counter()
    for cfg in sorted(RUNS.glob('v044_*/config.json')):
        root = cfg.parent
        if not (root/'trace.jsonl').exists() or not (root/'results.json').exists():
            continue
        start = len(rows)
        for meta, paths, args in samples(root, missing):
            images = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in paths]
            feat = features(live, images, *args)
            rows.append(dict(**meta, features=feat.tolist()))
        print(root.name, len(rows)-start, 'samples', flush=True)
    stats = evaluate(rows, out)
    with (out/'samples.jsonl').open('w') as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)
    summary = dict(samples=len(rows), missed_images=dict(missing),
                   seeds=sorted(set(r['seed'] for r in rows)), threshold=THRESHOLD,
                   label='Recover if no brick centre within 40 mm of active pad and >=18 mm above resting centre at this instant.',
                   evaluation='Leave one seed out, plus separate joint holdout of 49270/58570/69676. Deployment refits all v044 samples.',
                   caveat='Selected recorded frames. Shared trajectories. Class-weighted scores are not calibrated probabilities.',
                   **stats)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print('TRAIN45', len(rows), 'missing', dict(missing), flush=True)


if __name__ == '__main__':
    main()
