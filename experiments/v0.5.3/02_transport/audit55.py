"""Independent analysis of held-out V0.5.3 supplementary Isaac Sim trials.

All physical labels in this module are computed offline. A layout, including
all its approach speeds, initialization seeds and interventions, is one unit
for comparison. No learned component imports this code.
"""
import argparse
from collections import Counter, defaultdict
import json
from math import lcm
from pathlib import Path

import numpy as np

from audit53 import exact_flip, holm, load, require, settled
from audit54 import CLASSES, digest, measure, merge, save_rows, verifier
from score51 import COLORS, HEIGHT, HOLD, RADIUS, _tcp
import verifier54
import audit54
import verifier55
import recovery55


DRAWS = 20_000
BOOT_SEED = 550001
PLAN = Path('logs/v53b_plan.json')
OUT = Path('runs/v53b_report')
DEV = Path('runs/v53b_dev_report')
PILOT = Path('runs/v53b_pilot_report')
LABELS = ('Joint', 'Obs', 'Fixed', 'Head', 'BC', 'Mean')
SPEEDS = (7, 10)
SEEDS = (601, 602, 603)
CASES = ('clean', 'offset', 'high', 'edge', 'low', 'late')
ACTIONS = ('accept', 'lift', 'relocate', 'search')
EXPERT = dict(held='accept', miss='relocate', descent='lift', slip='search')


def panel(plan, split):
    """Check the planned target, slot, offsets and pairing before reading logs."""
    require(split in ('dev', 'test'), 'Invalid split')
    parts = plan['split']
    ids = parts['test'] if split == 'test' else parts['train'] + parts['val']
    all_ids = parts['train'] + parts['val'] + parts['test']
    require(len(all_ids) == len(set(all_ids)), 'Duplicate layout across splits')
    jobs = [j for j in plan['jobs'] if j['split'] == split]
    require(len({j['name'] for j in jobs}) == len(jobs) > 0, 'Duplicate or missing batch')
    cells = set()
    targets = {}
    for j in jobs:
        require(j['name'].replace('_', '').isalnum() and len(j['seeds']) == 10 and
                len(j['colors']) == len(j['cases']) == len(j['bias']) == 10,
                'Invalid name or batch size')
        require(j['A'] in SPEEDS and j['sd'] in SEEDS, 'Unexpected speed or initialization')
        for slot, s in enumerate(j['seeds']):
            color, case, bias = j['colors'][slot], j['cases'][slot], j['bias'][slot]
            require(color in (0, 2) and case in CASES and len(bias) == 3 and np.isfinite(bias).all(),
                    f'Invalid trial specification for {s}')
            require(s in ids, 'Unexpected layout')
            key = (s, j['label'], j['sd'], j['A'])
            target = (slot, color, case, tuple(bias))
            if 'deltas' in j:
                target += (tuple(j['deltas'][slot]),)
            require(targets.setdefault(s, target) == target, f'Unpaired intervention on {s}')
            require(key not in cells, f'Duplicate cell {key}')
            cells.add(key)
    if split == 'test':
        require(len(ids) == 20 and cells == {(s, g, d, a) for s in ids for g in LABELS
                                             for d in SEEDS for a in SPEEDS},
                'Missing test cell or unexpected test layout count')
    else:
        require(cells == {(s, 'Develop', 601, a) for s in ids for a in SPEEDS},
                'Missing or extra development cell')
    return jobs, ids


def compare(left, right, index):
    """Compare complete outcomes matrices with layouts on axis zero.

    A deterministic baseline may run once per speed. Its denominator is kept
    intact and no result is duplicated. The signed layout mean differences
    are put on an integer lattice before the exact random sign test.
    """
    a, b = np.asarray(left), np.asarray(right)
    require(a.ndim == b.ndim == 2 and a.shape[0] == b.shape[0] == index.shape[1]
            and a.size and b.size, "Empty or incompatible layout panels")
    require(np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all(), "Nonbinary outcome")
    scale = lcm(a.shape[1], b.shape[1])
    diff = (a.astype(int).sum(1) * (scale // a.shape[1])
            - b.astype(int).sum(1) * (scale // b.shape[1]))
    pp = 100 * diff / scale
    ci = np.percentile(pp[index].mean(axis=1), [2.5, 97.5]).tolist() if np.ptp(diff) else None
    return dict(layouts=len(a), n_left=int(a.size), n_right=int(b.size),
                pass_left=int(a.sum()), pass_right=int(b.sum()),
                gain_layouts=int((diff > 0).sum()), loss_layouts=int((diff < 0).sum()),
                tied_layouts=int((diff == 0).sum()), pp=float(pp.mean()), ci95_pp=ci,
                p_exact=exact_flip(diff.tolist()))


def loss_metrics(poses, centers, color, sent, start, end):
    """Uncommanded separation and a narrower sustained-hold drop indicator.

    This is a kinematic proxy, not a force sensor. An injected approach offset
    can precipitate an uncommanded separation. Report it by intervention.
    The stricter subset requires a *prior* continuous 15-step hold, at least
    10 mm object descent and >40 mm separation while the hand remains raised.
    """
    lo, hi = start*5, end*5
    p = np.asarray(centers[lo:hi, color], float)
    h = _tcp(np.asarray(poses[lo:hi, 7:], float))
    z0 = float(centers[19, color, 2])
    jaw = np.asarray(sent[lo:hi, 13], float)
    require(len(jaw) == hi-lo and len(p) == len(h) == len(jaw) and len(jaw) >= HOLD,
            "Wrong attempt length")
    near = np.linalg.norm(p-h, axis=1) <= RADIUS + 1e-8
    held = near & (p[:, 2]-z0 >= HEIGHT-1e-8)
    good = np.flatnonzero(held)
    max_open = float(jaw[good[0]:].max()) if good.size else None
    peak = float(p[good, 2].max()) if good.size else None
    drop = float((peak-p[-1, 2])*1000) if peak is not None else None
    separated = bool(good.size and not near[-1])
    unforced = bool(separated and max_open <= 2.45)
    stable = bool(np.convolve(held.astype(int), np.ones(HOLD, int), 'valid').max() >= HOLD)
    strong = bool(unforced and stable and drop >= 10-1e-5 and h[-1, 2]-z0 >= HEIGHT-1e-8)
    return dict(lost_proximity=separated, unforced_loss=unforced, strict_drop=strong,
                peak_to_end_mm=drop, max_jaw_after_evidence=max_open,
                separation_step=int(lo+np.flatnonzero(near)[-1]+2) if separated else None,
                end_hand_lift_mm=float((h[-1, 2]-z0)*1e3))


def attempt(slot, poses, centers, sent, meta, att, ix, reference, old, model, loc):
    s, e = int(att['start']), int(att['end'])
    c = meta['color']
    m = measure(poses, centers, c, s, e)
    require(att['truth'] == m['proxy'] and bool(att['ok']) == m['strict'],
            loc+' inconsistent physical score')
    prob = att['prob']
    require(set(prob) == set(CLASSES) and min(prob.values()) >= 0
            and abs(sum(prob.values())-1.) < 1e-5 and max(prob, key=prob.get) == att['pred'],
            loc+' invalid verifier output')
    frames = np.asarray(att['frames'], float)
    require(frames.shape == (e-s+1, len(verifier55.BASE))
            and np.isfinite(frames).all(), loc+' missing verification frames')
    replay = verifier55.predict(model, frames)
    np.testing.assert_allclose([prob[k] for k in CLASSES], [replay[k] for k in CLASSES],
                               atol=1e-6, rtol=0, err_msg=loc)
    baseline = verifier54.predict(old, frames[:, :13])
    old_pred = max(baseline, key=baseline.get)
    details = loss_metrics(poses, centers, c, sent, s, e)
    controlled = ix == 1 and meta['case'] == 'low'
    details['raw_unforced'] = details['unforced_loss']
    if meta['case'] == 'low':
        # Keep both the prescribed downward excursion and any eventual
        # recovery of this episode out of the unforced loss panel.
        details['unforced_loss'] = details['strict_drop'] = False
    p = centers[5*reference-1:5*e, c, :2].astype(float)
    dist = np.linalg.norm(p-p[0], axis=1)*1000
    movement = float(dist[-1])
    active = slot[s:e]
    safety = sum(bool(flags) for packet in active for flags in packet.get('safety', []))
    relift = ix == 2 and meta['action'] == 'lift'
    held_before, path_mm, preclose = None, None, None
    if not relift:
        A = meta['A']
        transfer = 5*(s+A+16)
        before = measure(poses, centers, c, s, s+A+16)
        held_before = before['strict']
        pad = _tcp(np.asarray(poses[transfer-1:5*e,7:],float))
        path_mm = float(np.linalg.norm(np.diff(pad[:,:2],axis=0),axis=1).sum()*1000)
        k = 5*(s+A+4)-1
        tip = _tcp(np.asarray(poses[k:k+1,7:],float))[0]
        preclose = float(np.linalg.norm(tip[:2]-centers[k,c,:2])*1000)
        require(all(r['stage']=='carry' for r in active[-10:]),loc+' missing transit packets')
        for u, packet in enumerate(active[:-10]):
            inp = packet['input']
            require(inp['retry']==ix-1 and inp['A']==A and inp['color']==c and inp['u']==u,
                    loc+' action context mismatch')
        require(np.ptp(sent[transfer-1:5*e,13]) < 1e-5,loc+' jaw changed during transit')
    source = ('low' if meta['case']=='low' else 'regrasp' if ix==2 and not relift else
              'relift' if relift else 'biased' if any(meta[v] for v in ('x_mm','y_mm','z_mm')) else meta['case'])
    return dict(**meta, attempt=ix, reference_step=5*reference, truth=att['truth'],
                pred=att['pred'], old_pred=old_pred, controlled_down=controlled,
                xy_mm=movement, peak_xy_mm=float(dist.max()),
                carry=bool(m['strict'] and movement >= 60-1e-5),
                held_before=held_before, path_mm=path_mm, preclose_mm=preclose, source=source,
                transfer_loss=bool(held_before and details['unforced_loss']),
                rechecked=any('visual_recheck' in t.get('events', []) for t in active),
                safety_steps=safety, actor_packets=sum('input' in packet for packet in active),
                **{'p_'+k: prob[k] for k in CLASSES}, **details, **m)


def combine(meta, attempts):
    r = merge(meta, attempts)
    f, z = attempts[0], attempts[-1]
    trigger = meta['action'] != 'accept'
    regrasp = meta['action'] in ('relocate', 'search')
    require(trigger == r['retry'], 'Action and attempt count disagree')
    # Verification checks final physical state. Decision checks the stricter
    # 25-step endpoint. The two confusion counts need not be identical.
    r.update(first_carry=f['carry'], carry=z['carry'], xy_mm=z['xy_mm'],
             expert=EXPERT[f['truth']], expert_match=meta['action']==EXPERT[f['truth']],
             first_rechecked=f['rechecked'], first_transfer_loss=f['transfer_loss'],
             first_held_before=f['held_before'], first_path_mm=f['path_mm'],
             first_preclose_mm=f['preclose_mm'],
             first_xy_mm=f['xy_mm'], first_old_pred=f['old_pred'],
             first_correct=f['pred'] == f['truth'], old_correct=f['old_pred'] == f['truth'],
             first_false_hold=f['pred'] == 'held' and f['truth'] != 'held',
             first_false_alarm=f['pred'] != 'held' and f['truth'] == 'held',
             old_false_hold=f['old_pred'] == 'held' and f['truth'] != 'held',
             old_false_alarm=f['old_pred'] != 'held' and f['truth'] == 'held',
             old_missed_retry=f['old_pred'] == 'held' and not f['strict'],
             new_missed_retry=f['pred'] == 'held' and not f['strict'],
             old_false_retry=f['old_pred'] != 'held' and f['strict'],
             new_false_retry=f['pred'] != 'held' and f['strict'],
             first_separated=f['lost_proximity'], first_unforced=f['unforced_loss'],
             first_drop=f['strict_drop'], first_miss=f['truth'] == 'miss',
             first_slip=f['truth'] == 'slip', first_descent=f['truth'] == 'descent',
             unforced_loss=sum(a['unforced_loss'] for a in attempts),
             strict_drop=sum(a['strict_drop'] for a in attempts),
             slip_rescued=f['unforced_loss'] and z['strict'],
             drop_rescued=f['strict_drop'] and z['strict'],
             regrasp=regrasp, missed_regrasp=f['truth'] in ('miss', 'slip') and not regrasp,
             regrasp_rescued=regrasp and r['rescued'], lift_rescued=meta['action']=='lift' and r['rescued'],
             safety_steps=sum(a['safety_steps'] for a in attempts),
             **{k:int(meta['action']==k) for k in ACTIONS})
    return r


def verify_action(record, j, policy, loc):
    first = record['attempts'][0]
    scores = record['policy']
    hidden = np.asarray(record['hidden'], float)
    require(hidden.shape==(1024,) and np.isfinite(hidden).all(),loc+' missing representation')
    if policy is None:
        expected = EXPERT[first['pred']] if j['label']=='Develop' else (
            'accept' if first['pred']=='held' else 'relocate')
        require(scores is None and record['action']==expected,loc+' invalid fixed decision')
    else:
        p = recovery55.predict(policy,first['prob'],first['frames'],hidden)
        np.testing.assert_allclose([p[k] for k in ACTIONS],[scores[k] for k in ACTIONS],
                                   atol=1e-6,rtol=0,err_msg=loc)
        require(max(p,key=p.get)==record['action'],loc+' learned decision mismatch')


def inspect_job(j, base, old, train_ids, model, policy):
    root = base/'runs'/j['name']
    flag = base/'logs'/(j['name']+'.exit')
    require(not flag.exists() or flag.read_text().strip() == '0', 'Nonzero batch exit')
    cfg = load(root/'config.json')
    for k in ('label', 'sd', 'A', 'split', 'seeds', 'colors', 'cases', 'bias', 'deltas', 'packets'):
        require(cfg[k] == j[k], f'Config mismatch {k} in {root}')
    poses = np.load(root/'measured.npy', allow_pickle=False)
    centers = np.load(root/'centers.npy', allow_pickle=False)
    n = len(poses)
    require(n%5 == 0 and poses.shape == (n, 10, 14) and centers.shape == (n, 10, 3, 3)
            and np.isfinite(poses).all() and np.isfinite(centers).all(),
            f'Missing or invalid physics evidence {root}')
    xyz = np.load(root/'brick_xyz.npy',allow_pickle=False)
    require(xyz.shape==centers.shape and np.isfinite(xyz).all(), 'Missing brick coordinates')
    np.testing.assert_allclose(np.linalg.norm(centers-xyz,axis=-1),.02,atol=1e-5,rtol=0)
    at20 = load(root/'settled.json')
    placed = np.stack([np.asarray(at20[k+'_brick'],float)[:,:7] for k in COLORS],axis=1)
    require(placed.shape==(10,3,7) and np.isfinite(placed).all(),'Invalid settled poses')
    x,y,z,w = np.moveaxis(placed[:,:,3:],-1,0)
    axis = np.stack([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)],axis=2)
    np.testing.assert_allclose(placed[:,:,:3],xyz[19],atol=1e-5,rtol=0)
    np.testing.assert_allclose(placed[:,:,:3]+.020*axis,centers[19],atol=1e-5,rtol=0)
    slots = [[] for _ in j['seeds']]
    with (root/'trace.jsonl').open(encoding='utf8') as stream:
        for row in map(json.loads, stream):
            i = row['i']
            require(0 <= i < 10 and row['q'] == len(slots[i]), 'Discontinuous trace')
            slots[i].append(row)
    results = load(root/'results.json')
    require(len(results) == 10, 'Incomplete results')
    A = j['A']
    L = A+26
    first_end = 4+L
    require(max(r['attempts'][-1]['end'] for r in results)==n//5 and
            first_end <= n//5 <= first_end+14+L, 'Invalid total steps')
    for i, (slot, record) in enumerate(zip(slots, results)):
        s, c, case = j['seeds'][i], j['colors'][i], j['cases'][i]
        loc = f'{root.name} layout {s} slot {i}'
        require(record['seed'] == s and record['color'] == c and record['case'] == case
                and record['i'] == i and not record.get('done') and not record.get('timed')
                and len(slot)*5 == n, loc+' reset, truncated or wrong layout')
        sent = np.asarray([r['sent'] for r in slot], float)
        require(sent.shape == (n//5, 5, 14) and np.isfinite(sent).all(), loc+' invalid commands')
        action = record['action']
        require(action in ACTIONS, loc+' unknown action')
        verify_action(record,j,policy,loc)
        times = [(4, first_end)]
        if action == 'lift':
            times.append((first_end, first_end+10))
        elif action != 'accept':
            times.append((first_end+14, first_end+14+L))
        require(times == [(a['start'], a['end']) for a in record['attempts']]
                and times[-1][1] <= n//5, loc+' attempt clock mismatch')
        # Stopped slots have no image/state recording during padding.
        last = times[-1][1]
        require(all(r['color']==c for r in slot) and all('obs' in t for t in slot[:last]),
                loc+' missing active observation')
        indices = [r['q'] for r in slot[1:] if 'obs' in r]
        np.testing.assert_allclose([slot[k]['obs'] for k in indices],poses[5*np.array(indices)-1,i],
                                   atol=1e-5,rtol=0,err_msg=loc)
        if last < n//5:
            require(all(t['stage']=='finished' for t in slot[last+1:]),loc+' invalid padding')
            np.testing.assert_allclose(sent[last:],np.tile(sent[last-1,-1],(n//5-last,5,1)),
                                       atol=1e-5,rtol=0,err_msg=loc)
        for q, packet in enumerate(slot):
            expected = j['bias'][i] if 4+A<=q<4+A+11 else None
            require(packet.get('bias_mm')==expected,loc+' bias schedule mismatch')
        x, y, z = j['bias'][i]
        subset = ('test' if j['split'] == 'test' else 'train' if s in train_ids else 'val')
        meta = dict(seed=s, slot=i, label=j['label'], sd=j['sd'], A=A, case=case, color=c,
                    bias='|'.join(f'{v:g}' for v in (x, y, z)), x_mm=x, y_mm=y, z_mm=z,
                    subset=subset, run=root.name, action=action)
        attempts = []
        for ix, att in enumerate(record['attempts'], 1):
            ref = 4 if action == 'lift' else att['start']
            attempts.append(attempt(slot, poses[:, i], centers[:, i], sent.reshape(n, 14),
                                    meta, att, ix, ref, old, model, loc))
        yield combine(meta, attempts), attempts, placed[i]


COUNTS = (
    'attempts', 'first', 'first_strict', 'first_last', 'first_wrong', 'first_carry',
    'first_correct', 'first_false_hold', 'first_false_alarm', 'new_missed_retry', 'new_false_retry',
    'old_correct', 'old_false_hold', 'old_false_alarm', 'old_missed_retry', 'old_false_retry',
    'first_miss', 'first_descent', 'first_slip', 'first_separated', 'first_unforced', 'first_drop',
    'first_rechecked', 'first_transfer_loss', 'first_held_before',
    'unforced_loss', 'strict_drop', 'slip_rescued', 'drop_rescued', 'expert_match',
    *ACTIONS, 'retry', 'regrasp', 'missed_regrasp', 'false_retry', 'needed_retry', 'missed_retry',
    'retry_stable', 'retry_strict', 'rescued', 'regrasp_rescued', 'lift_rescued', 'lost', 'net',
    'final_stable', 'final_last', 'final', 'carry', 'final_wrong', 'wrong', 'multi', 'safety_steps'
)


def summarize(rows):
    n = len(rows)
    t = {field: sum(int(r[field]) for r in rows) for field in COUNTS}
    require(t['needed_retry']+t['false_retry'] == t['retry'] == t['lift']+t['regrasp']
            and n == t['accept']+t['retry']
            and n-t['first_strict'] == t['needed_retry']+t['missed_retry']
            and t['net'] == t['rescued']-t['lost'] == t['final']-t['first_strict']
            and t['rescued'] == t['lift_rescued']+t['regrasp_rescued'],
            'Inconsistent recovery counts')
    failures = n-t['first_strict']
    return dict(n=n, layouts=len({r['seed'] for r in rows}), **t,
                median_first_path_mm=float(np.median([r['first_path_mm'] for r in rows])) if n else None,
                median_preclose_mm=float(np.median([r['first_preclose_mm'] for r in rows])) if n else None,
                mean_steps=sum(r['steps'] for r in rows)/n if n else None,
                final_rate=t['final']/n if n else None,
                recovery_rate=t['rescued']/failures if failures else None,
                executed_recovery_rate=t['rescued']/t['needed_retry'] if t['needed_retry'] else None)


def effects(rows, ids, draws=DRAWS):
    """Only the five final Joint contrasts are confirmatory."""
    index = np.random.default_rng(BOOT_SEED).integers(len(ids), size=(draws, len(ids)))
    fields = ('final', 'carry', 'first', 'first_strict', 'first_carry', 'first_unforced',
              'strict_drop_episode', 'retry', 'missed_retry', 'false_retry', 'rescued',
              'regrasp', 'expert_match')
    table = {(r['label'], r['seed'], r['sd'], r['A']): r for r in rows}
    expected = {(g, s, sd, a) for g in LABELS for s in ids for sd in SEEDS for a in SPEEDS}
    require(set(table) == expected and len(table) == len(rows), 'Incomplete or duplicate test pairing')
    def matrix(g, field, speeds=SPEEDS):
        return np.array([[table[g, s, sd, a][field] for sd in SEEDS for a in speeds] for s in ids])
    out = {}
    for control in LABELS[1:]:
        report = {}
        for field in fields:
            x, y = matrix('Joint', field), matrix(control, field)
            report[field] = compare(x, y, index)
            report[field].update(gain=int((x > y).sum()), loss=int((x < y).sum()),
                                 joint_win=int(np.logical_and(x,y).sum()),
                                 joint_loss=int(np.logical_not(np.logical_or(x,y)).sum()))
        out['Joint-'+control] = report
    corrected = holm({key: report['final']['p_exact'] for key, report in out.items()})
    for key in out:
        out[key]['final']['p_holm'] = corrected[key]
    # The same layouts, labels and seeds are present at both approach speeds.
    for label in LABELS:
        out[label+'-35vs50'] = {field: compare(matrix(label, field, (7,)), matrix(label, field, (10,)), index)
                                for field in fields}
    return out


def write_scores(target, data):
    target.mkdir(exist_ok=True)
    for name, key in (('scores','rows'), ('attempts','attempts'), ('settled','settled')):
        save_rows(target/(name+'.csv'), data[key])
    save_rows(target/'summary.csv', [dict(label=g, **totals) for g, totals in data['summary'].items()])
    for key, strata in data.items():
        if key.startswith('by_'):
            save_rows(target/(key+'.csv'), [dict(label=g, **{key[3:]: level}, **totals)
                                             for level, groups in strata.items() for g, totals in groups.items()])
    if data['effects']:
        save_rows(target/'effects.csv', [
            dict(contrast=contrast, endpoint=k, **stat, ci_low=(stat['ci95_pp'] or [None])[0],
                 ci_high=(stat['ci95_pp'] or [None])[-1])
            for contrast, report in data['effects'].items() for k, stat in report.items()])
    save_rows(target/'verifier.csv', [
        dict(model=model, label=g, attempt=ix, truth=t, n=sum(cells.values()), **cells)
        for model in ('verifier', 'old_verifier') for g, recs in data[model].items()
        for ix, report in recs.items() for t, cells in report['matrix'].items()])
    if data['decisions']:
        save_rows(target/'decisions.csv', [
            dict(label=g, truth=t, n=sum(cells.values()), **cells)
            for g, report in data['decisions'].items() for t, cells in report.items()])
    if data.get('losses'):
        save_rows(target/'losses.csv', data['losses'])
    (target/'scores.json').write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False)+'\n',
                                       encoding='utf8')


def pilot(base, draws):
    """Repeat the historical 40-condition Full schedule, changing the verifier.

    The updated verifier was developed using historical outcomes. These 40
    layouts are for diagnosis only; causal generalization is tested elsewhere.
    """
    original = load(base/'logs/v053_plan.json')
    old_jobs = [j for j in original['jobs'] if j['label'] == 'Full']
    new_jobs = load(base/PLAN)['pilot']
    ids = original['split']['test']
    require(len(old_jobs) == len(new_jobs) == 4 and len(set(ids)) == len(ids) == 40,
            'Expected four paired Full batches')
    def mapping(jobs):
        return {j['gpu']:{k:v for k,v in j.items() if k != 'name'} for j in jobs}
    require(mapping(old_jobs) == mapping(new_jobs), 'Pilot configuration changed')
    models = {'Old':verifier54.WEIGHTS, 'Pilot':verifier55.WEIGHTS}
    checksums = {k:digest(base/p) for k,p in models.items()}
    old, new = (load(base/p) for p in models.values())
    rows, attempts, inputs = [], [], {}
    starts = defaultdict(list)
    checkpoints = set()
    for label, jobs in (('Old', old_jobs), ('Pilot', new_jobs)):
        for j in jobs:
            root = base/'runs'/j['name']
            cfg = load(root/'config.json')
            checkpoints.add(cfg['weights'])
            require(cfg['verifier'] == checksums[label], 'Incorrect pilot verifier')
            inputs[j['name']] = {k:digest(root/k) for k in ('config.json','results.json','trace.jsonl',
                                                             'centers.npy','measured.npy')}
            results = load(root/'results.json')
            for r, att, pos in audit54.inspect_job(j, base):
                starts[r['seed']].append(pos)
                r['label'] = label
                for a in att:
                    a['label'] = label
                    a['old_pred'] = a['pred']
                    if label == 'Pilot':
                        raw = results[r['slot']]['attempts'][a['attempt']-1]
                        f = np.asarray(raw['frames'], float)
                        require(f.shape == (raw['end']-raw['start']+1,len(verifier55.BASE)),
                                'Pilot observations missing')
                        replay = verifier54.predict(old, f[:, :13])
                        a['old_pred'] = max(replay, key=replay.get)
                        p = verifier55.predict(new, f)
                        np.testing.assert_allclose([p[k] for k in CLASSES], [raw['prob'][k] for k in CLASSES],
                                                   atol=1e-6, rtol=0)
                r['first_old_pred'] = att[0]['old_pred']
                rows.append(r)
                attempts.extend(att)
    require(len(checkpoints) == 1, 'Pilot changed the action network')
    poses = settled(starts)
    table = {(r['label'],r['seed']):r for r in rows}
    require(len(rows) == 80 and set(table) == {(g,s) for g in models for s in ids}, 'Unpaired pilot')
    pairs = []
    for s in ids:
        x,y = table['Old',s], table['Pilot',s]
        f = ('first_truth','first_pred','first_strict','retry','false_retry','missed_retry','final','steps')
        pairs.append(dict(seed=s, color=x['color'], case=x['case'], A=x['A'],
                          old_replayed_on_pilot=y['first_old_pred'],
                          same_failure=not x['first_strict'] and not y['first_strict']
                                       and x['first_truth']==y['first_truth'],
                          repaired=x['missed_retry'] and y['rescued'] and x['first_truth']==y['first_truth'],
                          **{'old_'+k:x[k] for k in f}, **{'pilot_'+k:y[k] for k in f}))
    repairs = [r for r in pairs if r['old_missed_retry']]
    require({r['seed'] for r in repairs} == {12892268,12724990}, 'Unexpected historical failures')
    summary = {g:audit54.summarize([table[g,s] for s in ids]) for g in models}
    index = np.random.default_rng(BOOT_SEED).integers(len(ids),size=(draws,len(ids)))
    effects = {'Pilot-Old':{k:compare(*[[[table[g,s][k]] for s in ids] for g in ('Pilot', 'Old')],index)
                            for k in ('final','first_strict','retry','false_retry','missed_retry','rescued')}}
    def check(key):
        return {g:{ix:verifier([dict(a,pred=a[key]) for a in attempts if a['label']==g and a['attempt']==ix])
                   for ix in (1,2)} for g in models}
    replay = check('old_pred')
    data = dict(tag='v53b',split='pilot',layouts=len(ids),ids=ids,n=len(rows),summary=summary,rows=rows,
                attempts=attempts,paired=pairs,repairs=repairs,inputs=inputs,plan_sha256=digest(base/PLAN),
                settled=poses,n_matched=sum(r['matched'] for r in poses),effects=effects,decisions={},
                verifier=check('pred'),old_verifier=replay,old_replay=replay['Pilot'],
                weights=next(iter(checkpoints)),verifier_sha256=checksums,
                protocol='Historical development layouts only. Pilot changes only the verifier. Replay is observational.')
    write_scores(base/PILOT,data)
    for key in ('paired','repairs'):
        save_rows(base/PILOT/(key+'.csv'),data[key])
    return data


def audit(base=Path('.'), split='test', draws=DRAWS):
    base = Path(base)
    if split == 'pilot':
        return pilot(base, draws)
    plan = load(base/PLAN)
    jobs, ids = panel(plan, split)
    old = load(base/verifier54.WEIGHTS)
    vf = base/('weights/v53b/adapted.json' if split=='test' else verifier55.WEIGHTS)
    model = load(vf)
    hashes = {str(vf.relative_to(base)):digest(vf)}
    norm = digest(base/'artifacts/v01/norm.json')
    networks = {}
    def verify(path, cfg_hash):
        if path not in hashes:
            hashes[path] = digest(base/path)
        require(hashes[path] == cfg_hash,'Incorrect deployment hash '+path)
    rows, attempts, inputs = [], [], {}
    starts = defaultdict(list)
    labels = tuple(dict.fromkeys(j['label'] for j in jobs))
    groups = defaultdict(list)
    for j in jobs:
        root = base/'runs'/j['name']
        cfg = load(root/'config.json')
        g = j['label']
        actor = g if g in ('Head','BC','Mean') else 'Full'
        d = 601 if actor=='Mean' else j['sd']
        verify(f'weights/v053/{actor}_{d}.pt', cfg['weights'])
        verify(str(vf.relative_to(base)), cfg['verifier'])
        require(cfg['norm_sha']==norm, 'Normalization changed')
        if g in ('Develop','Fixed'):
            require(cfg['recovery'] is None, 'Unexpected learned policy')
            policy = None
        else:
            name = 'Obs' if g=='Obs' else 'Joint'
            path = f"weights/v53b/{name}_{j['sd']}.json"
            verify(path,cfg['recovery'])
            if path not in networks:
                networks[path] = load(base/path)
            policy = networks[path]
        inputs[j['name']] = {k:digest(root/k) for k in ('config.json', 'results.json', 'trace.jsonl',
                                                         'centers.npy', 'measured.npy', 'brick_xyz.npy',
                                                         'settled.json', 'initial.json')}
        for r, att, pos in inspect_job(j, base, old, plan['split']['train'],model,policy):
            starts[r['seed']].append(pos)
            attempts.extend(att)
            r['strict_drop_episode'] = bool(r['strict_drop'])
            rows.append(r)
            groups[r['label']].append(r)
    poses = settled(starts)
    require(all(r['n'] == (36 if split=='test' else 2) for r in poses), 'Incomplete starts')
    def summarize_groups(field=None, level=None):
        return {g:summarize([r for r in groups[g] if field is None or r[field] == level])
                for g in labels}
    def check(key):
        return {g:{ix:verifier([dict(a, pred=a[key]) for a in attempts
                                if a['label'] == g and a['attempt'] == ix]) for ix in (1, 2)}
                for g in labels}
    decisions = {}
    for g, trials in groups.items():
        cnt = Counter((r['first_truth'], r['action']) for r in trials)
        decisions[g] = {t:{a:cnt[t, a] for a in ACTIONS} for t in CLASSES}
    losses = []
    for g in labels:
        for source in sorted({a['source'] for a in attempts}):
            xs = [a for a in attempts if a['source']==source and a['label']==g]
            losses.append(dict(label=g,source=source,n=len(xs),layouts=len({a['seed'] for a in xs}),
                               **{k:sum(int(a[k]) for a in xs) for k in
                                  ('stable','strict','lost_proximity','raw_unforced','unforced_loss',
                                   'strict_drop','transfer_loss')},
                               identified=sum(a['unforced_loss'] and a['pred']=='slip' for a in xs)))
    data = dict(tag='v53b', split=split, layouts=len(ids), ids=ids, n=len(rows), rows=rows,
                attempts=attempts, inputs=inputs, plan_sha256=digest(base/PLAN),
                settled=poses, n_matched=sum(r['matched'] for r in poses), summary=summarize_groups(),
                effects=effects(rows, ids, draws) if split == 'test' else {},
                verifier=check('pred'), old_verifier=check('old_pred'), decisions=decisions,
                old_verifier_sha256=digest(base/verifier54.WEIGHTS), losses=losses, weights=hashes,
                norm_sha256=norm,verifier_sha256=hashes[str(vf.relative_to(base))],
                protocol=dict(primary='Last attempt strict 25-step hold. No score for post-stop idle time.',
                              carry='Strict plus object XY displacement >=60mm from attempt start, or first start for relift.',
                              inference='Whole-layout exact sign flips, bootstrap on layouts; Holm on five Joint final comparisons.',
                              retry='Any action other than accept, including lift; regrasp means relocate or search.',
                              losses='unforced_loss and strict_drop count attempts. first_unforced and first_drop count first attempts.',
                              recovery_rate='strict rescues / all first strict failures, including missed retries',
                              expert_match='Agreement with teaching rule, not evidence of optimal action.',
                              bootstrap_seed=BOOT_SEED, draws=draws))
    for field in ('A', 'sd', 'case', 'color', 'bias', 'action', 'seed', 'subset', 'first_truth'):
        name = {'A':'speed', 'seed':'layout'}.get(field, field)
        data['by_'+name] = {k:summarize_groups(field, k) for k in sorted({r[field] for r in rows})}
    write_scores(base/(OUT if split=='test' else DEV), data)
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('test','dev','pilot'), default='test')
    parser.add_argument('--base', type=Path, default=Path('.'))
    args = parser.parse_args()
    result = audit(args.base, args.split)
    print('AUDIT55', result['split'], result['layouts'], result['n_matched'], result['n'])
    for label, report in result['summary'].items():
        print(label, report)
    for key, report in result['effects'].items():
        if key.startswith('Joint-'):
            print(key, report['final'])
