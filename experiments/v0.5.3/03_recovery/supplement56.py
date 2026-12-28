"""Secondary uncertainty, calibration and order checks on the frozen V0.5.3d test panel.

Run at project root: python -B src/supplement56.py
Reads only logs/v53d_plan.json and runs/v53d_report/scores.json. The original
scores, tests and choices are never modified.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit53 import exact_flip, require
from audit54 import save_rows


METHODS = ('INTACT','Obs')
MOVES = ('lift','relocate','search')
METRICS = ('final','brier','logloss','mm_mae')
SUBSETS = ('all','first_failed')


def trial_map(plan, data):
    states = {(r['seed'],r['A']):r for r in data['states']}
    expected = {(s,a) for s in plan['split']['test'] for a in (7,10)}
    require(len(states)==len(data['states']) and set(states)==expected,'Incomplete paired panel')
    batch, job, order = {}, {}, {}
    for j in plan['jobs']:
        if j['stage']!='test':
            continue
        group = tuple(sorted(j['seeds']))
        first_three = tuple(j['order'][:3])
        require(len(group)==len(set(group))==10 and set(first_three)==set(MOVES),
                'Incorrect slot count or order')
        for s in group:
            k = s,j['A']
            require(k in states and k not in job, 'Unexpected or duplicate layout-speed test cell')
            batch[k],job[k],order[k] = group,j['name'],first_three
    require(set(job)==expected and all(batch[s,7]==batch[s,10] for s in plan['split']['test']),
            'Ten-slot blocks do not match between speeds')
    return states,batch,job,order


def state_values(data, states):
    """Average losses over head seeds and measured actions before bootstrapping."""
    final, reports = {}, {}
    for r in data['actions']:
        if r['method'] in METHODS:
            key = (r['seed'],r['A']),r['method'],r['sd']
            require(key not in final and r['first']==states[key[0]]['first'],'Inconsistent decision')
            final[key] = r['final']
    for r in data['forecasts']:
        if r['method'] in METHODS and r['action'] in MOVES:
            key = (r['seed'],r['A']),r['method'],r['sd'],r['action']
            require(key not in reports and states[key[0]][r['action']+'_ok']==r['ok'],
                    'Duplicate or mismatched measured outcome')
            reports[key] = [r['brier'],r['logloss'],r['abs_mm']]
    vectors = {}
    for state in sorted(states):
        values = []
        for g in METHODS:
            seeds = data['runs'][g]
            require(seeds and len(seeds)==len(set(seeds)), 'Missing or duplicate head seed')
            success = np.mean([final[state,g,d] for d in seeds])
            loss = np.mean([reports[state,g,d,a] for d in seeds for a in MOVES],axis=0)
            values.append(np.r_[success,loss])
        vectors[state] = np.stack(values)
    require(len(final)==len(states)*sum(len(data['runs'][g]) for g in METHODS)
            and len(reports)==3*len(final), 'Missing or unexpected number of forecasts')
    for i,g in enumerate(METHODS):
        t = data['summary'][g]
        np.testing.assert_allclose(np.mean(list(vectors.values()),axis=0)[i],
                                   [t['final_rate'],t['brier'],t['logloss'],t['mm_mae']],atol=1e-10)
    return vectors


def contrasts(states, vectors, groups, seed, draws, success_only=False):
    """Resample matched clusters, including all speeds and all seeds.

    The failed subset uses sums divided by the actual number of failures in
    each draw. Groups without a failure remain in the sampling frame.
    """
    ids = sorted(set(groups.values()))
    ix = {key:i for i,key in enumerate(ids)}
    n = len(ids)
    resample = np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=draws)
    result = {}
    for subset in SUBSETS:
        counts = np.zeros(n,int)
        totals = np.zeros((n,2,len(METRICS)))
        for k,v in vectors.items():
            if subset=='first_failed' and states[k]['first']:
                continue
            i = ix[groups[k]]
            counts[i] += 1
            totals[i] += v
        indices = counts>0
        total = int(counts.sum())
        den = resample@counts
        valid = den>0
        part = dict(n=total,n_clusters=n,active_clusters=int(indices.sum()),draws_used=int(valid.sum()))
        result[subset] = part
        if total==0:
            continue
        diff = totals[:,0]-totals[:,1]
        sampled = (resample[valid]@diff)/den[valid,None]
        for j,key in enumerate(METRICS):
            if success_only and key!='final':
                continue
            delta = float(diff[:,j].sum()/total)
            same = np.ptp(diff[indices,j]/counts[indices])<1e-12
            ci = None if same or not len(sampled) else np.percentile(sampled[:,j],[2.5,97.5]).tolist()
            t = dict(INTACT=float(totals[:,0,j].sum()/total),Obs=float(totals[:,1,j].sum()/total),
                     delta=delta,ci95=ci)
            if key=='final':
                # A one- or three-seed mean has exact denominator dividing 3.
                count_diff = np.rint(diff[:,j]*3).astype(int)
                np.testing.assert_allclose(count_diff/3,diff[:,j],atol=1e-8)
                t.update(pp=delta*100,ci95_pp=None if ci is None else [v*100 for v in ci],
                         p_exact=exact_flip(count_diff.tolist()),positive=int((count_diff>0).sum()),
                         negative=int((count_diff<0).sum()))
            part[key] = t
    return result


def calibration(data):
    """Count every saved probability once. The state count de-duplicates head seeds."""
    groups = defaultdict(list)
    for r in data['forecasts']:
        if r['action'] in MOVES:
            groups[r['method'],r['action']].append(r)
    bins, ece = [], []
    for (g,a),rows in sorted(groups.items()):
        for subset in SUBSETS:
            sub = rows if subset=='all' else [v for v in rows if not v['first']]
            total = 0.
            for i in range(5):
                part = [r for r in sub if min(int(r['p']*5),4)==i]
                def avg(k):
                    return sum(r[k] for r in part)/len(part) if part else None
                p, ok = avg('p'),avg('ok')
                gap = p-ok if part else None
                if part:
                    total += len(part)*abs(gap)
                bins.append(dict(method=g,action=a,subset=subset,bin=i+1,lower=i/5,upper=(i+1)/5,
                    n=len(part),states=len({(r['seed'],r['A']) for r in part}),
                    layouts=len({r['seed'] for r in part}),predicted=p,observed=ok,gap=gap,
                    brier=avg('brier'),logloss=avg('logloss'),mm_mae=avg('abs_mm')))
            ece.append(dict(method=g,action=a,subset=subset,n=len(sub),ece=total/len(sub) if sub else None))
    return bins,ece


def order_effects(states, vectors, job, order):
    """Descriptive only. Each job has one order, shared by all ten slots."""
    groups = defaultdict(list)
    for k,seq in order.items():
        groups['sequence','>'.join(seq)].append(k)
        groups['first',seq[0]].append(k)
    comparisons = []
    for (field,name),keys in sorted(groups.items()):
        for subset in SUBSETS:
            sub = keys if subset=='all' else [k for k in keys if not states[k]['first']]
            if not sub:
                continue
            avg = np.mean([vectors[k] for k in sub],axis=0)
            comparisons.append(dict(group=field,value=name,subset=subset,n=len(sub),
                jobs=len({job[k] for k in sub}),layouts=len({k[0] for k in sub}),
                INTACT=float(avg[0,0]),Obs=float(avg[1,0]),pp=float((avg[0,0]-avg[1,0])*100)))
    ranks = []
    for a in MOVES:
        for i in range(3):
            for subset in SUBSETS:
                keys = [k for k,seq in order.items() if seq[i]==a
                        and (subset=='all' or not states[k]['first'])]
                def avg(metric):
                    return sum(states[k][a+'_'+metric] for k in keys)/len(keys) if keys else None
                ranks.append(dict(action=a,rank=i+1,subset=subset,n=len(keys),
                    jobs=len({job[k] for k in keys}),layouts=len({k[0] for k in keys}),
                    observed=avg('ok'),mm=avg('mm')))
    return comparisons,ranks


def main(base=Path('.')):
    target = Path(base)/'runs/v53d_report'
    source = target/'scores.json'
    plan_file = Path(base)/'logs/v53d_plan.json'
    data,plan = (json.loads(p.read_text(encoding='utf8')) for p in (source,plan_file))
    states,batch,job,order = trial_map(plan,data)
    vectors = state_values(data,states)
    draws,seed = (data['protocol'][k] for k in ('draws','bootstrap_seed'))
    layout = contrasts(states,vectors,{k:k[0] for k in states},seed,draws)
    block = contrasts(states,vectors,batch,seed,draws,True)
    single = contrasts(states,vectors,job,seed,draws,True)
    for subset,metric in [('all','final'),('first_failed','recovery_rate')]:
        if layout[subset]['n']:
            check = data['effects']['INTACT-Obs'][metric]
            for field in ('delta','p_exact','ci95'):
                x,y = layout[subset]['final'][field],check[field]
                if x is None or y is None:
                    require(x is None and y is None, 'Primary result unavailable')
                else:
                    np.testing.assert_allclose(x,y,atol=1e-10,rtol=0)
    bins,ece = calibration(data)
    comparison,rank = order_effects(states,vectors,job,order)
    result = dict(layout=layout,batch10=block,job10=single,by_order=comparison,
                  branch_rank=rank,calibration_ece=ece,draws=draws,bootstrap_seed=seed,
                  sources={p.name:sha256(p.read_bytes()).hexdigest() for p in (source,plan_file)},
                  protocol=dict(contrast='INTACT minus Obs. Lower is better except for final.',
                    losses='Three recoveries averaged equally per state and training seed. Same denominator as the original score.',
                    interval='Paired cluster percentile 95% interval. Null if degenerate. Failure denominator varies across resamples.',
                    units='layout retains both speeds. batch10 retains both speeds for each 10-layout block. job10 clusters only simultaneous slots, breaking cross-speed dependence.',
                    order='Original first three branches only. Sequence and first branch comparisons are descriptive, not causal. The repeated relocate is excluded.',
                    bins='Five equal-width bins, left-closed, final upper edge inclusive. Counts index predictions, not independent trials. Gap = predicted minus observed.',
                    primary='Unchanged. Secondary checks use the same frozen scores.'))
    save_rows(target/'calibration.csv',bins)
    (target/'sensitivity.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n',encoding='utf8')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=Path('.'))
    args=parser.parse_args()
    report=main(args.base)
    print('Layout sensitivity',report['layout'])
    print('Paired 10-slot blocks',report['batch10']['all'])
