"""Post-hoc scoring of paired, measured recovery branches (CPU only).

Usage: python -B src/score56.py panel.jsonl runs/my_report
Only test states are scored. A state is (layout, approach speed). Training
seeds are repetitions within states, not extra simulated recovery attempts.
All inference uses layout clusters, retaining both speeds in every resample.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from audit53 import exact_flip, holm, require
from audit54 import save_rows


MOVES = ('lift','relocate','search')
ACTIONS = ('accept',)+MOVES
CONTROLS = ('Obs','Fixed','Veto','Legacy','Shuffle','NoCost')
SPEEDS = (7,10)
BOOT_SEED = 560001


def utility(p, steps, mm):
    return p-.05*steps/250-.02*mm/1000


def panel(records):
    """Precheck all pairings. A control cannot disappear only on difficult rows."""
    states = {}
    support = defaultdict(list)
    for r in records:
        if r['split'] != 'test':
            continue
        seed, a = r['seed'], r['A']
        require(type(seed) is int and a in SPEEDS and (seed,a) not in states,
                'Invalid or duplicate layout/speed')
        states[seed,a] = r
        first = r['first']
        require(first['ok'] in (True,False) and isinstance(r['case'],str)
                and isinstance(first['truth'],str) and isinstance(first['pred'],str),
                'Missing physical label or verifier prediction')
        for name in MOVES:
            v = r['branches'][name]
            require(v['ok'] in (True,False) and type(v['steps']) is int and v['steps']>=0
                    and math.isfinite(v['mm']) and v['mm']>=0, 'Invalid measured branch')
        for g, votes in r['votes'].items():
            ids = tuple(sorted(v['sd'] for v in votes))
            require(len(ids) in (1,3) and all(type(sd) is int for sd in ids)
                    and len(set(ids)) == len(ids), 'Invalid training seed repetitions')
            support[g].append(ids)
            for v in votes:
                require(v['action'] in ACTIONS, 'Unknown choice')
                pred = v.get('pred')
                if pred is None:
                    continue
                require(set(pred) in (set(MOVES),set(ACTIONS)), 'Incomplete branch predictions')
                for p in pred.values():
                    require(0<=p['p']<=1 and math.isfinite(p['mm']), 'Invalid forecast')
    roots = sorted({s for s,_ in states})
    require(roots and len(states)==2*len(roots), 'Each layout needs both speeds')
    omitted = {g:len(v) for g,v in support.items() if len(v)!=len(states)}
    require('INTACT' in support and 'INTACT' not in omitted, 'Missing INTACT decisions')
    runs = {g:v[0] for g,v in support.items() if g not in omitted}
    require(all(len(set(support[g]))==1 for g in runs), 'Unbalanced or changed initialization panel')
    return [states[k] for k in sorted(states)], roots, runs, omitted


def evaluate(row, names):
    f = row['first']
    info = dict(seed=row['seed'], A=row['A'], case=row['case'], truth=f['truth'],
                verifier=f['pred'], first=bool(f['ok']))
    choices = dict(row['branches'], accept=dict(ok=f['ok'],steps=0,mm=0.))
    u = {k:utility(float(v['ok']),v['steps'],v['mm']) for k,v in choices.items() if k in ACTIONS}
    winners = [k for k in MOVES if choices[k]['ok']]
    best = max(ACTIONS,key=u.get)
    can_rescue = not f['ok'] and bool(winners)
    state = dict(**info, recoverable=can_rescue, branch_success=bool(winners),
                 upper=bool(f['ok'] or winners), utility_upper=u[best], oracle_action=best,
                 success_actions='|'.join(winners), n_success_actions=len(winners),
                 **{k+'_'+m:choices[k][m] for k in MOVES for m in ('ok','steps','mm')})
    actions, forecasts = [], []
    for g in names:
        for v in row['votes'][g]:
            act = v['action']
            picked = choices[act]
            ok, retry = bool(picked['ok']), act!='accept'
            regrasp = act in ('relocate','search')
            meta = dict(**info, method=g, sd=v['sd'])
            actions.append(dict(**meta, action=act, final=ok, steps=picked['steps'], mm=picked['mm'],
                utility=u[act], regret=u[best]-u[act], retry=retry, regrasp=regrasp,
                false_retry=retry and f['ok'], missed_retry=not retry and not f['ok'],
                missed_regrasp=not regrasp and not f['ok'] and f['truth'] in ('miss','slip'),
                required_regrasp=can_rescue and 'lift' not in winners,
                skipped_required_regrasp=can_rescue and 'lift' not in winners and not regrasp,
                recoverable=can_rescue, avoidable_miss=not retry and can_rescue,
                rescued=not f['ok'] and ok, lost=bool(f['ok'] and not ok),
                avoidable_failure=state['upper'] and not ok))
            for k,pred in (v.get('pred') or {}).items():
                obs = choices[k]
                p = pred['p']
                y = int(obs['ok'])
                err = pred['mm']-obs['mm']
                forecasts.append(dict(**meta, action=k, chosen=k==act, p=p, ok=y,
                    pred_mm=pred['mm'], mm=obs['mm'], brier=(p-y)**2,
                    logloss=-math.log(min(1-1e-10,max(1e-10,p if y else 1-p))), abs_mm=abs(err), err_mm=err,
                    abs_cost=.02*abs(err)/1000,
                    abs_utility=abs(utility(p,obs['steps'],pred['mm'])-u[k])))
    return state, actions, forecasts


def mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else None


def forecast_summary(rows):
    return dict(n=len(rows), brier=mean(rows,'brier'), logloss=mean(rows,'logloss'),
                mm_mae=mean(rows,'abs_mm'), mm_bias=mean(rows,'err_mm'),
                cost_mae=mean(rows,'abs_cost'), utility_mae=mean(rows,'abs_utility'))


def upper(states):
    n = len(states)
    t = {k:sum(int(r[k]) for r in states)
         for k in ('first','recoverable','branch_success','upper','lift_ok','relocate_ok','search_ok')}
    return dict(n=n,**t,rate=t['upper']/n if n else None, utility=mean(states,'utility_upper'),
                unreachable=n-t['upper'], only_one_option=sum(r['n_success_actions']==1 for r in states))


def summarize(rows, forecasts):
    """Counts averaged over training seeds, including any fractional counts."""
    ids = sorted({r['sd'] for r in rows})
    m = len(ids)
    n = len(rows)//m
    require(len(rows)==n*m==len({(r['seed'],r['A'],r['sd']) for r in rows}),
            'Incorrect initialization weighting')
    counts = {k:sum(int(r[k]) for r in rows)/m for k in
              ('first','final','retry','regrasp','false_retry','missed_retry','missed_regrasp',
               'required_regrasp','skipped_required_regrasp','recoverable','avoidable_miss',
               'rescued','lost','avoidable_failure')}
    require(abs(counts['final']-counts['first']-counts['rescued']+counts['lost'])<1e-8,
            'Outcome accounting failed')
    failed = n-counts['first']
    moves = [v for v in rows if v['retry']]
    primary = [v for v in forecasts if v['action'] in MOVES]
    errors = forecast_summary(primary)
    return dict(n=n, layouts=len({r['seed'] for r in rows}), n_sd=m, votes=len(rows),
                final_votes=sum(int(r['final']) for r in rows), **counts, failures=failed,
                final_rate=counts['final']/n, net=counts['rescued']-counts['lost'],
                recovery_rate=counts['rescued']/failed if failed else None,
                steps=mean(rows,'steps'), mm=mean(rows,'mm'), utility=mean(rows,'utility'),
                regret=mean(rows,'regret'), total_steps=sum(v['steps'] for v in rows)/m,
                total_mm=sum(v['mm'] for v in rows)/m, retry_steps=mean(moves,'steps'),
                retry_mm=mean(moves,'mm'), forecasts=errors['n'],
                **{k:v for k,v in errors.items() if k!='n'},
                **{k:sum(r['action']==k for r in rows)/m for k in ACTIONS})


def paired_choices(rows, controls):
    """Action comparisons use matched seeds or the single available rule.

    Weight each record by the inverse number of decisions for this state.
    There are no additional independent observations when a rule is reused.
    """
    table = defaultdict(dict)
    for r in rows:
        table[r['seed'],r['A'],r['method']][r['sd']] = r
    pairs = []
    for seed,a,method in table:
        if method!='INTACT':
            continue
        for g in controls:
            x,y = table[seed,a,method],table[seed,a,g]
            if len(x)==len(y)==3:
                require(set(x)==set(y), 'Unmatched training seeds for '+g)
                keys = [(sd,sd) for sd in sorted(x)]
            else:
                keys = [(i,j) for i in sorted(x) for j in sorted(y)]
            for i,j in keys:
                l,r = x[i],y[j]
                pairs.append(dict(seed=seed, A=a, case=l['case'], truth=l['truth'], first=l['first'],
                    control=g, sd=i, control_sd=j, action=l['action'], control_action=r['action'],
                    weight=1/len(keys), different=l['action']!=r['action'],
                    final=l['final'], control_final=r['final'], gain=l['final'] and not r['final'],
                    loss=r['final'] and not l['final'], steps=l['steps'], control_steps=r['steps'],
                    mm=l['mm'], control_mm=r['mm'], utility=l['utility'], control_utility=r['utility'],
                    delta_steps=l['steps']-r['steps'], delta_mm=l['mm']-r['mm'],
                    delta_utility=l['utility']-r['utility']))
    return pairs


def action_diff(rows):
    def total(k):
        return math.fsum(v[k]*v['weight'] for v in rows)
    w = math.fsum(v['weight'] for v in rows)
    return dict(raw_pairs=len(rows), state_equiv=w, layouts=len({r['seed'] for r in rows}),
                gain=total('gain'),loss=total('loss'), different=total('different'),
                pass_left=total('final'),pass_right=total('control_final'),
                **{k:total(k)/w if w else None for k in ('steps','control_steps','delta_steps',
                    'mm','control_mm','delta_mm','utility','control_utility','delta_utility')})


def swap_test(numer, signs):
    """Two-sided label swaps on continuous layout differences."""
    live = numer[np.abs(numer)>1.e-12]
    cutoff = abs(live.sum())-1.e-10
    if len(live)<=16:
        sums = np.array([0.])
        for x in live:
            sums = np.r_[sums+x,sums-x]
        return float(np.mean(np.abs(sums)>=cutoff)), True
    permuted = signs[:,:len(live)]@live
    return float((1+np.count_nonzero(np.abs(permuted)>=cutoff))/(1+len(signs))), False


def inference(rows, roots, controls, draws):
    """Means and CIs over all paired states, with one independent sign per layout.

    For the conditional recovery endpoint, each bootstrap draw carries its
    own number of failed first grasps. No-failure draws are omitted only from
    that endpoint. The full-panel success comparison always retains all rows.
    """
    rng = np.random.default_rng(BOOT_SEED)
    n = len(roots)
    sample = rng.multinomial(n, np.full(n,1/n),size=draws).astype(float)
    signs = rng.choice([-1.,1.],size=(draws,n))
    bins = defaultdict(list)
    for r in rows:
        bins[r['method'],r['seed'],r['A']].append(r)
    fields = ('final','utility','steps','mm','rescued','lost','missed_retry','false_retry',
              'recovery_rate','failed_utility','failed_steps','failed_mm')
    def matrices(g):
        trials = [[bins[g,s,a] for a in SPEEDS] for s in roots]
        num = []
        for field in fields:
            key = 'rescued' if field=='recovery_rate' else field.removeprefix('failed_')
            conditional = field.startswith('failed_')
            num.append([[sum(v[key] for v in vs if not conditional or not v['first'])/len(vs)
                          for vs in speeds] for speeds in trials])
        return np.asarray(num).sum(2).T
    failures = np.array([sum(not bins['INTACT',s,a][0]['first'] for a in SPEEDS)
                         for s in roots],dtype=float)
    denom = np.full((n,len(fields)),2.)
    denom[:,fields.index('recovery_rate'):] = failures[:,None]
    boot_n = sample@denom
    x = matrices('INTACT')
    out = {}
    for g in controls:
        y = matrices(g)
        contrast = 'INTACT-'+g
        out[contrast] = {}
        delta = x-y
        boot = sample@delta
        for j,field in enumerate(fields):
            count = int(denom[:,j].sum())
            if not count:
                continue
            valid = boot_n[:,j]>0
            estimates = boot[valid,j]/boot_n[valid,j]
            d = delta[:,j]
            binary = field in ('final','rescued','lost','missed_retry','false_retry','recovery_rate')
            active = denom[:,j]>0
            equal = np.ptp(d[active]/denom[active,j])<1e-12
            ci = None if equal or not len(estimates) else np.percentile(estimates,[2.5,97.5]).tolist()
            if binary:
                # One or three training seeds. Integer scaling removes all
                # rounding ambiguity from the exact signed-sum distribution.
                p, exact = exact_flip(np.rint(d*3).astype(int).tolist()), True
            else:
                p, exact = swap_test(d,signs)
            stat = dict(n=count, layouts=int(active.sum()), mean_left=float(x[:,j].sum()/count),
                        mean_right=float(y[:,j].sum()/count), gain_layouts=int((d>1e-12).sum()),
                        loss_layouts=int((d< -1e-12).sum()), delta=float(d.sum()/count),
                        ci95=ci, draws_used=int(valid.sum()), p=p, p_exact=p if exact else None,
                        test='exact' if exact else 'monte_carlo')
            if binary:
                stat.update(pp=100*stat['delta'], ci95_pp=None if ci is None else [100*v for v in ci])
            out[contrast][field] = stat
    for field in fields:
        corrected = holm({k:v[field]['p'] for k,v in out.items() if field in v})
        for k,val in corrected.items():
            out[k][field]['p_holm'] = val
    return out


def write_report(out, data):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    for name in ('states','actions','paired','forecasts','forecast_metrics','failures','transitions'):
        if data[name]:
            save_rows(out/(name+'.csv'),data[name])
    save_rows(out/'summary.csv',[dict(method=g,**v) for g,v in data['summary'].items()])
    for name in ('case','speed','truth','sd','first'):
        axis = 'first_ok' if name=='first' else name
        save_rows(out/f'by_{name}.csv',[dict(method=g,**{axis:k},**s)
                  for k,sub in data['by_'+name].items() for g,s in sub.items()])
    if data['effects']:
        save_rows(out/'effects.csv',[dict(contrast=k,endpoint=field,**v,ci_low=(v['ci95'] or [None])[0],
                   ci_high=(v['ci95'] or [None])[-1],ci_low_pp=(v.get('ci95_pp') or [None])[0],
                   ci_high_pp=(v.get('ci95_pp') or [None])[-1])
                  for k,report in data['effects'].items() for field,v in report.items()])
    (out/'scores.json').write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False)+'\n',
                                    encoding='utf8')


def score(records, out=None, draws=20000):
    """Score a JSONL file or an iterable of dictionaries, returning JSON-ready results."""
    if isinstance(records,(str,Path)):
        with Path(records).open(encoding='utf-8-sig') as stream:
            return score((json.loads(line) for line in stream if line.strip()), out, draws)
    require(isinstance(draws,int) and draws>0,'Expected positive draw count')
    records, roots, runs, omitted = panel(records)
    groups = list(runs)
    controls = [k for k in CONTROLS if k in runs]
    states, actions, forecasts = [],[],[]
    for row in records:
        s, chosen, pred = evaluate(row,groups)
        states.append(s)
        actions.extend(chosen)
        forecasts.extend(pred)
    def grouped(key=None,value=None):
        aa,ff = defaultdict(list),defaultdict(list)
        for v in actions:
            if key is None or v[key]==value:
                aa[v['method']].append(v)
        for v in forecasts:
            if key is None or v[key]==value:
                ff[v['method']].append(v)
        return {g:summarize(aa[g],ff[g]) for g in groups if aa[g]}
    summary = grouped()
    paired = paired_choices(actions, controls)
    contrasts = inference(actions, roots, controls, draws)
    breakdown, transitions = [], []
    for g in controls:
        panel_rows = [r for r in paired if r['control']==g]
        failed = [r for r in panel_rows if not r['first']]
        for name,part in [('all',panel_rows),('first_failed',failed),
                          ('first_succeeded',[r for r in panel_rows if r['first']]),
                          ('failed_different',[r for r in failed if r['different']])]:
            summary_part = action_diff(part)
            breakdown.append(dict(control=g,subset=name,**summary_part))
            if name == 'all':
                v = contrasts['INTACT-'+g]['final']
                v.update(gain=summary_part['gain'],loss=summary_part['loss'])
                require(abs(v['delta']*v['n']-v['gain']+v['loss'])<1e-8, 'Unpaired outcomes')
        buckets = defaultdict(list)
        for r in failed:
            buckets[r['action'],r['control_action']].append(r)
        for (left,right),sub in sorted(buckets.items()):
            transitions.append(dict(control=g,action=left,control_action=right,**action_diff(sub)))
    metrics = []
    for g in groups:
        obs = [r for r in forecasts if r['method']==g and r['action'] in MOVES]
        if not obs:
            continue
        for name,part in [('all',obs),('first_failed',[r for r in obs if not r['first']]),
                          ('chosen',[r for r in obs if r['chosen']])]:
            for k in ('all',)+MOVES:
                sub = part if k=='all' else [v for v in part if v['action']==k]
                metrics.append(dict(method=g,subset=name,action=k,**forecast_summary(sub)))
    data = dict(n=len(records),layouts=len(roots),ids=roots,runs=runs,omitted=omitted,
                absent=[g for g in CONTROLS if g not in runs and g not in omitted],
                summary=summary,oracle=upper(states),oracle_failures=upper([s for s in states if not s['first']]),
                effects=contrasts,states=states,actions=actions,paired=paired,forecasts=forecasts,
                forecast_metrics=metrics,failures=breakdown,transitions=transitions,
                protocol=dict(primary='INTACT-Obs final success, exact two-sided paired sign flips on layouts',
                    costs='Incremental recovery only. Accept: zero extra steps and mm. Utility = success - .05 steps/250 - .02 mm/1000.',
                    inference='Uniform training seed average within state. Layout bootstrap retains both speeds. Holm within endpoint across complete prespecified controls.',
                    conditional='Failed endpoints divide paired sums by first failures in each draw.',
                    counts='n is distinct layout-speed states. Counts are averaged over training seeds. votes is the total number of decisions.',
                    forecasts='All three recovery branches with predictions, including unchosen actions. Natural-log loss with probabilities clipped to [1e-10,1-1e-10]. Distance errors in mm.',
                    upper='Retain successful first attempts. On failures, any one successful recovery qualifies. Utility ceiling maximizes realized utility over all four actions.',
                    permutation='Exact for binary differences, also for <=16 nonzero continuous differences. Otherwise Monte Carlo with plus-one correction.',
                    bootstrap_seed=BOOT_SEED,draws=draws))
    for name,field in [('case','case'),('speed','A'),('sd','sd'),('truth','truth'),('first','first')]:
        data['by_'+name] = {k:grouped(field,k) for k in sorted({r[field] for r in actions})}
    if out is not None:
        write_report(out,data)
    return data


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--draws',type=int,default=20000)
    args = parser.parse_args()
    data = score(args.panel,args.output,args.draws)
    print('SCORE56',data['layouts'],data['n'],'oracle',data['oracle'])
    for name,v in data['summary'].items():
        print(name,{k:v[k] for k in ('n','first','final','rescued','lost','steps','mm','utility')})
    if data['omitted']:
        print('Incomplete controls omitted',data['omitted'])
    for name,v in data['effects'].items():
        print(name,v['final'])
