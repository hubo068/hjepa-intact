"""First-episode paired effects with one resampling unit per layout.
All 3D quantities and alternative head scores are for offline checks only.
"""
from collections import Counter
import csv,json,itertools
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from audit50 import OUT,heads,aggregate,load_run
from lane50 import PREFIX, JOBS, SAMPLE, complete, check
from contact45 import strong_contact

ORDER=('noactor','masked','headonly','full')
CACHE=Path('runs/v050_quality')
CONTRASTS={'action':[-.5,.5,-.5,.5],'recovery':[-.5,-.5,.5,.5],
           'interaction':[1,-1,-1,1],'joint':[-1,0,0,1]}

def effects(values):
    """Columns: noactor, masked, headonly, full. Unit: percentage points."""
    x=np.asarray(values,dtype=float)
    if x.ndim!=2 or x.shape[1]!=4 or len(x)<1 or not np.isin(x,[0,1]).all():raise ValueError('2x2 array required')
    idx=np.random.default_rng(505001).integers(len(x),size=(50000,len(x)))
    def describe(delta):
        dist=delta[idx].mean(1)*100
        return dict(pp=round(100*float(delta.mean()),6),
                    ci95=np.percentile(dist,[2.5,97.5]).round(6).tolist(),
                    up=int((delta>0).sum()),down=int((delta<0).sum()),tie=int((delta==0).sum()))
    out={key:describe(x@np.asarray(c)) for key,c in CONTRASTS.items()}
    paired={}
    for i,j in ((0,1),(2,3),(0,2),(1,3),(0,3)):
        e=describe(x[:,j]-x[:,i])
        n=e['up']+e['down']
        e['p']=float(binomtest(e['up'],n).pvalue) if n else 1.
        paired[ORDER[i]+'__'+ORDER[j]]=e
    return out,paired

def bucket(r):
    if r['success']:return 'success'
    events={e['kind'] for e in r['events']}
    if 'hold_for_vision' in events and 'acquire' not in events:return 'no_initial_goal'
    if 'workspace_reject' in events or 'missing' in events:return 'lost_or_outside'
    if 'failed_twice' in events:
        if 'out_of_reach' in events:return 'retry_limit_with_alignment_error'
        return 'retry_limit_other'
    if 'end_plan' in events:return 'plan_ended'
    if r['final_stage'] in ('finished','wait') and any(v['status']=='unknown' for v in r['verification']):
        return 'waiting_with_open_check'
    return 'still_executing'

def same_frame(rows):
    out=Counter()
    details=[]
    for r in rows:
        for ck in r['checks']:
            s=ck['scores']
            if not {'noactor','task'}<=s.keys():continue
            out['n']+=1
            out['unloaded']+=ck['truth']
            for key,guard in [('raw',False),('stop',strong_contact(ck['gap'],ck['rule']))]:
                a,b=[s[k]>=.5 and not guard for k in ('noactor','task')]
                if a!=b:
                    out[key+'_flips']+=1
                    out[key+('_better' if b==ck['truth'] else '_worse')]+=1
                    if key=='stop':
                        details.append(dict(seed=r['seed'],method=r['variant'],step=ck['step'],phase=ck['phase'],
                                color=ck['color'],truth=ck['truth'],noactor=s['noactor'],task=s['task']))
    return dict(counts=out,changed=details)

def inspect_job(job,models):
    rows=load_run(job['method'],models,job['name'],job['seeds'],['clean']*len(job['seeds']))
    with Path('runs',job['name'],'trace.jsonl').open() as f:
        for x in map(json.loads,f):
            if x['q']>4:break
            if x['q'] not in (0,4):continue
            r=rows[x['i']]
            r['xyz'+str(x['q'])]=np.asarray(x['obs']).reshape(2,7)[:,:3].tolist()
            r['det'+str(x['q'])]=x['det']
    for r in rows:
        e=next((e for e in r['events'] if e['kind']=='acquire'),None)
        r['goals']=e['goals'] if e else None
        r['acquire_step']=e['step'] if e else None
        r['failure']=bucket(r)
        r['gpu']=job['gpu']
        r['shard']=job['shard']
    return rows

def quality(items):
    def extent(x):
        return float(max(np.linalg.norm(a-b,axis=-1).max() for a,b in itertools.combinations(np.asarray(x),2)))
    initial=np.array([r['layout'] for r in items])
    quats=initial[:,:,3:7]
    metrics=dict(initial_mm=1000*extent(initial[:,:,:3]),max_quat_component=float(np.ptp(quats,axis=0).max()),
                 settled_mm=1000*extent([r['settled'] for r in items]))
    for q in ('0','4'):
        metrics['robot_'+q+'_mm']=1000*extent([r['xyz'+q] for r in items])
        det=np.array([r['det'+q] for r in items])
        ok=(det[...,2]>=.45)
        metrics['mismatched_'+q]=int((ok.any(0)!=ok.all(0)).sum())
        if ok.all(0).any():
            metrics['front_'+q+'_px']=extent(det[...,:2][:,ok.all(0)]*[1280,720])
    metrics['acquired']=sum(r['goals'] is not None for r in items)
    if metrics['acquired']==4:
        metrics['target_mm']=1000*extent([r['goals'] for r in items])
        metrics['acquire_spread']=int(np.ptp([r['acquire_step'] for r in items]))
    return metrics

def summarize(rows,cohort=None):
    lookup={(r['seed'],r['variant']):r for r in rows}
    assert len(rows)==len(lookup)
    seeds=[s for s in (SAMPLE if cohort is None else cohort) if all((s,m) in lookup for m in ORDER)]
    if not seeds:return {}
    groups=[[lookup[s,m] for m in ORDER] for s in seeds]
    data=[r for g in groups for r in g]
    assert all(len({r['gpu'] for r in group})==4 and len({r['i'] for r in group})==1 for group in groups)
    qual={s:quality(g) for s,g in zip(seeds,groups)}
    ranges={k:dict(n=len(v),median=float(np.median(v)),max=max(v)) for k in set().union(*qual.values())
            if (v:=[a[k] for a in qual.values() if k in a])}
    assert ranges['initial_mm']['max']<.01 and ranges['max_quat_component']['max']<1e-4,ranges
    values=np.array([[int(r['success']) for r in group] for group in groups])
    effects_,paired=effects(values)
    for key,stats in paired.items():
        a,b=key.split('__')
        delta=[lookup[s,b]['steps']-lookup[s,a]['steps'] for s in seeds
               if lookup[s,b]['success'] and lookup[s,a]['success']]
        stats.update(both=len(delta),median_steps=float(np.median(delta)) if delta else None,
                     mean_steps=float(np.mean(delta)) if delta else None)
    def detail(items):
        agg=aggregate(items)
        return dict(success=agg['success'],steps_median=float(np.median([r['steps'] for r in items if r['success']])) if agg['success'] else None,
          end=Counter(r['failure'] for r in items),
          retry_outcomes=Counter(str(r['success']) for r in items if r['retries']),
          corrected_outcomes=Counter(str(r['success']) for r in items if r['corrections']),
          episodes_with_stop=sum(any(c['stop'] for c in r['checks']) for r in items),
          summaries={k:v for k,v in agg.items() if k not in ('steps','same_input')},
          same_frame=same_frame(items))
    result=dict(n=len(groups),order=ORDER,patterns=Counter(''.join(map(str,v)) for v in values),
                effects=effects_,paired=paired,ranges=ranges,quality=qual,
                methods={m:detail([lookup[s,m] for s in seeds]) for m in ORDER})
    return result

def save(rows,result):
    assert result['n']==100 and len(rows)==400
    full=json.loads((OUT/(PREFIX+'.json')).read_text())
    assert full['seeds']==SAMPLE
    assert all(result['methods'][m]['success']==full['summary'][m]['success'] for m in ORDER)
    for p in full['pairs']:
        d=result['paired'][p['first']+'__'+p['second']]
        assert d['up']==len(p['gains']) and d['down']==len(p['losses']) and d['p']==p['exact_p']
    with (OUT/'factorial.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed',*ORDER,*[m+'_steps' for m in ORDER],*[m+'_status' for m in ORDER],
                    'settled_mm','target_mm','initial_mm'])
        by={(r['seed'],r['variant']):r for r in rows}
        for seed in SAMPLE:
            g=[by[seed,m] for m in ORDER]
            q=result['quality'][seed]
            w.writerow([seed,*[int(r['success']) for r in g],*[r['steps'] for r in g],
                        *[r['failure'] for r in g],q['settled_mm'],q.get('target_mm'),q['initial_mm']])
    (OUT/'factorial.json').write_text(json.dumps(result,indent=2,allow_nan=False))

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    check()
    CACHE.mkdir(exist_ok=True)
    models=heads()
    rows=[]
    for j in JOBS:
        if not complete(j['name']):
            if args.partial:continue
            raise RuntimeError(j['name'])
        path=CACHE/(j['name']+'.json')
        if args.partial and path.is_file():batch=json.loads(path.read_text())
        else:
            batch=inspect_job(j,models)
            path.write_text(json.dumps(batch,allow_nan=False))
        rows.extend(batch)
    result=summarize(rows)
    print('validated',len(rows),'all four',result.get('n',0))
    if not result:return
    print({m:d['success'] for m,d in result['methods'].items()},result['patterns'])
    print(result['ranges'])
    if not args.partial:
        save(rows,result)
        print(result['effects'])

if __name__=='__main__':main()
