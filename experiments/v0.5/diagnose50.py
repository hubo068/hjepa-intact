"""Descriptive sensitivity and path checks. Never filter the main 100-layout outcome."""
from collections import Counter
from itertools import combinations
import csv, json
from pathlib import Path
import numpy as np
from factorial50 import ORDER,SAMPLE,JOBS,CACHE,OUT,same_frame,CONTRASTS
from sort04 import backproject
from contact45 import strong_contact

def missing_reason(window):
    z=np.asarray(window)
    labels=np.array([['red_block','red_paper'],['yellow_block','yellow_paper'],['green_block','green_paper']])
    score=z[...,2].min(0)
    if score.min()<.45:return 'low_score_'+labels.flat[score.argmin()]
    uv=z[...,:2]
    med=np.median(uv,axis=0)
    span=np.linalg.norm((uv-med)*[1280,720],axis=-1).max(0)
    if span.max()>9:return 'unstable_'+labels.flat[span.argmax()]
    xy=np.array([[backproject(b,-.22),backproject(p,-.233)] for b,p in med])
    lo=np.array([.025,.185])
    hi=np.array([.155,.290])
    invalid=(xy[...,0]<=lo)|(xy[...,0]>=hi)|(np.abs(xy[...,1]+.26)>.37)
    if invalid.any():return 'out_of_bounds_'+labels.flat[invalid.argmax()]
    return 'valid'

def why_missing(r):
    if r['goals'] is not None:return ''
    detections=[x['det'] for x in map(json.loads,Path('runs',r['run'],'trace.jsonl').open()) if x['i']==r['i']]
    reasons=Counter(missing_reason(detections[q-2:q+1]) for q in range(4,len(detections)))
    assert reasons and not reasons.get('valid')
    return reasons.most_common(1)[0][0]

def describe(groups):
    if not groups:return dict(n=0)
    x=np.array([[r['success'] for r in g] for g in groups],int)
    return dict(n=len(groups),success=dict(zip(ORDER,x.sum(0).tolist())),
       pp={k:round((x@v).mean()*100,3) for k,v in CONTRASTS.items()})

def tally(r):
    ck=r['checks']
    raw=same_frame([r])['counts']
    protected=sum(c['keep'] for c in ck)
    stops=sum(c['stop'] for c in ck)
    v=r['verification']
    ev=Counter(e['kind'] for e in r['events'])
    return dict(seed=r['seed'],method=r['variant'],success=int(r['success']),steps=r['steps'],
        end=r['failure'],goal_step=r['acquire_step'],unlocated=why_missing(r),retries=r['retries'],
        alignment_errors=ev['out_of_reach'],rerouted=ev['redirect'],lost=ev['lost_contact'],
        correction_queued=r['corrections'],incorrect_in=sum(a['status']=='confirmed' and not a['in_range_at_check'] for a in v),
        incorrect_out=sum(a['status']=='rejected' and a['in_range_at_check'] for a in v),
        nchecks=len(ck),protected=protected,stops=stops,raw_flips=raw['raw_flips'] if raw['n'] else None,
        effective_flips=raw['stop_flips'] if raw['n'] else None,n_motion=len(r['motions']),
        max_axis_mm=max((m['axis_mm'] for m in r['motions']),default=0),slot=r['i'],gpu=r['gpu'])

def main():
    rows=[]
    for job in JOBS:
        rows.extend(json.loads((CACHE/(job['name']+'.json')).read_text()))
    by={(r['seed'],r['variant']):r for r in rows}
    assert len(by)==len(rows)==400
    groups=[[by[s,m] for m in ORDER] for s in SAMPLE]
    val=json.loads((OUT/'factorial.json').read_text())
    d=val['quality']
    result={'all':describe(groups)}
    assert all(result['all']['pp'][k]==a['pp'] for k,a in val['effects'].items())
    result['acquired']=Counter(v['acquired'] for v in d.values())
    spread=[]
    for g in groups:
        if not all(r['goals'] is not None for r in g):continue
        delta=np.array([np.linalg.norm(np.array(a['goals'])-np.array(b['goals']),axis=-1) for a,b in combinations(g,2)])
        xy=delta.max((0,1))*1000
        s=g[0]['seed']
        assert abs(xy.max()-d[str(s)]['target_mm'])<1e-6
        spread.append((s,*xy))
    result['range']={name:dict(zip(('median','p90','max'),np.percentile(np.array(spread)[:,i],[50,90,100]).tolist()))
                     for name,i in [('block_mm',1),('paper_mm',2)]}
    result['sensitivity']={}
    for cutoff in [2,7]:
        for close in [True,False]:
            label=f'le{cutoff}' if close else f'gt{cutoff}'
            chosen={s for s,b,p in spread if (max(b,p)<=cutoff)==close}
            result['sensitivity'][label]=describe([g for g in groups if g[0]['seed'] in chosen])
    items=[tally(r) for g in groups for r in g]
    result['no_goal']=Counter(x['unlocated'] for x in items if x['unlocated'])
    result['method']={}
    for m in ORDER:
        x=[row for row in items if row['method']==m]
        result['method'][m]=dict(episodes={k:sum(bool(r[k]) for r in x) for k in
            ['alignment_errors','lost','correction_queued','protected','stops','raw_flips','effective_flips','incorrect_in','incorrect_out']},
            snapshots=sum(r['nchecks'] for r in x),
            max_motion=max(r['max_axis_mm'] for r in x))
    # A difference between recovery columns with no differing applicable decision
    # on EITHER recorded path cannot be attributed solely to a classifier switch.
    result['discordant_recovery']={}
    for a,b in [('noactor','headonly'),('masked','full')]:
        discord=[s for s in SAMPLE if by[s,a]['success']!=by[s,b]['success']]
        def changed(s,m):
            return bool(same_frame([by[s,m]])['changed'])
        result['discordant_recovery'][a+'__'+b]=dict(discordant=discord,
              observable_paths=[b],
              changed_on_recorded_actor_path=[s for s in discord if changed(s,b) or changed(s,a)])
    result['failed_all']=[g[0]['seed'] for g in groups if not any(x['success'] for x in g)]
    result['pairing_note']='Only full and headonly log actor recovery features online. Both remaining paths are rescored in replay50.py.'
    with (OUT/'diagnostics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    (OUT/'diagnostics.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    print(result)
if __name__=='__main__':main()
