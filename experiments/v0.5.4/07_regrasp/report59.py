"""Paired results after every committed job has been verified. No branch selection."""
from pathlib import Path
import sys,csv,math,json
from itertools import combinations
from collections import Counter
import numpy as np
from metric59 import read,summary,totals
from study59 import D,L,FRESH,CONDITIONS,digest
from collect59 import items,key,dump
from stats59 import analyze
from report58 import pair
import obscheck59

def table(out,rows):
    with out.open('x',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def load_batch(r):
    cache=read(key(r['name']))
    assert cache['entry']==r
    for k,h in cache['sha'].items():assert digest(D/r['name']/k)==h
    for p,h in cache['code'].items():assert digest(Path('src')/p)==h,p
    # A transient dip can resolve before the end-of-carry check. Keep both.
    obs={(v['slot'],v['c']):v for v in cache['observer']}
    for o in obs.values():
        o.update(dip_report=False,first_dip_q=None)
    for s in (D/r['name']/'trace.jsonl').read_text().splitlines():
        row=json.loads(s)
        for v in row['meta']['checks']:
            o=obs[row['i'],v['c']]
            if row['q']<=o['q'] and o['target'] and v['label']=='dip':
                o['dip_report']=True
                if o['first_dip_q'] is None:o['first_dip_q']=row['q']
    return cache

def summarize(batches):
    ep=[r for b in batches for r in b['episodes']]
    ps=[r for b in batches for r in b['pieces']]
    obs=[r for b in batches for r in b['observer']]
    audits=[r['audit'] for r in batches]
    stats=summary(ep,ps)
    stats['observer']=obscheck59.summary(obs)
    stats['dip_event']=dict(truth=sum(bool(r['first_dip']) and r['target'] for r in obs),
        reports=sum(r['dip_report'] for r in obs),
        confirmed=sum(bool(r['first_dip']) and r['dip_report'] for r in obs),
        triggered=sum(bool(r['first_dip']) and r['trigger'] for r in obs))
    for k in ('slip','empty','held','dip','unknown'):
        sub=[p for p,o in zip(ps,obs,strict=True) if o['truth']==k and o['target']]
        stats['outcome_'+k]=dict(n=len(sub),**totals(sub,'attempted found retry_lift retry_carry retry_success passed'))
    stats['audit']=totals(audits,'effective_predictions effective_pickups overridden_pickups limited_pickups issued_changed_pickups clearance_applied retry_arm_packets checks assisted')
    return stats

def panel(sets):
    return {g:summarize([b for b in sets if b['entry']['job']['source']==g]) for g in ['Geo','End','BC','Head','Full']}

def align(rows):
    by_seed={}
    for b in rows:
        j=b['entry']['job']
        for row,x in zip(b['episodes'],b['states'],strict=True):
            loc=(j['anchor'],j['fork_sha'],j['state_sha'],row['slot'])
            origin,states=by_seed.setdefault(row['seed'],(loc,[]))
            assert loc==origin
            states.append(np.array(x))
    out=[]
    for seed,(loc,v) in sorted(by_seed.items()):
        diffs=np.stack([np.linalg.norm(a-b,axis=-1) for a,b in combinations(v,2)]).max((0,2))*1000
        out.append(dict(seed=seed,methods=len(v),slot=loc[-1],origin=loc[0],
                        t21_mm=float(diffs[0]),t25_mm=float(diffs[1]),aligned=bool(diffs[0]<=1.)))
    return out

def compare(a,b):
    return {field:pair({r['seed']:r[field] for r in a},{r['seed']:r[field] for r in b})
            for field in ('passed','continuous','fixed60','right','placement','native','separation')}

def run(out):
    raw=[load_batch(r) for r in items()]
    assert len(raw)==62
    for b in raw:
        assert [(r['slot'],r['color']) for r in b['pieces']]==[(r['slot'],r['color']) for r in b['observer']]
    main=[b for b in raw if b['entry']['job']['split']=='fresh']
    ep=[r for b in main for r in b['episodes']]
    assert len(ep)==len(CONDITIONS)*len(FRESH)==520 and set(FRESH)=={r['seed'] for r in ep}
    matched=align(main)
    ok={r['seed'] for r in matched if r['aligned']}
    assert all(r['methods']==13 for r in matched)
    trigger=[b for b in main if b['audit']['source']=='Full' and b['audit']['sd']==601]
    shadow=[b for b in raw if b['entry']['job']['split']=='observe']
    enabled=[r for b in trigger for r in b['episodes']]
    off=[r for b in shadow for r in b['episodes']]
    assert len(enabled)==len(off)==40
    match2=align(trigger+shadow)
    ok2={r['seed'] for r in match2 if r['aligned']}
    subset=lambda data,ids:[r for r in data if r['seed'] in ids]
    result=dict(primary=analyze(ep),groups=panel(main),observer=obscheck59.summary([v for b in main for v in b['observer']]),
        secondary={f:analyze(ep,f) for f in ('continuous','fixed60','first_only','right','native','placement')},
        n_aligned=len(ok),aligned=analyze(subset(ep,ok)) if ok else None,
        recovery=dict(n_aligned=len(ok2),enabled=summarize(trigger),shadow=summarize(shadow),
            paired=compare(enabled,off),aligned=compare(subset(enabled,ok2),subset(off,ok2)) if ok2 else None),
        controls={b['entry']['name']:summarize([b]) for b in raw if b['entry']['job']['split'] in ('guard','pilot','revision')},
        audit=dict(runs=len(raw),steps=sum(b['audit']['reprojected_steps'] for b in raw),
            restore_max=max(b['audit']['restore_max'] for b in raw),
            max_errors={k:max(b['audit']['max_error'][k] for b in raw) for k in raw[0]['audit']['max_error']},
            sha={b['entry']['name']:b['sha'] for b in raw},code=raw[0]['code']))
    out.mkdir(exist_ok=False)
    for k in ['episodes','pieces','observer']:
        table(out/(k+'.csv'),[r for b in raw for r in b[k]])
    table(out/'alignment.csv',matched)
    table(out/'recovery_alignment.csv',match2)
    dump(out/'audit.json',[b['audit'] for b in raw])
    dump(out/'summary.json',result)
    for g,s in result['groups'].items():
        print(g,*(k+'='+str(s[k]) for k in ('n','passed','fixed60','retried','with_retry','sep_steps')))
    print('aligned',len(ok),'recovery',result['recovery']['paired']['passed'])
    print('verified steps',result['audit']['steps'],'restore',result['audit']['restore_max'])

if __name__=='__main__':run(Path(sys.argv[1]))
