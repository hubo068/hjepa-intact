"""Descriptive selection audit. Only the prefix at or before first alert is eligible."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from outcomes61 import logs,COL
from queue61 import sources,events
from study61 import D,L,save,read,DEV,FRESH
from obscheck59 import reference


def intake(src,job):
    d=D/src
    assert (L/(src+'.exit')).read_text().strip()=='0'
    rows=logs(d/'trace.jsonl')
    cfg=read(d/'config.json')
    with np.load(d/'state.npz') as f:arm,obj=f['arm'],f['objects']
    for i,(seed,first) in enumerate(zip(job['seeds'],events(src))):
        tr=rows[i];stop=first['q'] if first else 117
        kind='none' if not first else ('risk' if first['alarm'] else 'control')
        challenge=job['challenge'][i]
        before=[v['meta']['challenge'] for v in tr[:stop+1] if 'challenge' in v['meta']]
        prefix=[]
        for c in range(3):
            lo=4+28*c
            if lo+23>stop:break
            target=next(v for v in tr[lo]['meta']['active'] if v['c']==c)
            b=obj[:,i,cfg['objects'].index(COL[c]+'_brick')]
            truth=[]
            for q in range(lo+23,min(stop,lo+32)+1):
                truth.append(reference(arm[:q*5,i],b[:q*5],c,q,28*c)['truth'])
            prefix.append(dict(c=c,target='goal' in target,physical=truth,observed=len(truth)))
        event=None
        if first:
            assert first['c']==prefix[-1]['c'] and prefix[-1]['target']
            event=dict(c=first['c'],q=stop,truth=prefix[-1]['physical'][-1],label=first['label'])
        yield dict(seed=seed,split=job['split'],kind=kind,assigned=challenge,applied=before[0] if before else None,
                   event=event,prefix=prefix)


def run(root):
    cases=[r for src,j in sources(('train','val','fresh')) for r in intake(src,j)]
    assert len(cases)==len(set(x['seed'] for x in cases))==len(DEV+FRESH)
    summary={}
    for k in ('train','val','fresh'):
        rows=[r for r in cases if r['split']==k]
        assert k!='fresh' or all(x['applied'] is None and x['kind']!='control' for x in rows)
        summary[k]=dict(layouts=len(rows),kind=Counter(r['kind'] for r in rows),
          perturbations=Counter(r['applied'][1] if r['applied'] else 'none' for r in rows),
          truth=Counter(r['event']['truth'] for r in rows if r['event']),
          alerts=Counter(r['event']['truth']+'/'+r['event']['label'] for r in rows if r['kind']=='risk'),
          missing_targets=sum(not item['target'] for r in rows for item in r['prefix']),
          no_event=[r['seed'] for r in rows if not r['event']])
    save(root,dict(cases=cases,summary=summary))


if __name__=='__main__':run(Path(sys.argv[1]))
