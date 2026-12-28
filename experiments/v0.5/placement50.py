"""Replay release evidence. Mismatched-paper prompts are counterfactual checks only."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np
from verifier50 import verify
from audit44 import NAMES
from control44 import target
from protocol50 import NAMES as METHODS

ROOT=Path('runs')
PAPERS=['pink','yellow','green']


def in_range(row,c,j):
    xyz=np.array(row['objects'][NAMES[c]+'_brick'][:3])
    paper=np.array(row['objects'][PAPERS[j]+'_paper'][:3])
    return bool((np.abs(xyz-paper)<[.080,.120,.040]).all())


def read(d):
    slots=defaultdict(list)
    if not (d/'brick_xyz.npy').exists():return
    cfg=json.loads((d/'config.json').read_text())
    for row in map(json.loads,(d/'trace.jsonl').open()):slots[row['i']].append(row)
    for i,seq in slots.items():
        goals=next((np.array(e['goals']) for r in seq for e in r['events']
                    if e['kind']=='acquire' and 'goals' in e),None)
        if goals is None:continue
        for t,r in enumerate(seq):
            for e in r['events']:
                if e['kind']!='released' or e['leg']=='handoff':continue
                c=NAMES.index(e['color'])
                a=e['arm']
                for j in (c,(c+1)%3):
                    dest=target(goals,c,a) if j==c else goals[j,1]
                    # Preceding two frames are after opening, with free and clear commands.
                    record=dict(run=d.name,seed=cfg['seeds'][i],slot=i,block=c,paper=j,release=5*t,
                                observed=in_range(r,c,j),status='unknown',at=None,checked=None)
                    for u in range(t,min(t+19,len(seq))):
                        if u>t and any(v['kind']=='plan' and v['color']==NAMES[c] for v in seq[u]['events']):
                            break
                        history=np.array([s['det'] for s in seq[u-2:u+1]])
                        if c!=j:history[:,c,1]=history[:,j,1]
                        result=verify(history,c,dest)
                        if u==t:record['initial']=result['status']
                        record['reason']=result['reason']
                        if result['status']!='unknown':
                            record.update(at=u*5,status=result['status'],checked=in_range(seq[u],c,j))
                            break
                    yield record


def tally(items):
    decided=[x for x in items if x['at'] is not None]
    return dict(n=len(items),release_inside=sum(x['observed'] for x in items),
                immediate=Counter(x['initial'] for x in items),
                status=Counter(x['status'] for x in items),
                false_success=sum(not x['checked'] and x['status']=='confirmed' for x in decided),
                false_reject=sum(x['checked'] and x['status']=='rejected' for x in decided),
                unresolved=Counter(x['reason'] for x in items if x['at'] is None),
                median_steps=float(np.median([x['at']-x['release'] for x in decided])) if decided else None)


def main():
    data={}
    for label,dirs in [('archive',sorted(ROOT.glob('v045_*'))),
                       ('simulation',[ROOT/('v050_'+m) for m in METHODS])]:
        if label=='simulation' and not all((d/'brick_xyz.npy').exists() for d in dirs):continue
        rows=[x for d in dirs for x in read(d)]
        data[label]=dict(natural=tally([x for x in rows if x['block']==x['paper']]),
                         swapped=tally([x for x in rows if x['block']!=x['paper']]))
        print(label,data[label])
        data[label]['rows']=rows
    (ROOT/'v050_report/placement.json').write_text(json.dumps(data,indent=1,allow_nan=False))

if __name__=='__main__':main()
