"""Post-hoc paired guard check on a recorded request stream.

The original targets are frozen. Guard decisions see newly measured wrist
positions. This is not counted as independently replanned fresh activity.
"""
import json
from unittest.mock import patch
import numpy as np
from guard60 import Guard60
from guard61 import Guard61
from study61 import D,L,read,save,digest,publish
from crossplan60 import SOURCE

def schedule():
    job=read(D/SOURCE/'config.json')['job']
    assert job['seeds'][0]==58536557
    items=[]
    for g in (0,1):
        items.append((g,11,dict(mode='sort',op='guardcheck',source=SOURCE,
                    seeds=job['seeds'],sha=digest(D/SOURCE/'state.npz'),
                    first=295,last=590,order=['old','new'][::1 if g==0 else -1])))
    publish('guardcheck',items)


def run(env,policy,d,j,task):
    import crossing60 as replay
    src=d.parent/j['source']
    cfg=read(src/'config.json')
    trace=[r for r in map(json.loads,(src/'trace.jsonl').read_text().splitlines()) if r['i']==0]
    observe=replay.observe
    recent=[];records=[]
    def measured(*args):
        z=observe(*args)
        recent[:]=[z['arm'][0].copy()]
        return z
    guards={k:cls(cfg['home'][0]) for k,cls in [('old',Guard60),('new',Guard61)]}
    def change(mode,q,last,requests):
        state=recent[-1] if q>59 else np.array(trace[q]['obs'])
        v=trace[q]['meta']
        p=requests.copy();original=v['guard']
        if original['changed']:
            ix=7*original['arm']
            p[:,ix:ix+7]=original['before']
        result,row=guards[mode].apply(q,last,p,state,v)
        records.append(dict(q=q,mode=mode,info=row))
        return result
    with patch.object(replay,'observe',measured),patch.object(replay,'modify',change):
        replay.run(env,policy,d,j,task)
    save(d/'forecast.json',records)


def report():
    from outcomes61 import endpoint
    z=[]
    for row in read(L/'v054e_guardcheck.json')['jobs']:
        d=D/row['name'];orig=read(D/SOURCE/'config.json')
        assert (L/(d.name+'.exit')).read_text().strip()=='0'
        for mode in row['job']['order']:
            with np.load(d/(mode+'_roll.npz')) as t:
                v=endpoint(t['arm'][:,0],t['objects'][:,0],orig['objects'],orig['home'][0],[1,0,1])
                changes=[r['info']['mode'] for r in read(d/'forecast.json') if r['mode']==mode and r['info']['changed']]
                z.append(dict(**v,changes=changes,mode=mode,gpu=row['gpu']))
                print(row['gpu'],mode,round(v['min_mm'],2),v['near'],v['passed'],len(changes))
    save(D/'v054e_diagnostics'/'crossing.json',z)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='setup':schedule()
    else:report()
