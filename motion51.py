"""Attribute a missed single pickup to predicted setpoint, projection or tracking.
All comparisons are post-run. No poses are fed back to the policies.
"""
from collections import defaultdict,Counter
from pathlib import Path
import json
import numpy as np
from audit51 import save,table,load,OUT
from score51 import _tcp

def stats(j, profiles=None):
    folder=Path('runs')/j['name']
    m=j['method'].split('/')[-1].replace('_601','')
    raw=np.load(folder/'measured.npy')
    pts=np.load(folder/'centers.npy')
    a=j['arm']
    c=j['color']
    slots=defaultdict(list)
    for r in map(json.loads,(folder/'trace.jsonl').open()):slots[r['i']].append(r)
    def mm(arr):return np.linalg.norm(arr,axis=-1)*1000.
    for k,s in enumerate(j['seeds']):
        seq=slots[k][4:]
        hand=_tcp(raw[:,k,7:])
        obj=pts[19,k,c]
        trace=hand[20:]-pts[20:,k,c]
        issue=np.array([r['sent'] for r in seq]).reshape(-1,14)
        cmd=_tcp(issue[:,7:])
        nominal=_tcp(np.array([r.get('warped',r['sent']) for r in seq]).reshape(-1,14)[:,7:])
        timed=raw[20:,k,13]
        closure=hand[79]-obj
        grip=4.5-raw[19:139:5,k,13]
        if profiles is not None:
            prof=np.stack([mm(hand[19:]-pts[19:,k,c]), raw[19:,k,13],
                           (pts[19:,k,c,2]-obj[2])*1000.],axis=0)
            profiles[m].append(prof)
        flags=Counter(name for r in seq for step in r.get('safety',[]) for name in set(step))
        p=pts[19,k,0,:2]-pts[19,k,2,:2]
        axis=p/max(np.linalg.norm(p),1e-6)
        yield dict(seed=s,model=m,arm=a,color=c,slot=k,
            visible_both=all(seq[0]['det'][t][0][2]>=.45 for t in [0,2]),
            start_mm=float(mm(hand[19]-obj)),displacement_mm=float(mm(hand[79]-hand[19])),
            min_actual_mm=float(mm(trace).min()),min_cmd_mm=float(mm(cmd-obj).min()),
            min_nominal_mm=float(mm(nominal-obj).min()),avg_tracking_mm=float(mm(cmd-hand[20:]).mean()),
            end_mm=float(mm(closure)),end_xy_mm=float(mm(closure[:2])),end_z_mm=float(closure[2]*1000),
            jaw_at_80=float(timed[59]),jaw_at_95=float(timed[74]),
            min_jaw=float(timed.min()),reached_before_close=bool(mm(closure)<=40),
            mismatch_close=int(((grip>=.72)!=(grip/2.6>=.72)).sum()),
            mismatch_open=int(((grip<=.30)!=(grip/2.6<=.30)).sum()),
            zero_color_support=bool('x' in seq[0] and seq[0]['x'][133]==0),
            target_spacing_mm=float(mm(p)),signed_pos=float(hand[79,:2]@axis*1000.),
            vertical=float(hand[79,2]*1000.),projection_steps=sum(any(t) for r in seq for t in r.get('safety',[])),
            **{z:int(flags[z]) for z in ['xyz','angle','jaw','boundary','separation']})

def main():
    jobs=load('logs/v051_probe_plan.json')['jobs']
    rows=[]
    profiles=defaultdict(list)
    for j in jobs:
        if j['mode'] in ('geometry','free'):rows.extend(stats(j,profiles))
    assert len(rows)==480
    table('motion',rows)
    groups=defaultdict(dict)
    for r in rows: groups[r['model']][r['seed'],r['color']]=r
    summaries={}
    for m,lut in groups.items():
        assert len(lut)==40
        med={field:float(np.median([v[field] for v in lut.values()])) for field in next(iter(lut.values())) if field not in ('model','arm','slot','color','seed')}
        response=[lut[s,0]['signed_pos']-lut[s,2]['signed_pos'] for s,c in lut if c==0]
        summaries[m]=dict(medians=med,
            mismatch_close=sum(v['mismatch_close'] for v in lut.values()),
            mismatch_open=sum(v['mismatch_open'] for v in lut.values()),
            zero_color_support=sum(v['zero_color_support'] for v in lut.values()) if m!='geometry' else None,
            n_visible=sum(v['visible_both'] for v in lut.values()),
            n_close=sum(v['reached_before_close'] for v in lut.values()),
            n_command=sum(v['min_cmd_mm']<=40 for v in lut.values()),
            n_actual=sum(v['min_actual_mm']<=40 for v in lut.values()),
            direction_correct=sum(d>0 for d in response),median_along_mm=float(np.median(response)),
            mean_along_mm=float(np.mean(response)))
    pairs={}
    for a,b in [('T3','T1'),('T3','skill_intact'),('T4','T3'),('T2','skill_intact'),('T3','BC')]:
        vals={}
        for k in ('min_actual_mm','end_mm','end_xy_mm','end_z_mm'):
            d=np.array([np.mean([groups[a][s,i][k]-groups[b][s,i][k] for i in (0,2)]) for s,c in groups[a] if c==0])
            draws=np.random.default_rng(5207).choice(d,size=(20000,len(d))).mean(1)
            vals[k]=dict(mean=float(d.mean()),lower=int((d<0).sum()),ci=np.percentile(draws,[2.5,97.5]).tolist())
        pairs[a+' vs '+b]=vals
    save('motion.json',dict(groups=summaries,contrasts=pairs))
    save('profiles.json',{k:np.median(v,axis=0).round(3).tolist() for k,v in profiles.items()})
    for m,r in summaries.items():
        print(m,round(r['medians']['min_actual_mm'],2),r['n_close'],round(r['median_along_mm'],2))
if __name__=='__main__':main()
