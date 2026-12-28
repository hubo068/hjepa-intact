"""Exploratory closing-time diagnostic. No effect on control or success labels."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from audit51 import load, table,save,OUT
from score51 import _tcp

def main():
    rows=[]
    by=defaultdict(list)
    for j in load('logs/v051_probe_plan.json')['jobs']:
        d=Path('runs')/j['name']
        m=np.load(d/'measured.npy')
        pts=np.load(d/'centers.npy')
        seqs=defaultdict(list)
        for line in map(json.loads,(d/'trace.jsonl').open()):seqs[line['i']].append(line)
        c=j['color']
        g=j['mode']+'_'+j['method'].split('/')[-1].replace('_601','')
        for i,s in enumerate(j['seeds']):
            hand=_tcp(m[:,i,7:])
            gap=np.linalg.norm(hand-pts[:,i,c],axis=-1)*1000
            cmd=np.array([r['sent'] for r in seqs[i]]).reshape(-1,14)[:,13]
            def first(mask):
                idx=np.flatnonzero(mask[20:])
                return int(idx[0]+21) if len(idx) else None
            t=first(m[:,i,13]<2.3)
            u=first(cmd<2.3)
            b=first(gap<=40.)
            x=dict(group=g,seed=s,color=c,near_step=b,first_cmd=u,first_measured=t,
                   cmd_early=u is not None and u<=80,early=t is not None and t<=80,
                   before_near=t is not None and (b is None or t<b),
                   gap_mm=float(gap[t-1]) if t is not None else None,
                   jaw80=float(m[79,i,13]),jaw95=float(m[94,i,13]))
            rows.append(x)
            by[g].append(x)
    assert len(rows)==720
    report={}
    for g,rs in by.items():
        def med(k):
            vs=[r[k] for r in rs if r[k] is not None]
            return float(np.median(vs)) if vs else None
        report[g]=dict(n=len(rs),closed=sum(r['first_measured'] is not None for r in rs),
                       early=sum(r['early'] for r in rs),cmd_early=sum(r['cmd_early'] for r in rs),
                       before_near=sum(r['before_near'] for r in rs),first_step=med('first_measured'),
                       distance_at_first_mm=med('gap_mm'),jaw80=med('jaw80'),jaw95=med('jaw95'))
    save('timing.json',report)
    table('timing',rows)
if __name__=='__main__':main()
