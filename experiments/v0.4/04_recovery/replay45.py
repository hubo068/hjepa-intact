"""Counterfactual single-query decisions from the archived images and proprioception.
The first change ends a comparable prefix. Later decisions are not scored as task wins.
"""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from contact45 import verdict,tip_risk,weak_visible
from learn45 import label,counts

def events(folder):
    d=folder
    cfg=json.loads((d/'config.json').read_text())
    streams={i:[] for i in range(len(cfg['seeds']))}
    for line in (d/'trace.jsonl').read_text().splitlines():
        x=json.loads(line)
        streams[x['i']].append(x)
    for i,rows in streams.items():
        prior=[]
        for j,x in enumerate(rows):
            if not j:continue
            last=rows[j-1]
            if last['stage'] in ('check','verify'):
                phase='grasp'
                prior=[]
            elif last['stage']=='carry' and prior:phase='carry'
            else:continue
            c=last['color']
            a=last['arm']
            gap=x['obs'][7*a+6]-last['sent'][-1][7*a+6]
            vis=x['wrist'][a]
            ans=verdict(phase,gap,vis,c,prior)
            secure=phase=='grasp' and weak_visible(last['sent'][-1][7*a+6],gap,vis,c)
            prior.append((gap,vis))
            y,dist,h=label(x)
            ob=x['objects'][['red','yellow','green'][c]+'_brick']
            axis=1-2*(ob[3]**2+ob[4]**2)
            tilted=axis<.35 and h[c]<.012
            alert=ans not in ('loaded','wrong_color')
            yield dict(run=d.name,i=i,seed=cfg['seeds'][i],case=cfg['cases'][i],
                       step=j*5,phase=phase,color=c,alert=alert,verdict=ans,
                       secure=bool(secure),unloaded=y,tip_risk=bool(alert and tip_risk(prior,c)),
                       tipped=bool(tilted),axis=axis,center_height_mm=float(h[c]*1000))
            if alert:prior=[]

def train_report():
    d=Path('runs/v045_train')
    x=list(map(json.loads,(d/'samples.jsonl').read_text().splitlines()))
    labels=np.array([row['recover'] for row in x])
    grid={}
    for variant in ('sensors','intact'):
        scores=np.array([row[variant+'_oof'] for row in x])
        grid[variant]={str(th):counts(labels,scores-th+.5) for th in (.5,.55,.6,.65,.7,.8,.9)}
    return grid

if __name__=='__main__':
    summary={'thresholds':train_report()}
    for name,roots in [('old',sorted(Path('runs').glob('v044_*'))),('dev',[Path('runs/v045_'+k) for k in ['arm','gate','stress','fix']])]:
        a=[x for d in roots if (d/'trace.jsonl').exists() and (d/'results.json').exists() for x in events(d)]
        stats={k:sum(x[k] for x in a) for k in ['tipped','alert','secure','tip_risk','unloaded']}
        stats.update(n=len(a),tp=sum(x['tipped'] and x['tip_risk'] for x in a))
        cases=[x for x in a if x['alert'] or x['tip_risk'] or x['tipped'] or x['secure']]
        summary[name]=dict(stats=stats,cases=cases)
        print(name,stats)
        for x in cases:
            if x['seed'] in (58570,69676) or x['tipped'] or x['tip_risk']:
                print(x['run'],x['seed'],x['step'],x['verdict'],x['tipped'],x['tip_risk'],round(x['center_height_mm'],1))
    Path('runs/v045_report/replay.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
