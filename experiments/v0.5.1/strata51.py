"""Post-run sensitivity to settling, visibility and arm reach. Keep primary denominators."""
import json
from pathlib import Path
import numpy as np
from collections import defaultdict
from audit51 import load,save,table,settled,OUT,BRICKS
from score51 import _tcp

def entry(seq):
    r=seq[-1]
    assert r['q']==4
    pts=np.array([r['objects'][k][:7] for k in BRICKS])
    near=min(np.linalg.norm(pts[i,:2]-pts[j,:2]) for i,j in ((0,1),(1,2),(0,2)))
    radius=np.linalg.norm(pts[[0,2],:2]+[.32165,.52518],axis=1).max()
    conf=np.array([v['det'] for v in seq[-3:]])[:,[0,2],0,2]
    visible=bool((np.sum(conf>=.45,axis=0)>=2).all())
    flat=bool((np.abs(pts[:,2]+.240)<=.006).all())
    return pts,bool(radius<=.585 and near>=.065 and visible and flat)

def main():
    plan=load('logs/v051_probe_plan.json')
    scores=load(OUT/'picks.json')['rows']
    starts=defaultdict(list)
    eligibility=defaultdict(list)
    for j in plan['jobs']:
        if j['mode'] not in ('free','geometry'):continue
        seqs=defaultdict(list)
        with (Path('runs')/j['name']/'trace.jsonl').open() as f:
            for line in f:
                r=json.loads(line)
                if r['q']>4:break
                seqs[r['i']].append(r)
        for i,s in enumerate(j['seeds']):
            p,e=entry(seqs[i])
            starts[s].append(p)
            eligibility[s].append(e)
    ss=settled(starts)
    assert len(ss)==20 and all(r['n']==24 for r in ss)
    for r in ss:r.update(eligible=sum(eligibility[r['seed']]),eligible_all=all(eligibility[r['seed']]))
    masks=dict(all=set(starts),matched={r['seed'] for r in ss if r['matched']},
               matched_eligible={r['seed'] for r in ss if r['matched'] and r['eligible_all']},
               matched_including_partial={r['seed'] for r in load(OUT/'picks.json')['settled'] if r['matched']})
    stats=[]
    for name,seeds in masks.items():
        for g in sorted(set(r['label'] for r in scores)):
            rows=[r for r in scores if r['label']==g and r['mode'] in ('geometry','free') and r['seed'] in seeds]
            if not rows:continue
            assert len(rows)==len(seeds)*2
            stats.append(dict(panel=name,model=g,n=len(rows),red=sum(r['success'] and r['color']==0 for r in rows),
                            green=sum(r['success'] and r['color']==2 for r in rows),
                            wrong=sum(r['wrong'] for r in rows),wins=sum(r['success'] for r in rows),
                            close_mm=float(np.median([r['reach_closure_mm'] for r in rows])),
                            near_mm=float(np.median([r['min_mm'] for r in rows]))))
    cover=[]
    for d in ('train','val'):
        v=np.load('cache/v052_sim/'+d+'.npz')
        for c in range(3):
            for a in range(2):
                idx=(v['color']==c)&(v['arm']==a)
                j=v['x'][idx,121]
                cover.append(dict(split=d,color=c,arm=a,windows=int(idx.sum()),q4=int(((v['frame']==20)&idx).sum()),
                    grasp_windows=int(((v['stage']==1)&idx).sum()),close_threshold_diff=int(((j>=.72)!=(j/2.6>=.72)).sum()),
                    open_threshold_diff=int(((j<=.3)!=(j/2.6<=.3)).sum())))
    save('strata.json',dict(starts=ss,subsets={k:sorted(v) for k,v in masks.items()},scores=stats,coverage=cover))
    table('strata',stats)
    print('STRATA',{k:len(v) for k,v in masks.items()})
if __name__=='__main__':
    main()
    from timing52 import main as timing
    timing()
