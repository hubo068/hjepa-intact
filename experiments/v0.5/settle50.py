"""Select matched starts using ONLY the pose before the first approach, never outcomes."""
import csv,json,random,itertools
from pathlib import Path
import numpy as np
from lane50 import JOBS, ARMS, SAMPLE, OUT

RNG=505002
RESERVE=random.Random(RNG).sample(range(3000000,4000000),96)
MM=.01
DEG=.01
STEM='v050_settled'
BRICKS=('red_brick','yellow_brick','green_brick')

def reserve():
    for w in range(len(RESERVE)//8):
        for k,method in enumerate(ARMS):
            yield dict(shard=13+w,gpu=(13+w+k)%4,name=f'{STEM}_{w:02d}_{method}',method=method,
                       seeds=RESERVE[w*8:w*8+8])

def protocol():
    return dict(primary=SAMPLE,extra_stream=RESERVE,rng=RNG,extra_jobs=list(reserve()),
      decision_step=20,max_pairwise_mm=MM,max_pairwise_degrees=DEG,
      selection='Keep the first 100 layouts in this order matching all three brick root positions and orientations across all 4 arms before step 21. No success or camera data are used in selection. Report all primary seeds. Last reserve batch may include unused seeds.',
      dispatch='Run reserve batches of eight only when needed. Start ceil(missing/8) batches per wave. Stop after reaching 100.')
    
def prefix(job):
    d=Path('runs',job['name'])
    cfg=json.loads((d/'config.json').read_text())
    n=len(job['seeds'])
    assert cfg['seeds']==job['seeds'] and cfg['variants']==[job['method']]*n and cfg['cases']==['clean']*n
    initial=json.loads((d/'initial.json').read_text())
    start=np.stack([initial[k] for k in BRICKS],axis=1)
    with (d/'trace.jsonl').open() as stream:
        commands=[[] for _ in range(n)]
        rest=[]
        for q in range(5):
            for i in range(n):
                row=json.loads(next(stream))
                assert row['i']==i and row['q']==q
                if q<4:
                    assert row['stage']=='settle'
                    commands[i].append(row['sent'])
                else:rest.append([row['objects'][k] for k in BRICKS])
    return start,np.array(rest),np.array(commands)

def spread(positions):
    distances=[]
    angles=[]
    for a,b in itertools.combinations(positions,2):
        distances.append(np.linalg.norm(a[:,:3]-b[:,:3],axis=1).max()*1000)
        x,y=a[:,3:7],b[:,3:7]
        dot=np.sum(x*y,axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
        angles.append(np.rad2deg(2*np.arccos(np.clip(abs(dot),0.,1.))).max())
    return float(max(distances)),float(max(angles))

def pairs(jobs):
    assert len(jobs)%4==0
    for j in range(0,len(jobs),4):
        group=jobs[j:j+4]
        assert {x['method'] for x in group}==set(ARMS)
        assert len({x['gpu'] for x in group})==4
        assert all(x['seeds']==group[0]['seeds'] for x in group)
        initial,rest,commands=(np.stack(z,axis=1) for z in zip(*map(prefix,group)))
        for s,pos,state,cmd in zip(group[0]['seeds'],initial,rest,commands):
            d0,a0=spread(pos)
            assert d0<=MM and a0<=DEG,(s,d0,a0)
            d,a=spread(state)
            sep=min(np.linalg.norm(p[:3]-q[:3]) for p,q in itertools.combinations(pos[0],2))*1000
            yield dict(seed=s,set='primary' if s in SAMPLE else 'supplement',
                       start_mm=d0,start_deg=a0,nearest_mm=float(sep),preaction_cmd_delta=float(np.ptp(cmd,axis=0).max()),
                       step20_mm=d,step20_deg=a,matched=bool(d<=MM and a<=DEG))

def selection(jobs):
    items=list(pairs(jobs))
    assert [r['seed'] for r in items]==(SAMPLE+RESERVE)[:len(items)]
    matched=[r['seed'] for r in items if r['matched']]
    for r in items:r['included']=r['seed'] in matched[:100]
    return items,matched[:100]

def write_selection(items):
    with (OUT/'settle.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)

if __name__=='__main__':print(json.dumps(protocol(),indent=2))
