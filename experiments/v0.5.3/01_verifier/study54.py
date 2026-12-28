"""V0.5.3 prospective layout and ablation plan. No result-dependent filtering."""
import os,subprocess,random,json,time,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from study51 import digest,save
import study53
LOG=Path('logs')
tag='v053'
SEEDS=random.Random(530711).sample(range(12000000,14000000),3200)
METHODS=['Mean','BC','Head','Full']
def load(p):return json.loads(p.read_text())
def scan(core,env,gpu):
    study53.SOURCES=SEEDS
    study53.collect(core,env,gpu,tag)
def motion(pts,c):
    # Six possible directions. Select once using the pre-action scene, never used as a controller input.
    r=[]
    for a in [90,-90,60,-60,120,-120,0,180]:
        d=.047*np.array([np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a))])
        p=pts[c,:2]+d
        near=min(np.linalg.norm(pts[k,:2]-p) for k in range(3) if k!=c)
        if .024<=p[0]<=.165 and -.575<=p[1]<=.048 and np.linalg.norm(p+[.32165,.52518])<.585 and near>=.067:
            r.append((float(near),d))
    return max(r,key=lambda x:x[0])[1].tolist() if r else None
def make(scans):
    allsel=sum((s['chosen'] for s in scans),[])
    pts={r['seed']:np.array(r['points']) for s in scans for r in s['candidates']}
    for s in scans:assert s['chosen']==[r['seed'] for r in s['candidates'] if study53.eligible(pts[r['seed']])][:30]
    assert len(allsel)==len(set(allsel))==120
    rng=random.Random(530712)
    rng.shuffle(allsel)
    sp=dict(train=[],val=[],test=[])
    jobs=[]
    for b in range(12):
        split='demo' if b<8 else 'test'
        bi=b if b<8 else b-8
        a=7 if bi%2==0 else 10
        seeds=allsel[10*b:10*b+10]
        if b<8:
            idx=rng.sample(range(10),2)
            for i,s in enumerate(seeds):sp['val' if i in idx else 'train'].append(s)
        else:sp['test']+=seeds
        cases=['clean','early','late','release']*2+(['clean','early'] if bi%4 in [0,3] else ['late','release'])
        flags=[(case,2*((i//4+bi//2+bi%2)%2)) for i,case in enumerate(cases)]
        for k in range(500):
            rng.shuffle(flags)
            if all(motion(pts[s],c) for s,(case,c) in zip(seeds,flags) if case in ('early','late')):break
        else:raise ValueError('No safe layout allocation')
        # Balance colour over cases and groups; each method sees the same trial.
        ca,cs=map(list,zip(*flags))
        delta=[motion(pts[s],c) if case in ('early','late') else [0.,0.] for s,c,case in zip(seeds,cs,ca)]
        for k,g in enumerate(['Geo'] if b<8 else METHODS):
            jobs.append(dict(name=f'{tag}_{split}_{g}_{bi}',label=g,split=split,A=a,colors=cs,cases=ca,
                   deltas=delta,seeds=seeds,gpu=(bi+k)%4,packets=50+2*a,round=bi//4 if b<8 else k+2))
    jobs.sort(key=lambda j:(j['round'],j['gpu']))
    return dict(split=sp,jobs=jobs)
def lane(g):
    time.sleep(12*g)
    name=tag+'_lane'+str(g)
    with (LOG/(name+'.launcher')).open('x') as f:
        subprocess.run(['bash','src/study54.sh'],env=dict(os.environ,RUN=name,GPU43=str(g),STUDY_TAG=tag),
                      stdout=f,stderr=subprocess.STDOUT,check=True)
def run():
    save(LOG/'v053_start.json',dict(seeds=SEEDS,order=METHODS,time=time.ctime(),code={p:digest('src/'+p) for p in ('study54.py','probe54.py','study54.sh')},
        protocol='40 independent layouts, four methods. 7/10 approach packets. Clean, early/late 47mm displacement, and deliberately released jaw. At most one retry when independently classified as not held. End of selected attempt: continuous last 25 steps (20mm up, 40mm near, no stable other). Three Full contrasts, paired exact test and Holm correction. Deploy seed 601.'))
    with ThreadPoolExecutor(4) as pool:
        fs=[pool.submit(lane,g) for g in range(4)]
        files=[LOG/f'{tag}_scan{g}.json' for g in range(4)]
        for _ in range(460):
            if all(p.is_file() for p in files):break
            if any(f.done() for f in fs):raise RuntimeError('interrupted scan')
            time.sleep(3)
        plan=make([load(p) for p in files])
        save(LOG/'v053_plan.json',plan)
        print('PLAN',time.ctime(),plan['split'],flush=True)
        for f in fs:f.result()
    assert all(study53.done(j) for j in plan['jobs'])
    print('COMPLETE',time.ctime())
if __name__=='__main__':run()
