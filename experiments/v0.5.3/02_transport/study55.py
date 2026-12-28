"""V0.5.3 supplement. Deterministic development and sealed repeated-layout design."""
import os,sys,random,subprocess,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import study53
from study51 import save,digest
from study54 import motion
LOG=Path('logs')
TAG='v53b'
SOURCES=random.Random(553005).sample(range(15000000,19000000),3600)
METHODS=['Joint','Obs','Fixed','Head','BC','Mean']
SD=[601,602,603]
def scan(core,env,gpu):
    study53.SOURCES=SOURCES
    study53.collect(core,env,gpu,TAG)
def read(p):return json.loads(Path(p).read_text())
def panel(scans):
    ids=sum([r['chosen'] for r in scans],[])
    assert len(ids)==len(set(ids))==120
    pts={x['seed']:np.array(x['points']) for sc in scans for x in sc['candidates']}
    for r in scans:assert [x['seed'] for x in r['candidates'] if study53.eligible(pts[x['seed']])][:30]==r['chosen']
    rng=random.Random(553006)
    rng.shuffle(ids)
    split=dict(train=ids[:80],val=ids[80:100],test=ids[100:])
    panels=[]
    for b in range(12):
        seeds=ids[10*b:10*b+10]
        flags=[]
        for k,kind in enumerate(['clean','offset','high','edge','low','late','offset','high','edge','clean']):
            color=2*((b+k//6+(k%6 if k<6 else [0,1,2,3][k-6]))%2)
            # Within each pair of 10-layout panels every case is colour balanced.
            xy,z={'clean':(0,0),'low':(0,0),'late':(0,0),'offset':(12,0),
                  'high':(4,13),'edge':(17,9)}[kind]
            theta=rng.choice([0,90,180,270])
            flags.append((kind,color,[round(xy*np.cos(np.deg2rad(theta))),round(xy*np.sin(np.deg2rad(theta))),z]))
        for _ in range(500):
            rng.shuffle(flags)
            if all(motion(pts[s],c) for s,(kind,c,_) in zip(seeds,flags) if kind=='late'):break
        else:raise RuntimeError('late challenge unavailable')
        cases,colors,bias=map(list,zip(*flags))
        deltas=[motion(pts[s],c) if kind=='late' else [0.,0.] for s,c,kind in zip(seeds,colors,cases)]
        panels.append(dict(seeds=seeds,colors=colors,cases=cases,deltas=deltas,bias=bias))
    jobs=[]
    def enqueue(b,g,sd,idx,A,lane):
        de=b<10
        part='dev' if de else 'test'
        jobs.append(dict(name=f'{TAG}_{part}_{g}_{sd}_{b}_{A}',label=g,sd=sd,split=part,A=A,
                    gpu=(idx+lane)%4,packets=4+2*(A+26)+14,round=idx,**panels[b]))
    for b in range(10):
        for k,A in enumerate((7,10)):
            enqueue(b,'Develop',601,b//2,A,2*(b%2)+k)
    # Cyclic, unequal order across the three training replications.
    for h,sd in enumerate(SD):
        order=METHODS[h*2:]+METHODS[:h*2]
        for i,g in enumerate(order):
            for b in (10,11):
                for k,A in enumerate((7,10)):
                    enqueue(b,g,sd,5+h*len(order)+i,A,2*(b-10)+k)
    jobs.sort(key=lambda x:(x['round'],x['gpu']))
    assert len(jobs)==len({(j['round'],j['gpu']) for j in jobs})==92
    return dict(jobs=jobs,split=split,seeds=SD,methods=METHODS)
def lane(g,run):
    time.sleep(9*g)
    name=run+'_lane'+str(g)
    with (LOG/(name+'.launcher')).open('x') as log:
        subprocess.run(['bash','src/study55.sh'],env=dict(os.environ,RUN=name,GPU43=str(g),
             STUDY_TAG=TAG,RESTART55=run),stdout=log,stderr=subprocess.STDOUT,check=True)
def main(restart=None):
    run=restart or TAG
    if not restart:
        save(LOG/'v53b_start.json',dict(start=time.ctime(),sources=SOURCES,methods=METHODS,seeds=SD,
         development='100 paired layouts, 80 train/20 validation. Separate v053 40-layout verifier check.',
         protocol='20 other layouts x 2 approach durations x 3 training seeds x 6 methods. Single red/green, fixed geometry transfer, no forced release. Last 25 steps correct height >=20mm and distance <=40mm and no stable other after zero or one remedy. Secondary: held and horizontal object displacement >=60mm. First attempt lateral/vertical biases, late shift and deliberate lowered hand separated. Paired by layout after averaging speeds and training seeds. Joint vs other five with exact sign-flips and Holm. No tuning on test.',
         code={n:digest('src/'+n) for n in ('study55.py','study55.sh','probe55.py')}))
    with ThreadPoolExecutor(4) as pool:
        fs=[pool.submit(lane,i,run) for i in range(4)]
        if not restart:
            scans=[LOG/f'v53b_scan{g}.json' for g in range(4)]
            for _ in range(600):
                if all(f.is_file() for f in scans):break
                if any(f.done() for f in fs):raise RuntimeError('scan interrupted')
                time.sleep(2)
            plan=panel([read(p) for p in scans])
            old=read('logs/v053_plan.json')
            plan['pilot']=[dict(j,name='v53b_pilot_'+str(j['gpu'])) for j in old['jobs'] if j['label']=='Full']
            assert len(plan['pilot'])==4
            save(LOG/'v53b_plan.json',plan)
            print('PLAN',time.ctime(),plan['split'],flush=True)
        for f in fs:f.result()
    pp=read('logs/v53b_plan.json')
    assert all(study53.done(j) for j in pp['pilot']+pp['jobs'])
    print('COMPLETE',time.ctime(),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
