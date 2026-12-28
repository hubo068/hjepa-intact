"""Paired forks. Simulator seeds fixed independently of outcomes."""
from study55 import LOG,read,save,digest,motion,random,study53,np,time,sys,os,subprocess,ThreadPoolExecutor
TAG='v53d'
SOURCES=random.Random(560001).sample(range(21000000,25000000),4000)
def scan(core,env,gpu):
    study53.SOURCES=SOURCES
    study53.collect(core,env,gpu,TAG)

def build():
    old=read(LOG/'v53b_plan.json')
    scans=[read(LOG/f'{prefix}_scan{g}.json') for prefix in ('v53b',TAG) for g in range(4)]
    pts={r['seed']:np.array(r['points']) for sc in scans for r in sc['candidates']}
    rng=random.Random(560002)
    ids=sum([sc['chosen'] for sc in scans[4:]],[])
    rng.shuffle(ids)
    split=dict(train=old['split']['train'],val=old['split']['val'],test=ids)
    assert len(ids)==120 and len(set(sum(split.values(),[])+old['split']['test']))==240
    assert all(study53.eligible(pts[s]) for s in sum(split.values(),[]))
    jobs=[]
    for g in range(4):
        sd,A=[(601,10),(602,7)][g%2]
        j=next(j for j in old['jobs'] if j['name']==f'v53b_test_Joint_{sd}_11_{A}')
        jobs.append(dict(j,name=f'{TAG}_pilot_{g}',gpu=g,split='pilot',edge=g>=2,
               grip=[0]*10,stage='pilot',order=['lift','relocate','search','relocate']))
    for part,ss in split.items():
        for b in range(len(ss)//10):
            seeds=ss[10*b:10*b+10]
            settings=[]
            for i,case in enumerate(['clean','low','low','edge','edge','high','far','weak','weak','late']):
                c=2*((i+b)%2)
                xy,z=dict(edge=(17,9),far=(26,14),high=(5,23)).get(case,(0,0))
                a=rng.randrange(4)*np.pi/2
                settings.append((case,c,[round(xy*np.cos(a)),round(xy*np.sin(a)),z],(2.295 if i==7 else 2.310) if case=='weak' else 0))
            for _ in range(500):
                rng.shuffle(settings)
                if all(motion(pts[s],c) for s,(case,c,_,_) in zip(seeds,settings) if case=='late'):break
            else:raise ValueError('late')
            cases,colors,bias,grip=map(list,zip(*settings))
            deltas=[motion(pts[s],c) if case=='late' else [0,0] for s,c,case in zip(seeds,colors,cases)]
            for k,A in enumerate((7,10)):
                order=['lift','relocate','search']
                rng.shuffle(order)
                if b==0 and part!='train':order+=['relocate']
                stages=['test','raw'] if part=='test' else ['dev']
                for stage in stages:
                    jobs.append(dict(name=f'{TAG}_{part}_{stage}_{b}_{A}',label='Joint',sd=601,split=part,
                       gpu=(b*2+k+b//2)%4,A=A,edge=stage!='raw',stage=stage,order=order if stage!='raw' else [],
                       seeds=seeds,colors=colors,cases=cases,deltas=deltas,bias=bias,grip=grip))
    assert len(jobs)==72
    return dict(jobs=jobs,split=split)
def lane(g,run):
    time.sleep(9*g)
    name=run+'_lane'+str(g)
    with (LOG/(name+'.launcher')).open('x') as log:
        subprocess.run(['bash','src/study56.sh'],env=dict(os.environ,RUN=name,GPU43=str(g),
             STUDY_TAG=TAG,RESTART56=run),stdout=log,stderr=subprocess.STDOUT,check=True)
def main(restart=None):
    run=restart or TAG
    if not restart:
        save(LOG/f'{TAG}_start.json',dict(start=time.ctime(),sources=SOURCES,code={n:digest('src/'+n) for n in ('study56.py','study56.sh','probe56.py')},
          protocol='80+20 previous dev, 120 new screened red/green layouts, each paired at A=7,10. Full_601 fixed. Three actions per same checkpoint incl. successes. Primary strict final success INTACT vs Obs by layout. Utility=success-.05*steps/250-.02*mm/1000. Costs after decision. 601,602,603 head replicas. No test tuning. Uncorrected additional first attempt.'))
    with ThreadPoolExecutor(4) as pool:
        fs=[pool.submit(lane,i,run) for i in range(4)]
        if not restart:
            for _ in range(900):
                if all((LOG/f'{TAG}_scan{i}.json').exists() for i in range(4)):break
                if any(f.done() for f in fs):raise RuntimeError('scan interrupted')
                time.sleep(2)
            save(LOG/f'{TAG}_plan.json',build())
            print('planned',time.ctime(),flush=True)
        for f in fs:f.result()
    print('complete',time.ctime(),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
