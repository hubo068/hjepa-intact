"""Separate, confirmatory reach challenge after discovering loss on layout 8777485.
Freeze support logic and fresh streams before selecting 20 independent layouts.
"""
from pathlib import Path
import random,json,subprocess,time,sys,os
import numpy as np
from study51 import save,digest
from study53 import done,eligible
from concurrent.futures import ThreadPoolExecutor
TAG='v052far'
LOG=Path('logs')
SEEDS=random.Random(522414).sample(range(10100000,11100000),1600)
ORDER=['Full','Hold','BC','Head','Random']

def read(p):return json.loads(Path(p).read_text())
def ok(pts):
    radius=max(np.linalg.norm(pts[i,:2]+[.32165,.52518]) for i in (0,2))
    return eligible(pts) and radius>=.535
def scan(core,env,gpu,root):
    from bench44 import snapshot
    import torch
    candidates=[]
    take=[]
    for start in range(10*gpu,len(SEEDS),40):
        seeds=SEEDS[start:start+10]
        env.reset()
        for i,s in enumerate(seeds):
            core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
        init=snapshot(core)
        for slot,s in enumerate(seeds):
            pts=np.array([init[c+'_brick'][slot,:3] for c in ('red','yellow','green')])
            keep=ok(pts)
            candidates.append(dict(seed=s,points=pts.tolist(),eligible=keep))
            if keep:take.append(s)
        if len(take)>=5:break
    assert len(take)>=5
    print('FAR',len(candidates),take[:5],flush=True)
    save(root/'logs'/f'{TAG}_scan{gpu}.json',dict(candidates=candidates,selected=take[:5]))
def jobs(roots,groups,tag):
    js=[]
    for k,g in enumerate(groups):
        for b in [0,1]:
            for i,c in enumerate([0,2]):
                js.append(dict(name=f'{tag}_test_{g}_{b}_{c}',label=g,split='test',method=g,
                     arm=1,mode='free',color=c,packets=28,seeds=roots[10*b:10*b+10],gpu=(b*2+i+k)%4))
    return js
def register():
    old=read('logs/v052p_plan.json')
    repeat=jobs(old['split']['test'],['Hold'],'v052reg')
    save(LOG/(TAG+'_start.json'),dict(repeat=repeat,
        method='Extra same-panel regression explicitly exploratory, then independent far panel. No changes after registration.',
        screen='Per GPU take first five eligible in new stream. Initial minimum separation 65mm. Maximum red/green radius from right shoulder 535..585mm.',
        intervention='At step 115 if measured TCP within 30mm horizontally, at least 30mm high relative to latched target and measured jaw <=2.45, hold measured pose and last jaw command for 25 steps. No other pose interventions.',
        outcomes=['primary Full-BC stable success','primary Hold-Full final retention among all 40 requests',
                  'secondary Full-Head and Full-Random stable success','exploratory continuity through all 25 last steps'],
        groups=ORDER,seeds=SEEDS,time=time.ctime(),weights=read('logs/v052p_trained.json')['weights'],
        code={p:digest('src/'+p) for p in ('far53.py','reach53.py','reach53.sh','reachprobe53.py','net53.py','space53.py','worker53.py','features53.py')}))
def lane(g):
    time.sleep(13*g)
    name=f'{TAG}_lane{g}'
    with (LOG/(name+'.launcher')).open('x') as f:
        subprocess.run(['bash','src/reach53.sh'],env=dict(os.environ,RUN=name,GPU43=str(g),STUDY_TAG=TAG),
                       stdout=f,stderr=subprocess.STDOUT,check=True)
def run():
    for _ in range(1400):
        if (LOG/'v052p_resume.exit').exists():
            assert (LOG/'v052p_resume.exit').read_text().strip()=='0'
            break
        time.sleep(3)
    else:raise TimeoutError()
    time.sleep(5)
    meta=read(LOG/(TAG+'_start.json'))
    assert meta['seeds']==SEEDS and meta['groups']==ORDER
    for p,h in meta['code'].items():assert digest('src/'+p)==h
    primary=read('logs/v052p_plan.json')
    files=[LOG/f'{TAG}_scan{g}.json' for g in range(4)]
    with ThreadPoolExecutor(4) as pool:
        futures=[pool.submit(lane,g) for g in range(4)]
        for _ in range(500):
            for f in futures:
                if f.done():f.result()
            if all(p.exists() for p in files):break
            time.sleep(3)
        chosen=[]
        for path in files:
            rec=read(path)
            assert [item['seed'] for item in rec['candidates'] if ok(np.asarray(item['points']))][:5]==rec['selected']
            chosen.extend(rec['selected'])
        random.Random(522415).shuffle(chosen)
        assert len(set(chosen))==20 and not set(chosen)&set(sum(primary['split'].values(),[]))
        plan=dict(split=dict(**{**primary['split'],'test':chosen}),jobs=jobs(chosen,ORDER,TAG))
        save(LOG/(TAG+'_plan.json'),plan)
        print('FROZEN',time.ctime(),chosen,flush=True)
        for f in futures:f.result()
    assert all(done(j) for j in meta['repeat']+plan['jobs'])
    print('FAR_COMPLETE',time.ctime())
if __name__=='__main__':
    if sys.argv[1]=='prepare':register()
    elif sys.argv[1]=='run':run()
