"""V0.5.2 supplementary paired pickup panel. Split fixed before learning.
Run from /data/hubo/H-JEPA+INTACT with the project's env.
"""
from pathlib import Path
import argparse,os,time,sys,random,subprocess,json,hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from study51 import save,digest
TAG='v052p'
LOG=Path('logs')
# Four independent streams. No prior trials in this seed band.
SOURCES=random.Random(520622).sample(range(8100000,9100000),2400)
LABELS=('Geo','Old','One','Abs','Head','Full','BC','Random','Guard','Swap')
def eligible(pts):
    near=min(np.linalg.norm(pts[i,:2]-pts[j,:2]) for i,j in ((0,1),(0,2),(1,2)))
    radius=max(np.linalg.norm(pts[i,:2]+[.32165,.52518]) for i in (0,2))
    return bool(near>=.065 and radius<=.585)
def collect(core,env,gpu,tag):
    from bench44 import snapshot
    import torch
    f=Path(os.environ['PROJECT'])/'logs'/(tag+'_scan'+str(gpu)+'.json')
    rows=[]
    selected=[]
    # Screen only the initial XY positions, before any grasp or action.
    for start in range(gpu*10,len(SOURCES),40):
        seeds=SOURCES[start:start+10]
        env.reset()
        for i,s in enumerate(seeds):
            core.reset(seed=s,env_ids=torch.tensor([i],device=core.device,dtype=torch.int32))
        init=snapshot(core)
        for i,s in enumerate(seeds):
            p=np.array([init[k+'_brick'][i,:3] for k in ('red','yellow','green')])
            ok=eligible(p)
            rows.append(dict(seed=s,points=p.tolist(),eligible=ok,slot=i))
            if ok:selected.append(s)
        if len(rows)%50==0:print('SCREEN',time.ctime(),len(rows),len(selected),flush=True)
        if len(selected)>=30:break
    print('SCREENED',time.ctime(),len(rows),len(selected),flush=True)
    save(f,dict(candidates=rows,chosen=selected[:30]))
def panel(scans,tag):
    chosen=[s for scan in scans for s in scan['chosen']]
    for i,scan in enumerate(scans):
        assert [r['seed'] for r in scan['candidates'] if eligible(np.array(r['points']))][:30]==scan['chosen']
    assert len(chosen)==len(set(chosen))==120
    # Shuffle independent GPU channels together before allocating whole layouts.
    random.Random(520623).shuffle(chosen)
    split={'train':chosen[:80],'val':chosen[80:100],'test':chosen[100:]}
    jobs=[]
    for part,ids in split.items():
        for k,label in enumerate(LABELS if part=='test' else ['Geo']):
            for b in range(len(ids)//10):
                for i,c in enumerate((0,2)):
                    gpu=(b*2+i+k)%4
                    jobs.append(dict(name=f'{tag}_{part}_{label}_{b}_{c}',label=label,split=part,
                        method='geometry' if label=='Geo' else ('v052_fit/T3_601' if label=='Old' else label),
                        gpu=gpu,arm=1,mode='geometry' if label=='Geo' else 'free',color=c,
                        packets=28,seeds=ids[b*10:b*10+10]))
    return dict(split=split,jobs=jobs)
def lane(gpu,tag):
    time.sleep(13*gpu)
    name=tag+'_lane'+str(gpu)
    with (LOG/(name+'.launcher')).open('x') as f:
        subprocess.run(['bash','src/study53.sh'],env=dict(os.environ,STUDY_TAG=tag,GPU43=str(gpu),RUN=name),
                       stdout=f,stderr=subprocess.STDOUT,check=True)
def done(j):
    flag=LOG/(j['name']+'.exit')
    if not flag.exists():return False
    if flag.read_text().strip()!='0':raise RuntimeError(j['name'])
    return (Path('runs')/j['name']/'results.json').is_file()
def main(tag):
    assert tag.isalnum()
    for n in range(4):assert not (LOG/(tag+'_lane'+str(n)+'.launcher')).exists()
    save(LOG/(tag+'_start.json'),dict(tag=tag,seeds=SOURCES,groups=LABELS,
        method='4 independent initial pose streams, retain first 30 eligible in each. 80/20 train/val, 20 fresh paired tests. Bimanual learning constrained to right hand; hold left fixed. Same fixed 24 packets, no geometric path on learned trials.',
        primary=['Full-Head','Full-BC','Full-Random','Full-Abs','Full-One'],
        secondary=['Guard-Full','Full-Swap','Full-Old'],seed=601,
        source={p.name:digest(p) for p in Path('src').glob('*53.*') if p.is_file()}))
    with ThreadPoolExecutor(4) as pool:
        fs=[pool.submit(lane,g,tag) for g in range(4)]
        def wait(fn):
            for _ in range(2400):
                if fn():return
                for f in fs:
                    if f.done():f.result()
                time.sleep(3)
            raise TimeoutError(tag)
        try:
            scans=[LOG/(tag+'_scan'+str(g)+'.json') for g in range(4)]
            wait(lambda:all(p.is_file() for p in scans))
            plan=panel([json.loads(p.read_text()) for p in scans],tag)
            save(LOG/(tag+'_plan.json'),plan)
            print('PANEL',time.ctime(),plan['split'],flush=True)
            wait(lambda:all(done(j) for j in plan['jobs'] if j['split']!='test'))
            print('DEMONSTRATIONS_COMPLETE',time.ctime(),flush=True)
            save(LOG/(tag+'_demo.json'),dict(time=time.ctime(),plan=digest(LOG/(tag+'_plan.json'))))
            wait(lambda:all(done(j) for j in plan['jobs']))
            for f in fs:f.result()
            print('FINISHED',time.ctime(),len(plan['jobs'])*10,flush=True)
        except BaseException as e:
            print('STOP',repr(e),flush=True)
            (LOG/(tag+'_stop')).write_text(repr(e))
            raise
if __name__=='__main__':main(sys.argv[1])
