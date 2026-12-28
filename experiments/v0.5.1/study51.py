"""Predeclared designated retrieval matrix and scheduling for the official simulation."""
import os, sys, json, hashlib, random, subprocess, time, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

# Three scans per card. Eligibility on historical V05 starts is about 28%.
SEEDS=random.Random(51002).sample(range(5000000,6000000),120)
TRAIN='v052_fit'
V51=['geometry','skill_intact','skill_bc','task_intact','task_bc','history_intact','history_bc']
V52=['T1','T2','T3','T4','BC']
LOG=Path('logs')
ROOT=Path('runs')

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p,data):
    if p.exists():raise FileExistsError(p)
    temp=p.with_suffix('.part')
    with temp.open('x') as f:json.dump(data,f,indent=1,allow_nan=False)
    temp.replace(p)

def screen(name):
    return [dict(name=f'{name}_survey_{k}',gpu=k%4,seeds=SEEDS[k*10:k*10+10],method='geometry',mode='screen',
              packets=5,arm=1) for k in range(12)]

def select(name):
    rows=[]
    for j in screen(name):
        root=ROOT/j['name']
        slots={i:[] for i in range(10)}
        assert json.loads((root/'config.json').read_text())['seeds']==j['seeds']
        for line in (root/'trace.jsonl').open():
            r=json.loads(line)
            slots[r['i']].append(r)
        for i,s in enumerate(j['seeds']):
            history=slots[i]
            assert len(history)==5
            # Offline panel assembly only. No resulting poses sent to controllers.
            pts=np.array([history[-1]['objects'][c+'_brick'][:3] for c in ('red','yellow','green')])
            near=min(np.linalg.norm(pts[a,:2]-pts[b,:2]) for a,b in ((0,1),(1,2),(0,2)))
            radius=np.linalg.norm(pts[[0,2],:2]+[.32165,.52518],axis=1).max()
            conf=np.array([r['det'] for r in history[-3:]])[:,[0,2],0,2]
            visible=bool((np.sum(conf>=.45,axis=0)>=2).all())
            flat=bool((np.abs(pts[:,2]+.240)<=.006).all())
            eligible=bool(radius<=.585 and near>=.065 and visible and flat)
            rows.append(dict(seed=s,slot=i,radius=float(radius),nearest=float(near),
                             visible=visible,flat=flat,eligible=eligible))
    choices=[row['seed'] for row in rows if row['eligible']]
    if len(choices)<20:raise RuntimeError(f'only {len(choices)} eligible, design new survey')
    return dict(source=rows,selected=choices[:20],eligible=len(choices),
        selection='First 20 in frozen seed order. Right shoulder max XY range .585m, separation .065m, both blocks seen in 2/3 last frames, settled roots. No outcomes.')

def plan(tag,selected):
    assert len(set(selected))==len(selected)==20
    jobs=[]
    def add(model,mode,halves,offset):
        trained=model in V52
        for b in halves:
            for i,c in enumerate([0,2]):
                g=(b*2+i+offset)%4
                method=TRAIN+'/'+model+'_601' if trained else model
                jobs.append(dict(name=f'{tag}_{mode}_{model}_{b}_{c}',gpu=g,method=method,arm=1,
                     color=c,mode=mode,packets=28,half=b,seeds=selected[10*b:10*b+10]))
    for k,m in enumerate(V51):
        add(m,'geometry' if m=='geometry' else 'free',[0,1],k)
    # Subsystems, first half only. Keep arm/slot/colour for each paired comparison.
    for k,mode in enumerate(('xyz','pose','active','jaw')):
        add('skill_intact',mode,[0],k)
        add('skill_bc',mode,[0],k+2)
    for k,m in enumerate(V52):add(m,'free',[0,1],k+1)
    for k,mode in enumerate(('xyz','jaw')):
        add('T3',mode,[0],k)
        add('BC',mode,[0],k+2)
    assert len({j['name'] for j in jobs})==len(jobs)==72
    assert all(len([j for j in jobs if j['gpu']==g])==18 for g in range(4))
    return jobs

def done(j):
    flag=LOG/(j['name']+'.exit')
    if not flag.exists():return False
    if flag.read_text().strip()!='0':raise RuntimeError('job failed: '+j['name'])
    return (ROOT/j['name']/'results.json').exists()

def waitfor(jobs,threads):
    for _ in range(2400):
        if all(done(j) for j in jobs):return
        for f in threads:
            if f.done():f.result()
        time.sleep(3)
    raise TimeoutError('waiting for jobs')

def lane(tag,g):
    time.sleep(g*13)
    name=tag+'_lane'+str(g)
    e=dict(os.environ,STUDY_TAG=tag,GPU43=str(g),RUN=name)
    with (LOG/(name+'.launcher')).open('x') as f:
        subprocess.run(['bash','src/study51.sh'],env=e,stdout=f,stderr=subprocess.STDOUT,check=True)

def main():
    tag=sys.argv[1]
    assert tag.replace('_','').isalnum()
    if any((ROOT/j['name']).exists() for j in screen(tag)):raise FileExistsError(tag)
    assert json.loads((ROOT/'v051_check/check.json').read_text())['passed']
    save(LOG/(tag+'_start.json'),dict(survey=screen(tag),planned=plan(tag,list(range(20))),
        design='Replace placeholder indices 0..19 by ordered eligible seeds. No post-hoc replacement.',
        hashes={p.name:digest(p) for p in Path('src').glob('*5[12].*') if p.is_file()}))
    with ThreadPoolExecutor(4) as pool:
        futures=[pool.submit(lane,tag,g) for g in range(4)]
        try:
            waitfor(screen(tag),futures)
            chosen=select(tag)
            jobs=plan(tag,chosen['selected'])
            print(time.ctime(),'chosen',chosen['eligible'],chosen['selected'],flush=True)
            save(LOG/(tag+'_plan.json'),dict(**chosen,jobs=jobs))
            waitfor([j for j in jobs if not j['method'].startswith('v052_')],futures)
            print(time.ctime(),'V051_COMMITTED',flush=True)
            # Score the primary V051 comparison before initiating model updates.
            from readscore51 import score_run
            preliminary={}
            for j in jobs:
                if j['method'].startswith('v052_'):continue
                scores=score_run(ROOT/j['name'])
                key=j['mode']+'_'+j['method']
                preliminary.setdefault(key,[]).extend(scores)
            save(ROOT/tag/'prior.json',preliminary)
            print('PICK_PRIOR',{k:[sum(v['success'] for v in vs),len(vs)] for k,vs in preliminary.items()},flush=True)
            if not (ROOT/TRAIN/'summary.json').exists():
                # Simulator workers have exited. Reserve a full training process on the card with most free VRAM.
                free=[int(z) for z in subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()]
                idx=int(np.argmax(free[:4]))
                print('Training card',idx,'free',free[idx],flush=True)
                if free[idx]<4400:raise RuntimeError('not enough training memory')
                with (LOG/(TRAIN+'.log')).open('x') as f:
                    subprocess.run([sys.executable,'-u','src/train52.py','--run',TRAIN,'--cache','cache/v052_sim'],
                         stdout=f,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(idx)))
            stats=json.loads((ROOT/TRAIN/'summary.json').read_text())
            for g in V52:
                key=g+'_601'
                assert digest(Path('weights')/TRAIN/(key+'.pt'))==stats['metrics'][key]['sha256']
            save(LOG/(tag+'_trained.json'),dict(hash=digest(ROOT/TRAIN/'summary.json')))
            print(time.ctime(),'V052_TRAINED',flush=True)
            waitfor(jobs,futures)
            for f in futures:f.result()
            print(time.ctime(),'COMPLETE',len(jobs)*10,flush=True)
        except BaseException as ex:
            print('STOP',repr(ex),flush=True)
            (LOG/(tag+'_stop')).write_text(repr(ex))
            raise

if __name__=='__main__':
    (ROOT/sys.argv[1]).mkdir()
    main()
