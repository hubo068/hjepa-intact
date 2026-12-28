"""Freeze job list before launch. Never overwrite attempts. First episodes only."""
import json, os, sys, subprocess, time, random, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
from itertools import product

LOG=Path('logs')
HEADS=['skill_intact','task_bc','history_intact','old','skill_bc','task_intact','history_bc','line']
DEV=random.Random(51001).sample(range(4000000,5000000),12)

def make_bound():
    return [dict(name=f'v051_bound_{m}',gpu=(i+i//4)%4,method=m,mode='bounded',seeds=DEV) for i,m in enumerate(HEADS)]

def launch(gpu,js,tag):
    if not js:return
    time.sleep(13*gpu)
    for _ in range(120):
        s=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        mem,util=map(int,s.split(','))
        if mem<1100 and util<5:break
        time.sleep(5)
    else:raise RuntimeError('GPU busy')
    name=tag+'_gpu'+str(gpu)
    file=LOG/(name+'.json')
    with file.open('x') as f:json.dump(js,f)
    env=dict(os.environ,RUN=name,GPU43=str(gpu),LANE_JOB=str(file.resolve()))
    print(time.ctime(),'launch',gpu,len(js),flush=True)
    logfile=LOG/(name+'.launcher')
    with logfile.open('x') as f:
        p=subprocess.run(['bash','src/persistent51.sh'],env=env,stdout=f,stderr=subprocess.STDOUT)
    assert p.returncode==0,(name,p.returncode)
    for j in js:
        assert Path('runs',j['name'],'results.json').is_file()
        assert (LOG/(j['name']+'.exit')).read_text().strip()=='0'
    print(time.ctime(),'complete',gpu,flush=True)

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('stage')
    arg.add_argument('--tag',required=True)
    p=arg.parse_args()
    assert p.tag.replace('_','').isalnum()
    if p.stage=='bounded':jobs=make_bound()
    else:
        from design51 import jobs_for
        jobs=jobs_for(p.stage,p.tag)
    assert len(set(j['name'] for j in jobs))==len(jobs)
    for j in jobs:
        assert not (Path('runs')/j['name']).exists(),j
        assert j['gpu'] in range(4)
    meta={k.name:hashlib.sha256(k.read_bytes()).hexdigest() for k in sorted(Path('src').glob('*5[12].*')) if k.is_file()}
    with (LOG/(p.tag+'_plan.json')).open('x') as f:json.dump(dict(jobs=jobs,files=meta),f,indent=1)
    with ThreadPoolExecutor(4) as pool:
        fs=[pool.submit(launch,k,[j for j in jobs if j['gpu']==k],p.tag) for k in range(4)]
        for f in fs:f.result()
    print('COMPLETE',len(jobs),sum(len(j['seeds']) for j in jobs))

if __name__=='__main__':main()
