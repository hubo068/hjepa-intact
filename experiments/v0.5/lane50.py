"""Run the pre-specified 2x2 on four cards. Never overwrite a completed or partial run."""
from pathlib import Path
import os, json, time, subprocess, argparse
from concurrent.futures import ThreadPoolExecutor
from scale50 import assignments,SAMPLE,ARMS
from protocol50 import NAMES,SEEDS

PREFIX='v050_paired100'
OUT=Path('runs/v050_report')
LOG=Path('logs')
JOBS=list(assignments(4,PREFIX))

def plan():
    existing=set(SEEDS)
    for group in json.loads((OUT/'learning.json').read_text())['split'].values():
        if isinstance(group,dict):existing.update(group.get('seeds',[]))
    assert existing.isdisjoint(SAMPLE) and len(set(SAMPLE))==100
    assert len({(j['shard'],j['gpu']) for j in JOBS})==52
    assert all([s for j in JOBS if j['method']==m for s in j['seeds']]==SAMPLE for m in ARMS)
    return dict(layout_rng=505001,seeds=SAMPLE,case='clean',jobs=JOBS,units='percentage points',
      primary='First-episode success on each of 100 fixed layouts, capped at 600 steps',
      effects={'action':'((masked-noactor)+(full-headonly))/2',
               'recovery':'((headonly-noactor)+(full-masked))/2',
               'interaction':'full-headonly-masked+noactor','joint':'full-noactor'},
      uncertainty='Resample whole layouts jointly for percentile bootstrap 95% intervals, 50000 replicates. Exact two-sided binomial on discordant pairs, unadjusted.')

def check():
    subprocess.run(['sha256sum','--quiet','-c',str(LOG/(PREFIX+'.sha256'))],check=True)
    assert plan()==json.loads((OUT/'plan100.json').read_text())

def complete(name):
    d=Path('runs',name)
    flag=LOG/(name+'.exit')
    if not flag.is_file():return False
    log=(LOG/(name+'.log')).read_text(errors='replace')
    if flag.read_text().strip()!='0' or not (d/'brick_xyz.npy').is_file() or 'COMPLETE44' not in log:
        raise RuntimeError('incomplete '+name)
    if 'Traceback (most recent call last)' in log or 'Out of GPU memory' in log:raise RuntimeError(name)
    return True

def idle(gpu):
    for i in range(100):
        status=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used,utilization.gpu',
                                       '--format=csv,noheader,nounits'],text=True)
        used,util=map(int,status.strip().split(','))
        if used<1100 and util<5:return
        time.sleep(4)
    raise RuntimeError('GPU busy '+str(gpu))

def launch(gpu):
    time.sleep(18*gpu)
    for n in [8,4]:
        jobs=[j for j in JOBS if j['gpu']==gpu and len(j['seeds'])==n and not complete(j['name'])]
        if not jobs:continue
        assert all(not Path('runs',j['name']).exists() and not (LOG/(j['name']+'.log')).exists() for j in jobs)
        lane=f'{PREFIX}_gpu{gpu}_n{n}_{time.time_ns()}'
        file=LOG/(lane+'.json')
        with file.open('x') as f:json.dump(jobs,f)
        idle(gpu)
        env=dict(os.environ,RUN=lane,GPU43=str(gpu),LANE_JOB=str(file.resolve()))
        print(time.ctime(),lane,'launch',len(jobs),flush=True)
        logfile=LOG/(lane+'.launcher')
        with logfile.open('x') as f:
            proc=subprocess.run(['bash','src/persistent50.sh'],env=env,stdout=f,stderr=subprocess.STDOUT)
        log=logfile.read_text(errors='replace')
        if proc.returncode or 'Out of GPU memory' in log or 'Traceback (most recent call last)' in log:
            raise RuntimeError('launcher error '+lane)
        assert all(complete(j['name']) for j in jobs),lane
        print(time.ctime(),lane,'complete',flush=True)
        time.sleep(12+6*gpu)

def main():
    check()
    print(time.ctime(),'waiting for initial 96 episodes',flush=True)
    for _ in range(360):
        if all(complete('v050_'+m) for m in NAMES):break
        time.sleep(5)
    else:raise RuntimeError('pilot not complete')
    check()
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(launch,range(4)))
    check()
    assert all(complete(j['name']) for j in JOBS)
    print(time.ctime(),'COMPLETE 400',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',action='store_true')
    if p.parse_args().run:main()
    else:print(json.dumps(plan(),indent=2))
