"""Start the minimum whole reserve batches needed to reach 100 paired settled states."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,subprocess,time,os
from lane50 import JOBS,LOG,PREFIX,OUT,check,complete,idle
from settle50 import reserve,selection,write_selection,protocol,STEM

def verify_plan():
    check()
    subprocess.run(['sha256sum','--quiet','-c',str(LOG/(STEM+'.sha256'))],check=True)
    assert json.loads((OUT/'reserve_plan.json').read_text())==protocol()

def launch(g,jobs):
    todo=[j for j in jobs if j['gpu']==g and not complete(j['name'])]
    if not todo:return
    assert all(not Path('runs',j['name']).exists() and not (LOG/(j['name']+'.log')).exists() for j in todo)
    time.sleep(18*g)
    idle(g)
    lane=f'{STEM}_gpu{g}_{time.time_ns()}'
    arg=LOG/(lane+'.json')
    with arg.open('x') as f:json.dump(todo,f)
    env=dict(os.environ,RUN=lane,GPU43=str(g),LANE_JOB=str(arg.resolve()))
    launchlog=LOG/(lane+'.launcher')
    print(time.ctime(),lane,'start',len(todo),flush=True)
    with launchlog.open('x') as f:
        subprocess.run(['bash','src/persistent50.sh'],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
    assert all(complete(j['name']) for j in todo)
    text=launchlog.read_text(errors='replace')
    assert 'Traceback (most recent call last)' not in text and 'Out of GPU memory' not in text
    print(time.ctime(),lane,'complete',flush=True)

def run():
    verify_plan()
    print(time.ctime(),'waiting for main cohort',flush=True)
    for _ in range(550):
        q=(LOG/(PREFIX+'.queue')).read_text(errors='replace')
        if 'Traceback' in q:raise RuntimeError('primary queue error')
        if 'COMPLETE 400' in q and all(complete(j['name']) for j in JOBS):break
        time.sleep(12)
    else:raise RuntimeError('primary run not finished')
    jobs=list(JOBS)
    extra=list(reserve())
    while True:
        verify_plan()
        items,seeds=selection(jobs)
        write_selection(items)
        print(time.ctime(),'layouts',len(items),'matched',sum(x['matched'] for x in items),'included',len(seeds),flush=True)
        if len(seeds)==100:break
        n=4*((100-len(seeds)+7)//8)
        if n>len(extra):raise RuntimeError('no more reserved seeds')
        todo,extra=extra[:n],extra[n:]
        jobs.extend(todo)
        with ThreadPoolExecutor(max_workers=4) as p:
            futures=[p.submit(launch,g,todo) for g in range(4)]
            for f in futures:f.result()
    (OUT/'settled_plan.json').write_text(json.dumps(dict(jobs=jobs,selected=seeds,all=items),indent=2))
    print(time.ctime(),'COMPLETE MATCHED 100',flush=True)

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--run']:run()
    else:print(json.dumps(protocol(),indent=2))
