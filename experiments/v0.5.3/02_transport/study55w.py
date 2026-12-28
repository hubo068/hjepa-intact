"""Graceful handoff after first-stage collection. Preserve the original 720-cell panel."""
from pathlib import Path
import subprocess,time,os,sys
from concurrent.futures import ThreadPoolExecutor
from study51 import save,digest
from study53 import done
from stress55 import PLAN,read
LOG=Path('logs')

def complete(j):return done(j)
def wait(condition,sec):
    for _ in range(sec//3):
        if condition():return
        time.sleep(3)
    raise TimeoutError('stage not finished')

def launch(g,tag):
    time.sleep(8*g)
    name=tag+'_lane'+str(g)
    with (LOG/(name+'.launcher')).open('x') as f:
        subprocess.run(['bash','src/study55w.sh'],env=dict(os.environ,STUDY_TAG='v53w',GPU43=str(g),RUN=name),
                       stdout=f,stderr=subprocess.STDOUT,check=True)
def run(tag='v53w'):
    p=read('logs/v53b_plan.json')
    support=read(PLAN)
    assert support['root']==digest('logs/v53b_plan.json')
    before=p['pilot']+[j for j in p['jobs'] if j['split']=='dev']
    held=[j for j in p['jobs'] if j['split']=='test']
    assert len(held)==72 and len(before)==24
    assert not (LOG/'v53b_test.json').exists()
    if tag=='v53w':
        wait(lambda:all(complete(j) for j in before) and (LOG/'v53b_fit.exit').exists(),2700)
        assert not list(LOG.glob('v53b_lane?.error'))
        assert not any((Path('runs')/j['name']).exists() for j in held)
        save(LOG/'v53w_start.json',dict(before=len(before),start=time.ctime(),primary=digest('logs/v53b_plan.json'),
            reason='Intentional process handoff while all initial simulators wait at the test barrier. v53b_stop makes those launchers exit through their study-aborted guard. No job interrupted, no held-out task started.',
            source={str(p):digest(p) for p in map(Path,['src/study55w.py','src/probe55w.py','src/study55w.sh','src/stress55.py','src/trial55.py'])}))
        save(LOG/'v53b_stop',dict(disposition='development complete, handoff for additional weak-grip collection, see v53w_start.json'))
        wait(lambda:(LOG/'v53b_run.exit').exists(),360)
        assert all('study aborted' in (LOG/f'v53b_lane{g}.error').read_text() for g in range(4))
        print('ALL DEVS COMPLETE; test panel untouched. Starting additional collection.',time.ctime(),flush=True)
        time.sleep(6)
    jobs=support['jobs']+held
    with ThreadPoolExecutor(4) as pool:
        fs=[pool.submit(launch,i,tag) for i in range(4)]
        for f in fs:f.result()
    assert all(complete(j) for j in jobs)
    print('COMPLETE',time.ctime(),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
