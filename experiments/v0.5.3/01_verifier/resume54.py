"""Start a fresh Kit process after late module discovery failed in the scanner."""
from study54 import *
def launch(g):
    time.sleep(10*g)
    label=tag+'_active'+str(g)
    with (LOG/(label+'.launcher')).open('x') as log:
        subprocess.run(['bash','src/active54.sh'],env=dict(os.environ,STUDY_TAG=tag,GPU43=str(g),RUN=label),
            stdout=log,stderr=subprocess.STDOUT,check=True)
        if (LOG/(label+'.error')).exists():raise RuntimeError(label)
if __name__=='__main__':
    plan=load(LOG/'v053_plan.json')
    assert make([load(LOG/f'v053_scan{g}.json') for g in range(4)])==plan
    assert all(not (Path('runs')/j['name']).exists() for j in plan['jobs'])
    assert digest('src/trial54.py')==load(LOG/'v053_collect_clock.json')['sha']
    save(LOG/'v053_resume.json',dict(time=time.ctime(),plan=digest(LOG/'v053_plan.json'),
        code={p.name:digest(p) for p in Path('src').glob('*54.py')}))
    with ThreadPoolExecutor(4) as pool:list(pool.map(launch,range(4)))
    assert all(study53.done(j) for j in plan['jobs'])
    print('ALL_DONE',time.ctime())
