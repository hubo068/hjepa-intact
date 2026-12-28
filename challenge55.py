"""Separately specified extrapolation to an unseen closure setting. No release."""
from pathlib import Path
import subprocess,time,os,sys
from concurrent.futures import ThreadPoolExecutor
from study51 import save,digest
from study53 import done
from stress55 import read
from study55w import wait
PLAN=Path('logs/v53c_plan.json')
def make():
    p=read('logs/v53b_plan.json')
    q=next(j for j in p['jobs'] if j['split']=='test' and j['A']==7 and j['seeds']==p['split']['test'][:10])
    jobs=[]
    for i,label in enumerate(['Joint','Obs','Fixed','Standard']):
        for k,(A,sd) in enumerate([(7,601),(7,602),(10,601),(10,602)]):
            jobs.append(dict(q,name=f'v53c_{label}_{sd}_{A}',label=label,sd=sd,A=A,
                cases=['weak']*10,bias=[[0,0,0]]*10,deltas=[[0.,0.]]*10,
                grip=[2.29]*10,round=i,gpu=(k+i)%4,packets=4+2*(A+26)+14))
    assert len(jobs)==16 and all(j['seeds']==p['split']['test'][:10] for j in jobs)
    save(PLAN,dict(jobs=jobs,ids=q['seeds'],created=time.ctime(),root=digest('logs/v53b_plan.json'),
        reason='Secondary paired weak-grasp stress panel. Never merged with the primary 720. New 2.29 raw closure target on the first attempt only; second unperturbed. First 10 test layouts in prespecified order. Joint vs Obs, Fixed, and Standard (both verifier and decision head fit without weak development data). 2 durations x 2 training seeds. No control tuning from any evaluation run.'))
def launch(g,name):
    time.sleep(8*g)
    key=name+'_lane'+str(g)
    with open('logs/'+key+'.launcher','x') as f:
        subprocess.run(['bash','src/study55c.sh'],env=dict(os.environ,STUDY_TAG='v53c',GPU43=str(g),RUN=key),
                       stdout=f,stderr=subprocess.STDOUT,check=True)
def run(name='v53c'):
    p=read(PLAN)
    wait(lambda:Path('logs/v53w_run.exit').exists(),9300)
    assert Path('logs/v53w_run.exit').read_text().strip()=='0'
    assert digest('logs/v53b_plan.json')==p['root']
    time.sleep(8)
    if name=='v53c':
        save(Path('logs/v53c_start.json'),dict(time=time.ctime(),plan=digest(PLAN),
            code={k:digest('src/'+k) for k in ['trial55c.py','probe55c.py','study55c.sh','challenge55.py']}))
    with ThreadPoolExecutor(4) as pool:
        fs=[pool.submit(launch,g,name) for g in range(4)]
        for f in fs:f.result()
    assert all(done(j) for j in p['jobs'])
    print('CHALLENGE_COMPLETE')
if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='register':make()
    else:run(*sys.argv[1:])
