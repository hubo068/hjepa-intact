"""Separate pre-test diagnostic. No changes to the 4-arm primary panel.
At execution, use the latest observed location as action origin, leaving Full's
features, raw outputs, measured-hand check, retarget schedule and gate identical.
"""
from pathlib import Path
import os,time,json,sys,subprocess
from concurrent.futures import ThreadPoolExecutor
from study51 import save,digest
LOG=Path('logs')
def load(p):return json.loads(Path(p).read_text())
def prepare():
    assert not list(Path('runs').glob('v053_test_*'))
    plan=load(LOG/'v053_plan.json')
    jobs=[]
    for j in plan['jobs']:
        if j['label']=='Full':
            jobs.append(dict(j,label='Direct',name=j['name'].replace('v053_test_Full','v53aux_test_Direct')))
    assert len(jobs)==4
    save(LOG/'v53aux_plan.json',dict(time=time.ctime(),primary=digest(LOG/'v053_plan.json'),
          model=digest('weights/v053/Full_601.pt'),verifier=digest('weights/v053/verifier.json'),
          reason='In development, learned calibration introduced >3mm mean error relative to camera target. Exploratory paired comparison, no ranking change in primary study.',
          protocol='40 same layouts, compare final strict success Direct vs Full. Direct uses the camera estimate as decoding origin, keeps Full network and retry gate unchanged.',
          jobs=jobs))
def gpu(g):
    time.sleep(10*g)
    name='v53aux_lane'+str(g)
    with (LOG/(name+'.launcher')).open('x') as log:
        subprocess.run(['bash','src/aux54.sh'],env=dict(os.environ,RUN=name,GPU43=str(g),STUDY_TAG='v053'),
              stdout=log,stderr=subprocess.STDOUT,check=True)
    if (LOG/(name+'.error')).is_file():raise RuntimeError(name)
def run():
    plan=load(LOG/'v53aux_plan.json')
    while not (LOG/'v053_resume.exit').exists():
        if list(LOG.glob('v053_active?.error')):raise RuntimeError('primary interrupted')
        time.sleep(5)
    assert (LOG/'v053_resume.exit').read_text().strip()=='0'
    assert digest(LOG/'v053_plan.json')==plan['primary'] and digest('weights/v053/Full_601.pt')==plan['model']
    assert digest('weights/v053/verifier.json')==plan['verifier']
    time.sleep(9)
    with ThreadPoolExecutor(4) as pool:list(pool.map(gpu,range(4)))
    for j in plan['jobs']:assert (LOG/(j['name']+'.exit')).read_text().strip()=='0'
    print('AUX_FINISHED',time.ctime())
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:run()
