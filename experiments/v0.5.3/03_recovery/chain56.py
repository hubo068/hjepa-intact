"""Run from the project root in parallel with study56. Flags are append-only."""
import sys,os,time,json,subprocess
from pathlib import Path
from study51 import save,digest
from study56 import LOG,read
def seal(stage,extra=None):
    files=list(Path('src').glob('*56.*'))
    if stage in ('test','raw'):
        files.extend(Path('weights/v53d').glob('*.json'))
        assert len([p for p in files if p.suffix=='.json'])==9
    save(LOG/f'v53d_{stage}.json',dict(time=time.ctime(),evidence=extra,hashes={str(p):digest(p) for p in files}))
    print('SEALED',stage,time.ctime(),flush=True)
def wait(stage):
    plan=read(LOG/'v53d_plan.json')
    jobs=[j for j in plan['jobs'] if j['stage']==stage]
    assert jobs
    t=time.monotonic();last=-1
    while True:
        count=0
        for j in jobs:
            f=LOG/(j['name']+'.exit')
            if f.exists():
                assert f.read_text().strip()=='0',j['name']
                count+=1
        if count!=last:
            print(time.ctime(),stage,count,'/',len(jobs),flush=True)
            last=count
        if count==len(jobs):break
        assert not list(LOG.glob('v53d_lane?.error')) and time.monotonic()-t<9000
        time.sleep(5)
def run(cmd):
    print(cmd,flush=True)
    subprocess.run([sys.executable,'-B','-u','src/'+cmd[0],*cmd[1:]],check=True)
def main(first='pilot',last='test'):
    if first=='pilot':
        wait('pilot')
        run(['audit56.py','pilot'])
        info=read('runs/v53d_pilot_report/audit.json')
        assert info['n']==40 and info['max_between']<=1e-5 and info['repeat_n']==40
        if last=='pilot':return
        seal('dev',info)
    if first in ('pilot','dev'):
        wait('dev')
        run(['audit56.py','dev'])
    if first in ('pilot','dev','fit'):
        run(['fitvalue56.py','--data','cache/v53d/dev.jsonl','--weights','weights/v53d','--out','runs/v53d_fit'])
        if last=='fit':return
        from vote56 import Selector
        decide=Selector(Path('.'))
        for line in Path('cache/v53d/dev.jsonl').read_text().splitlines():
            r=json.loads(line)
            first_input={k:v for k,v in r['first'].items() if k not in ('ok','truth')}
            decisions=decide(first_input,r['hidden'],r['A'])
            assert len(decisions)==10
            assert decisions['Veto'][0]['action']==r['veto']
        evidence=dict(summary=digest('runs/v53d_fit/summary.json'),train=digest('cache/v53d/dev.jsonl'))
        for key in ['raw','test']:seal(key,evidence)
    if first!='score':
        wait('test');wait('raw')
        run(['audit56.py','test'])
    run(['score56.py','cache/v53d/test.jsonl','runs/v53d_report'])
    print('FINISHED',time.ctime(),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
