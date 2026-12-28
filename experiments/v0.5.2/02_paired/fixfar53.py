"""Keep the registered simulator, selection and controller. Cast only JSON flags.
Run from project root with the original far53.run coordinator still waiting for scans.
"""
from pathlib import Path
import re,sys,json,os,time,subprocess,runpy,ast
from concurrent.futures import ThreadPoolExecutor

def original(g,root):
    txt=(root/'logs'/f'v052far_lane{g}.launcher').read_text(errors='replace')
    assert 'BEGIN ' not in txt
    n,s=re.findall(r'^FAR (\d+) (\[.*?\])',txt,re.M)[0]
    return int(n),ast.literal_eval(s)

def probe():
    import far53 as src
    old=src.save
    root=Path(os.environ['PROJECT'])
    def save(path,data):
        g=int(os.environ['GPU43'])
        assert path.name==f'v052far_scan{g}.json'
        assert original(g,root)==(len(data['candidates']),data['selected'])
        for row in data['candidates']:
            row['eligible']=bool(row['eligible'])
        old(path,data)
    src.save=save
    runpy.run_path(str(root/'src'/'reachprobe53.py'),run_name='__main__')

def lane(g):
    time.sleep(13*g)
    name=f'v052far_retry{g}'
    script=Path('src/reach53.sh').read_text().replace('reachprobe53.py','fixfar53.py')
    with Path('logs',name+'.launcher').open('x') as log:
        subprocess.run(['bash','-c',script,'src/reach53.sh'],env=dict(os.environ,RUN=name,GPU43=str(g),STUDY_TAG='v052far'),
                       stdout=log,stderr=subprocess.STDOUT,check=True)

def retry():
    from far53 import read,done,LOG,digest,SEEDS,ORDER
    meta=read(LOG/'v052far_start.json')
    assert meta['seeds']==SEEDS and meta['groups']==ORDER
    for p,h in meta['code'].items():assert digest('src/'+p)==h
    assert not (LOG/'v052far_plan.json').exists()
    archived=LOG/'v052far_scan_attempt'
    archived.mkdir()
    for g in range(4):
        print('Original',g,original(g,Path('.')))
        p=LOG/f'v052far_scan{g}.part'
        assert p.read_text().strip().endswith('"eligible":')
        p.rename(archived/p.name)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lane,range(4)))
    plan=read(LOG/'v052far_plan.json')
    assert all(done(j) for j in meta['repeat']+plan['jobs'])
    print('REPLAY_COMPLETE',time.ctime())
if __name__=='__main__':
    if sys.argv[1]=='retry':retry()
    else:probe()
