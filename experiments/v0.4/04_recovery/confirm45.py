"""New-layout confirmation after freezing the contact guard. Separate from development."""
import os,random,subprocess,sys,json,time
from pathlib import Path
from protocol45 import ROUNDS

METHODS=('geometry','delay','intact','guarded')
DRAWS=[random.Random(s).sample(range(100000,1000000),4) for s in (4504,4505)]
SEEDS=sum(DRAWS,[])
assert len(set(SEEDS))==8 and not set(SEEDS).intersection(sum(ROUNDS,[]))


def plan(k):
    assert k in range(4)
    return [METHODS[k]]*4+[METHODS[(k+1)%4]]*4


def launch(k,run):
    assert not Path('runs',run).exists() and run.replace('_','').isalnum()
    env=dict(os.environ,RUN=run,GPU43=str(k),BATCH43='8',CROSS43='bench45',CAMERA_CHECK='1',
             SEEDS44=','.join(map(str,SEEDS)),VAR44=','.join(plan(k)),CASES44='clean')
    print(k,run,SEEDS,plan(k),flush=True)
    with Path('logs',run+'.log').open('x') as f:
        subprocess.run(['bash','src/grasp04.sh'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    if not Path('runs',run,'brick_xyz.npy').is_file():
        raise RuntimeError('missing first episode trajectory')


def audit():
    from audit45 import checked, dump, paired
    from detail45 import confusion
    rows=[]
    for k in range(4):
        run='v045_confirm_'+str(k)
        batch=checked(run)
        assert [(x['seed'],x['variant'],x['case']) for x in batch]==list(zip(SEEDS,plan(k),['clean']*8))
        for r in batch:
            r['round']=4 if r['seed'] in DRAWS[0] else 5
        rows.extend(batch)
    assert len(rows)==32 and len({r['controller'] for r in rows})==len({r['motion'] for r in rows})==1
    assert set(SEEDS).isdisjoint(json.loads(Path('runs/v045_train/summary.json').read_text())['seeds'])
    stats=dict(seeds=DRAWS,pairs=[paired(rows,m,'guarded') for m in METHODS[:-1]])
    for m in METHODS:
        group=[x for x in rows if x['variant']==m]
        ck=[c for x in group for c in x['checks']]
        stats[m]=dict(success=[sum(x['success'] for x in group if x['round']==j) for j in (4,5)],
                      decisions=confusion([(bool(c['truth']),c['recover']) for c in ck]),
                      retained=[(x['seed'],c['step'],c['truth']) for x in group for c in x['checks']
                                if c['score'] is not None and c['score']>=.5 and not c['recover']])
    dump('confirm',rows,stats)
    print(json.dumps(stats))


if __name__=='__main__':
    if len(sys.argv)>1:
        i=int(sys.argv[1])
        time.sleep(i*16)
        launch(i,sys.argv[2] if len(sys.argv)>2 else 'v045_confirm_'+str(i))
    else:
        audit()
