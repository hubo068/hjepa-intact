"""Post-hoc paired regression on known layouts. Never merge with the random score."""
import os, json, sys, subprocess
from pathlib import Path

SEEDS = [49270, 58570, 69676, 43, 110187, 152389, 652147, 878001]
CASES = ['clean']*3+['weak']+['clean']*4
METHODS = ('intact','guarded')
RUNS = {'intact':'v045_post_intact','guarded':'v045_post_guarded2'}


def launch(method,gpu):
    assert method in METHODS and gpu in range(4)
    run=RUNS[method]
    assert not Path('runs',run).exists()
    env=dict(os.environ, RUN=run,GPU43=str(gpu),BATCH43=str(len(SEEDS)),CROSS43='bench45',
             CAMERA_CHECK='1',SEEDS44=','.join(map(str,SEEDS)),VAR44=method,CASES44=','.join(CASES))
    with Path('logs',run+'.log').open('x') as f:
        subprocess.run(['bash','src/grasp04.sh'],check=True,stdout=f,stderr=subprocess.STDOUT,env=env)
    if not (Path('runs')/run/'brick_xyz.npy').is_file():
        raise RuntimeError(f'{run}: simulator closed before writing trajectories')


def audit():
    from audit45 import checked, dump, paired
    from detail45 import confusion
    from contact45 import strong_contact
    rows=[]
    for method in METHODS:
        batch=checked(RUNS[method])
        assert [(x['seed'],x['case'],x['variant']) for x in batch]==list(zip(SEEDS,CASES,[method]*len(SEEDS)))
        rows.extend(batch)
    assert len({r['controller'] for r in rows})==len({r['motion'] for r in rows})==1
    stats=paired(rows,*METHODS)
    replays = {}
    for group in ('random','probes'):
        original=json.loads((Path('runs/v045_report')/(group+'.json')).read_text())['rows']
        scored=[(r['seed'],c) for r in original if r['variant']=='intact'
                for c in r['checks'] if c['score'] is not None]
        changes=[]
        for r in original:
            if r['variant']!='intact':
                continue
            trace=Path('runs')/r['run']/'trace.jsonl'
            stream=[x for x in map(json.loads,trace.read_text().splitlines()) if x['i']==r['i']]
            for c in r['checks']:
                if not c['recover'] or c['score'] is None:
                    continue
                j=c['step']//5
                finger=7*c['arm']+6
                gap=stream[j]['obs'][finger]-stream[j-1]['sent'][-1][finger]
                if strong_contact(gap,c['rule']):
                    changes.append(dict(seed=r['seed'],step=c['step'],truth=c['truth'],gap=gap))
        replays[group]=dict(scored=len(scored),changed=changes,
                            actual=confusion([(bool(c['truth']), c['recover']) for _,c in scored]))
    stats['single_step_replay']=replays
    for m in METHODS:
        ck=[c for r in rows if r['variant']==m for c in r['checks'] if c['score'] is not None]
        stats[m]=dict(executed=confusion([(bool(c['truth']), c['recover']) for c in ck]),
                      raw=confusion([(bool(c['truth']), c['score']>=.5) for c in ck]),
                      retained=sum(c['score']>=.5 and not c['recover'] for c in ck))
    print(json.dumps(stats))
    dump('post',rows,stats)


if __name__=='__main__':
    if len(sys.argv)==1:
        audit()
    else:
        launch(sys.argv[1],int(sys.argv[2]))
