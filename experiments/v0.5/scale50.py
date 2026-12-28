"""Frozen paired confirmation plan. Dry by default. Only --run schedules official physics."""
import argparse,random,hashlib,json,os,subprocess,time
from pathlib import Path
from protocol50 import SEEDS
from concurrent.futures import ThreadPoolExecutor

SAMPLE=random.Random(505001).sample(range(2000000,3000000),100)
ARMS=('noactor','full','masked','headonly')
assert not set(SEEDS)&set(SAMPLE)

def assignments(n,prefix):
    if n not in (2,4) or not prefix.replace('_','').isalnum():raise ValueError('invalid plan')
    for j,start in enumerate(range(0,len(SAMPLE),8)):
        for k,method in enumerate(ARMS[:n]):
            yield dict(gpu=(j*n+k+j//(4//n))%4,method=method,seeds=SAMPLE[start:start+8],
                       shard=j,name=f'{prefix}_{j:02d}_'+method)


def schedule(n,prefix):
    items=list(assignments(n,prefix))
    for j in range(0,len(items),4):
        group=items[j:j+4]
        assert len(set(t['gpu'] for t in group))==len(group)
        yield group


def invoke(x):
    d=Path('runs',x['name'])
    if (d/'brick_xyz.npy').is_file() and Path('logs',x['name']+'.exit').read_text().strip()=='0':return
    if d.exists():raise RuntimeError('partial run retained: '+str(d))
    env=dict(os.environ,RUN=x['name'],GPU43=str(x['gpu']),BATCH43=str(len(x['seeds'])),
             CROSS43='bench50',CAMERA_CHECK='1',SEEDS44=','.join(map(str,x['seeds'])),
             VAR44=x['method'],CASES44='clean')
    print('launch',x,flush=True)
    log=Path('logs',x['name']+'.log')
    with log.open('x') as f:
        subprocess.run(['bash','src/grasp04.sh'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    if not (d/'brick_xyz.npy').is_file() or 'COMPLETE44' not in log.read_text(errors='replace'):
        raise RuntimeError('incomplete: '+str(d))


def run(n,prefix):
    frozen=Path('logs/v050_frozen.sha256')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for wave in schedule(n,prefix):
            subprocess.run(['sha256sum','--quiet','-c',str(frozen)],check=True)
            jobs=[]
            for j,x in enumerate(wave):
                if (Path('runs')/x['name']/'brick_xyz.npy').is_file():continue
                if jobs:time.sleep(16)
                for _ in range(30):
                    resp=subprocess.check_output(['nvidia-smi','-i',str(x['gpu']),
                           '--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
                    used,util=map(int,resp.strip().split(','))
                    if used<1100 and util<5:break
                    time.sleep(3)
                else:raise RuntimeError('GPU busy, no new jobs scheduled')
                jobs.append(pool.submit(invoke,x))
            for f in jobs:f.result()
    audit(n,prefix)


def audit(n,prefix):
    from audit50 import OUT,heads,aggregate,paired,load_run
    import csv
    from scipy.stats import binomtest
    models=heads()
    rows=[]
    for job in assignments(n,prefix):
        rows.extend(load_run(job['method'],models,job['name'],job['seeds'],['clean']*len(job['seeds'])))
    assert len(rows)==len(SAMPLE)*n
    summary={k:aggregate([r for r in rows if r['variant']==k]) for k in ARMS[:n]}
    pairs=[]
    for a,b in [('noactor','full'),('noactor','masked'),('headonly','full'),('masked','full'),('noactor','headonly')]:
        if a not in summary or b not in summary:continue
        p=paired(rows,a,b)
        assert p['initial_max_mm']<1e-2
        ng,nl=len(p['gains']),len(p['losses'])
        p['exact_p']=float(binomtest(ng,ng+nl).pvalue) if ng+nl else 1.
        pairs.append(p)
    with (OUT/(prefix+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','method','success','steps','run','slot','retries','corrections'])
        for r in rows:w.writerow([r['seed'],r['variant'],int(r['success']),r['steps'],r['run'],r['i'],r['retries'],r['corrections']])
    (OUT/(prefix+'.json')).write_text(json.dumps(dict(summary=summary,pairs=pairs,seeds=SAMPLE),allow_nan=False,indent=2))
    print({k:v['success'] for k,v in summary.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arms',type=int,choices=[2,4],default=2)
    p.add_argument('--prefix',default='v050_paired100')
    op=p.add_mutually_exclusive_group()
    op.add_argument('--run',action='store_true')
    op.add_argument('--audit',action='store_true')
    args=p.parse_args()
    plan=list(schedule(args.arms,args.prefix))
    if args.run:run(args.arms,args.prefix)
    elif args.audit:audit(args.arms,args.prefix)
    else:print(json.dumps(plan,indent=2))
