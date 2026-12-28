"""Three independent random draws plus separately reported targeted regression checks."""
from pathlib import Path
import random,os,json,subprocess,sys,hashlib

METHODS=('geometry','delay','sensors','intact')
# No overlap with previous 0..99999 simulations. Each draw uses new pseudorandom seeds.
ROUNDS=[random.Random(s).sample(range(100000,1000000),4) for s in (4501,4502,4503)]
CONTROL=[58570,69676,43]
assert len(set(sum(ROUNDS,[])))==12

def schedule(k):
    # Rotate methods to avoid assigning each method to a specific device throughout.
    variants=sum(([METHODS[(k+r)%4]]*4 for r in range(3)),[])+[METHODS[k]]*3
    return dict(seeds=sum(ROUNDS,[])+CONTROL,variants=variants,
                cases=['clean']*12+['legacy','legacy','weak'])

def split_plan(k,part):
    positions={'a':[0,1,2,3,12,13,14],'b':list(range(4,12)),'all':list(range(15))}[part]
    return {field:[values[i] for i in positions] for field,values in schedule(k).items()}

def launch(k,gpu,prefix,part='all'):
    assert 0<=k<4 and 0<=gpu<4 and prefix.replace('_','').isalnum()
    plan=split_plan(k,part)
    name=f'{prefix}_{k}'
    assert not Path('runs',name).exists()
    env=dict(os.environ,RUN=name,GPU43=str(gpu),BATCH43=str(len(plan['seeds'])),CROSS43='bench45',CAMERA_CHECK='1',
             SEEDS44=','.join(map(str,plan['seeds'])),VAR44=','.join(plan['variants']),CASES44=','.join(plan['cases']))
    print(name,json.dumps(plan),flush=True)
    with Path('logs',name+'.log').open('x') as f:
        result=subprocess.run(['bash','src/grasp04.sh'],env=env,stdout=f,stderr=subprocess.STDOUT)
    raise SystemExit(result.returncode)

if __name__=='__main__':
    launch(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'v045_random',
           sys.argv[4] if len(sys.argv)>4 else 'all')
