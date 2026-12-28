"""Freeze stages, layout order and targeted interventions before new rollouts."""
import os,sys,subprocess,random,time,hashlib,json
from pathlib import Path

NAMES=('geometry','endpoint','reset','history','task','skills','verified','full','rules','noactor','masked','headonly')
SEEDS=random.Random(5001).sample(range(1000000,2000000),5)+[49270,599802,43]
CASES=['clean']*7+['short_place']
assert len(set(SEEDS))==8

def launch(k,part):
    assert part in (0,1,2) and k in range(4)
    method=NAMES[4*part+k]
    name='v050_'+method
    if Path('runs',name).exists():raise FileExistsError(name)
    env=dict(os.environ,RUN=name,GPU43=str(k),BATCH43='8',CROSS43='bench50',CAMERA_CHECK='1',
          SEEDS44=','.join(map(str,SEEDS)),VAR44=method,CASES44=','.join(CASES))
    print(name,SEEDS,CASES,flush=True)
    with Path('logs',name+'.log').open('x') as f:
        subprocess.run(['bash','src/grasp04.sh'],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    if not Path('runs',name,'brick_xyz.npy').is_file():raise RuntimeError('missing trajectory: '+name)

if __name__=='__main__':
    gpu=int(sys.argv[1])
    time.sleep(16*gpu)
    for part in [int(sys.argv[2])] if len(sys.argv)>2 else [0,1,2]:
        if part:time.sleep(12+gpu*6)
        launch(gpu,part)
