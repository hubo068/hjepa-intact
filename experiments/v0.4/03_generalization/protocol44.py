"""Frozen confirmatory plan. Run from project root after sourcing src/env.sh."""
import argparse,random,os,subprocess
from pathlib import Path

def settings(arm):
    # 12 untouched layouts. Match the same seed to the same slot in a separate process.
    seeds=random.Random(440227).sample(range(20000,100000),12)
    block=0 if arm in ('rules','both') else 1
    clean='rules' if arm in ('rules','waypoint') else 'both'
    return dict(SEEDS44=','.join(map(str,[43,43,43,43,13007,731]+seeds[block*6:block*6+6])),
                CASES44=','.join(['weak','wrong','cover','blind_retry','monitor','clean']+['clean']*6),
                VAR44=','.join([arm]*6+[clean]*6),BATCH43='12',CAMERA_CHECK='1',CROSS43='bench44')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['rules','waypoint','recovery','both'])
    p.add_argument('gpu',choices=list('0123'))
    p.add_argument('--prefix',default='v044_fixed')
    args=p.parse_args()
    assert args.prefix.replace('_','').isalnum()
    name=args.prefix+'_'+args.arm
    assert not (Path('runs')/name).exists()
    e=dict(os.environ,**settings(args.arm),GPU43=args.gpu,RUN=name)
    with (Path('logs')/(name+'.log')).open('x') as log:
        print(name,e['SEEDS44'],e['CASES44'],e['VAR44'],flush=True)
        out=subprocess.run(['bash','src/grasp04.sh'],stdout=log,stderr=subprocess.STDOUT,env=e)
        raise SystemExit(out.returncode)
