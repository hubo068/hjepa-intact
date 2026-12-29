"""All simulation plans live in project logs. No test-set data are loaded."""
from pathlib import Path
import time,os,subprocess,json,sys
from study51 import save,digest

L=Path('logs')

def lane(g):
    return f'v054s2_g{g}'

def put(g,k,job):
    save(L/f'{lane(g)}_{k:02d}.json',job)

def launch(g):
    assert g in range(4)
    name=lane(g)
    save(L/(name+'_start.json'),dict(time=time.ctime(),gpu=g,num=10,task='sort_blocks',
        code={p.name:digest(p) for p in Path('src').glob('*58.*')}))
    with (L/(name+'.launcher')).open('x') as f:
        subprocess.run(['bash','src/launch58.sh'],env=dict(os.environ,GPU43=str(g),RUN=name),check=True,
                       stdout=f,stderr=subprocess.STDOUT)
if __name__=='__main__':launch(int(sys.argv[1]))
