"""Start four bounded local Isaac sessions. The numbered JSON files contain experiment parameters."""
import os,time,json,subprocess,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from study51 import save,digest
L=Path('logs')
TASKS=('sort_blocks','sort_blocks','fruits_to_basket','buttons_contact')
N=(10,10,6,6)
def lane(g,name):
    time.sleep(9*g)
    key=f'{name}_g{g}'
    with (L/(key+'.launcher')).open('x') as f:
        subprocess.run(['bash','src/study57.sh'],env=dict(os.environ,RUN=key,GPU43=str(g),STUDY_TAG=name,
            TASK57=TASKS[g],SIZE57=str(N[g])),stdout=f,stderr=subprocess.STDOUT,check=True)
def main(name='v054s',*gpus):
    cards=[int(x) for x in gpus] if gpus else list(range(4))
    save(L/(name+'_start.json'),dict(cards=cards,tasks=TASKS,n=N,time=time.ctime(),
       code={k:digest('src/'+k) for k in ['start57.py','study57.sh','probe57.py','bench57.py']}))
    for g in cards:
        save(L/f'{name}_g{g}_00.json',dict(mode='idle',seeds=list(range(31000000+100*g,31000000+100*g+N[g])),packets=8))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda g:lane(g,name),cards))
if __name__=='__main__':main(*sys.argv[1:])
