"""Supplementary controlled starts. Freeze the first run's t=20 rigid body poses for both arms of each comparison."""
import os,sys,json,time,subprocess
from pathlib import Path
from study51 import save,digest

def plan(kind):
    tag='v054a_'+kind
    refs={'fruit':['v054x_g2_04_fruit','v054x_g2_06_fruit'],
          'sort1':['v054s_g0_03_block'],'sort2':['v054s_g0_05_block']}
    gpu=3 if kind=='sort1' else 2
    seq=[]
    for b,ref in enumerate(refs[kind]):
        src=Path('runs')/ref
        assert Path('logs',ref+'.exit').read_text().strip()=='0'
        seeds=json.loads((src/'config.json').read_text())['job']['seeds']
        for num in (0,1):
            path='v054x_g2_%02d'%(4+2*b+num) if kind=='fruit' else 'v054s_g%d_%02d'%(num,8+int(kind=='sort2'))
            job=json.loads(Path('logs',path+'.json').read_text())
            assert seeds==job['seeds'] and job['extend']
            seq.append(dict(name=f"{tag}_{len(seq):02}_{job['mode']}",reference=ref,sha=digest(src/'state.npz'),job=job))
    cfg=dict(tag=tag,planned=time.ctime(),gpu=gpu,num=len(seeds),task='fruits_to_basket' if kind=='fruit' else 'sort_blocks',
          sequence=seq,source_step=20,velocity='zeros',
          code={p:digest('src/'+p) for p in ('anchor57.py','probeanchor57.py','anchor57.sh','bench57.py','measure57.py','fruit57.py','sort57.py','block57.py')})
    save(Path('logs',tag+'_start.json'),cfg)
    print(tag,kind,'GPU',gpu,flush=True)
def launch(kind):
    tag='v054a_'+kind
    cfg=json.loads(Path('logs',tag+'_start.json').read_text())
    for p,h in cfg['code'].items():assert digest('src/'+p)==h
    with Path('logs',tag+'.launcher').open('x') as f:
        subprocess.run(['bash','src/anchor57.sh'],env=dict(os.environ,RUN=tag,GPU43=str(cfg['gpu']),STUDY_TAG=tag),
                             stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':
    assert sys.argv[2] in ('fruit','sort1','sort2')
    {'plan':plan,'launch':launch}[sys.argv[1]](sys.argv[2])
