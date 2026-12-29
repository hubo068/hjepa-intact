"""Offline development-only replay for two old simulation datasets, CPU only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import hashlib,json,random
from pathlib import Path
from collections import defaultdict
import numpy as np
import pyarrow.parquet as pq

TASKS=('pick_fruits_into_basket','press_button_in_order')
ROOT=Path('data/sim')
OUT=Path('runs/v054_replay')
VIEWS=['faceImg','leftImg','rightImg']
SPLIT=OUT/'split.json'

def files(task,i):
    assert task in TASKS
    root=ROOT/task
    return [root/f'data/chunk-000/episode_{i:06d}.parquet']+[
        root/f'videos/chunk-000/observation.images.{k}/episode_{i:06d}.mp4' for k in VIEWS]

def read(path):
    return path.read_text(encoding='utf8')

def load(path):
    return json.loads(read(path))

def save(path,data):
    with path.open('x',encoding='utf8') as f:json.dump(data,f,indent=1,allow_nan=False)

def manifest():
    # Do not read any episode content until the partition is frozen.
    out={}
    for t,task in enumerate(TASKS):
        n=load(ROOT/task/'meta/info.json')['total_episodes']
        assert n%10==0
        groups=defaultdict(list)
        links=defaultdict(list)
        for i in range(n):
            f=files(task,i)
            signature=tuple(p.stat().st_size for p in f)
            assert all(v>0 for v in signature)
            groups[signature].append(i)
            for p in f:
                st=p.stat()
                links[st.st_dev,st.st_ino].append(i)
        assert all(len(v)==1 for v in groups.values()),'duplicate file sizes, group before split'
        assert all(len(v)==1 for v in links.values()),'hardlink duplicate'
        rng=random.Random(570407+t)
        sp=dict(dev=[],val=[],holdout=[])
        for k in range(0,n,10):
            ids=list(range(k,k+10))
            rng.shuffle(ids)
            sp['dev']+=ids[:7];sp['val']+=ids[7:9];sp['holdout']+=ids[9:]
        assert sorted(sum(sp.values(),[]))==list(range(n))
        for v in sp.values():v.sort()
        out[task]=dict(**sp,seed=570407+t,n=n,unique_size_tuples=len(groups),
                       unique_inodes=len(links),protocol='7/2/1 per 10-ID block, file stat only before locking')
    return out

def split():
    fixed=manifest()
    if not SPLIT.exists():
        OUT.mkdir(exist_ok=True)
        save(SPLIT,fixed)
    assert fixed==load(SPLIT)
    return fixed

def data(task,i):
    sp=load(SPLIT)[task]
    if i not in sp['dev']+sp['val']:raise ValueError('episode not in development/validation')
    p=files(task,i)[0]
    table=pq.read_table(p,columns=['observation.state','action','timestamp','frame_index','episode_index'],use_threads=False)
    s,a,t,f,e=[np.stack(table[k].to_numpy()) for k in table.column_names]
    assert np.all(e==i) and np.array_equal(f,np.arange(len(t)))
    assert s.shape==a.shape==(len(t),28) and np.isfinite(s).all() and np.isfinite(a).all()
    return s,a,t

if __name__=='__main__':
    fixed=split()
    print(fixed,flush=True)
    np.set_printoptions(precision=5,suppress=True,linewidth=200)
    for task in TASKS:
        print(task,load(ROOT/task/'meta/info.json')['features']['action'])
        i=fixed[task]['dev'][0]
        s,a,t=data(task,i)
        print(i,len(t),t[:5],t[-1])
        print('S0',s[0]);print('A0',a[0]);print('S1',s[1])
        print('min',s.min(0));print('max',s.max(0))
        for k in (0,1,2):
            print('S-A',k,np.abs(s[k:]-a[:len(s)-k]).mean(0))
        print('sample',s[len(s)//2]);print('act',a[len(a)//2])
