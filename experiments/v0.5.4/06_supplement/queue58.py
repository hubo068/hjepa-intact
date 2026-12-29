"""Freeze jobs with digests, then publish an atomic request per GPU."""
from study58 import save,digest,lane,put,L
import json,time
from pathlib import Path

def job(split,b,source,timing,fix,edge=True,clearance=False):
    assert source in ('Geo','End','BC','Head','Full')
    anchor=f'v054s2_g{2+b}_{int(split=="fresh"):02d}_capture'
    assert (L/(anchor+'.exit')).read_text().strip()=='0'
    d=Path('runs')/anchor
    cfg=json.loads((d/'config.json').read_text())
    assert cfg['job']['split']==split
    rec=dict(mode='sort',packets=118,extend=True,source=source,split=split,b=b,time=timing,fix=fix,edge=edge,
        seeds=cfg['job']['seeds'],anchor=anchor,fork_sha=digest(d/'fork.npz'),state_sha=digest(d/'state.npz'))
    if clearance:rec['clearance']=True
    return rec

def freeze(tag,requests):
    study=[]
    for g,k,*args in requests:
        j=job(*args)
        study.append(dict(gpu=g,k=k,name=f'{lane(g)}_{k:02d}_sort',job=j))
    save(L/f'v054s2_{tag}.json',dict(study=study,time=time.ctime(),code={p.name:digest(p) for p in Path('src').glob('*58.py')}))
    for s in study:
        put(s['gpu'],s['k'],s['job'])
        print(s['name'],s['job']['source'],s['job']['time'],s['job']['fix'])
