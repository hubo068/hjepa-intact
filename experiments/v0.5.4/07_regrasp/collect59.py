"""Build a verified, read-only score cache for completed Isaac simulation jobs."""
import sys,json,hashlib,time
from pathlib import Path
from study59 import L,D,digest
import obscheck59
from check59 import check
from metric59 import score,read,summary
import numpy as np

CACHE=Path('cache/v054c_audit')
TAGS=('pilot','guard','revision','main','observe')
def items(tags=TAGS):
    for tag in tags:
        manifest=read(L/f'v054c_{tag}.json')
        for r in manifest['study']:
            yield r

def key(name):
    return CACHE/(name+'.json')

def dump(path,obj):
    tmp=path.with_suffix('.part')
    if path.exists():raise FileExistsError(path)
    with tmp.open('x') as f:json.dump(obj,f,separators=(',',':'),allow_nan=False,default=lambda v:v.item())
    tmp.replace(path)

def collect(r):
    name=r['name'];d=D/name
    pk=key(name)
    if pk.exists():return
    assert (L/(name+'.exit')).read_text().strip()=='0'
    spec=read(d/'config.json')
    assert r['job']==spec['job'] and spec['job']==read(L/(name[:-5]+'.json'))
    if r['job']['split'] in ('fresh','observe'):
        hashes=read(d/'code59.json')
        for s in ['bench59','controller59','verifygrip59','gripplus59','worker59','retry59','retryplus59']:
            assert hashes[s+'.py']==digest(Path('src')/(s+'.py')),(name,s)
    audit=check(name)
    episodes,pieces=score(name)
    evidence=obscheck59.inspect(name)
    assert len(episodes)==10 and len(pieces)==len(evidence)==30
    assert sorted((e['seed'],e['color'],e['trigger']) for e in evidence)==sorted(
        (p['seed'],p['color'],p['attempted']) for p in pieces)
    assert audit['retry_starts']==sum(e['attempts'] for e in episodes)
    with np.load(d/'state.npz') as a:positions=a['objects'][[20,24],:,:,:3].transpose(1,0,2,3)
    sha={s:digest(d/s) for s in ('trace.jsonl','state.npz','config.json','restore.json','code59.json')}
    dump(pk,dict(entry=r,audit=audit,episodes=episodes,pieces=pieces,observer=evidence,
        states=positions.tolist(),sha=sha,code={p:digest(Path('src')/p) for p in
            ('metric59.py','obscheck59.py','check59.py','collect59.py')}))
    totals=summary(episodes,pieces)
    print('VERIFIED',name,totals['passed'],totals['attempts'],totals['all']['retry_success'],flush=True)

def main(watch):
    CACHE.mkdir(exist_ok=True)
    jobs=list(items())
    assert len(jobs)==len(set(r['name'] for r in jobs))
    while True:
        todo=[r for r in jobs if not key(r['name']).exists()]
        if not todo:break
        for r in todo:
            if (L/(r['name']+'.exit')).exists():collect(r)
        if not watch:break
        if all(key(r['name']).exists() for r in todo):break
        time.sleep(15)
    print('AUDIT',sum(key(r['name']).exists() for r in jobs),'of',len(jobs),flush=True)

if __name__=='__main__':main('--watch' in sys.argv)
