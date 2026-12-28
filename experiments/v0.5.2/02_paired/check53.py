"""Validate the deployment path on known validation demonstration frames.
Only release the pre-registered weight IDs after this check succeeds.
"""
import sys,json,base64,hashlib
from pathlib import Path
import numpy as np
import torch
from study51 import save
from worker53 import Engine
from worker44 import decode as images
from space53 import tools,features
from net53 import sha
from features53 import Stream53
from sort04 import detect

def read(p):return json.loads(Path(p).read_text())
def main():
    meta=read('cache/v052p/metadata.json')
    norm=read('artifacts/v01/norm.json')
    sums=read('runs/v052p_fit/summary.json')
    keys={}
    for k,item in sums['metrics'].items():
        keys[k]=sha(Path('weights')/'v052p'/(k+'.pt'))
        assert item['sha256']==keys[k] and item['variance_rows_frozen'] and item['other_modules_frozen']
    assert len(keys)==18
    data=np.load('cache/v052p/val.npz')
    picks=[]
    ii=[]
    # Include static start, transitions and late hold. No test data.
    select=set(meta['summary']['val']['seeds'][:3])
    assert len(select)==3
    records={}
    for item in meta['episodes']:
        if item['split']!='val' or item['seed'] not in select:continue
        seed,c,i=item['seed'],item['color'],item['slot']
        root=Path('runs')/item['run']
        stream=Stream53(norm)
        for r in map(json.loads,(root/'trace.jsonl').open()):
            if r['i']!=i:continue
            q=r['q']
            rgb=[base64.b64encode((root/f'{i}_{q:03}_{k}.jpg').read_bytes()).decode() for k in range(3)]
            ims=images(rgb)
            state=np.asarray(r['obs'])
            d=stream.read(q,state,ims,detect(ims[0]),r['stage'],c)
            if q not in (4,10,12,15,16,17,19,22,24,27):continue
            idx,=np.flatnonzero((data['seed']==seed)&(data['q']==q)&(data['color']==c))
            for k in ('x','prev','anchor','target'):
                records[k]=max(records.get(k,0.),float(abs(data[k][idx]-d[k]).max()))
            picks.append(dict(**{k:v.tolist() for k,v in d.items()},q=q,color=c,state=state.tolist(),rgb=rgb))
            ii.append(idx)
    assert len(ii)==60 and max(records.values())<1e-5,records
    engine=Engine('Full')
    pred=[]
    for i in range(0,len(picks),10):pred.extend(engine.run(picks[i:i+10])['arm_cmd'])
    on=tools(np.array(pred))
    from space53 import decode
    offline=[]
    with torch.inference_mode():
        te=lambda v:torch.as_tensor(v,dtype=torch.float32,device='cuda')
        for b in range(0,len(ii),10):
            jj=ii[b:b+10]
            d=[te(data[k][jj]) for k in ('z','anchor','prev','x')]
            e=te(features(*(data[k][jj] for k in ('q','color','target','state'))))
            raw=engine.head(engine.model.control,*d,e).cpu().numpy()
            offline.extend(decode(raw,data['target'][jj]))
    delta=on-tools(np.array(offline))
    mm=np.linalg.norm(delta[:,:,:3],axis=2)*1000
    stat=dict(n=len(ii),group='Full',seeds=sorted(select),condition_max=records,
              tcp_max_mm=float(mm.max()),tcp_mean_mm=float(mm.mean()),
              max_gap=float(np.abs(delta[:,:,6]*2.6).max()),weights=keys,
              run_sha=sha('runs/v052p_fit/summary.json'))
    print('DEPLOYMENT_CHECK',str(stat)[:260],flush=True)
    assert np.isfinite(delta).all() and stat['tcp_max_mm']<1. and stat['max_gap']<.05
    save(Path('logs/v052p_trained.json'),stat)
if __name__=='__main__':main()
