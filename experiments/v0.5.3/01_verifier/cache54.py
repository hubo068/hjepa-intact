"""V0.5.3. Only encode complete non-injected successful demonstration attempts.
From the project root run python -B -u src/cache54.py.
"""
import json, time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import numpy as np

PLAN=Path('logs/v053_plan.json')
OUT=Path('cache/v053')
KEYS=dict(zstate=(14,),anchor=(14,),prev=(5,14),x=(149,),state=(14,),color=(),q=(),
          u=(),A=(),retry=(),base=(3,),target=(3,),visible=())
INTS=('seed','color','q','u','A','retry','visible')

def sha(p):
    return sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def inputs(plan):
    split={}
    for part in ('train','val','test'):
        for s in plan['split'][part]:
            if s in split:raise ValueError('layout leakage')
            split[s]=part
    jobs=[]
    for j in plan['jobs']:
        if j['split']!='demo':continue
        if (j['label']!='Geo' or not j['name'].replace('_','').isalnum()
                or any(split[s] not in ('train','val') for s in j['seeds'])):
            raise ValueError('unexpected demonstration')
        jobs.append(j)
    if len(set(j['name'] for j in jobs))!=len(jobs):raise ValueError('duplicate batch')
    expected={s for s,k in split.items() if k!='test'}
    if Counter(s for j in jobs for s in j['seeds'])!=Counter(expected):
        raise ValueError('incomplete or repeated demonstration layouts')
    return jobs,{s:k for s,k in split.items() if k!='test'}

def example(row,seed,attempt,offset):
    d=row['input']
    out={}
    for k,shape in KEYS.items():
        v=np.asarray(d[k],np.float32)
        if v.shape!=shape or not np.isfinite(v).all():raise ValueError((k,v.shape,shape))
        out[k]=int(v) if k in INTS else v
    if (out['q']!=row['q'] or out['u']!=offset or out['A'] not in (7,10)
            or out['color']!=row['color'] or out['color'] not in (0,2) or out['retry']!=attempt
            or out['visible'] not in (0,1) or out['x'][116+out['color']]!=1):
        raise ValueError(('unmatched packet',seed,row['q'],attempt,offset))
    np.testing.assert_allclose(out['state'],row['obs'],rtol=0,atol=1e-6)
    y=np.asarray(row['sent'],np.float32)
    if y.shape!=(5,14) or not np.isfinite(y).all():raise ValueError('invalid labels')
    return dict(**out,seed=seed,y=y)

def batches(jobs,meta,split):
    for j in jobs:
        root=Path('runs')/j['name']
        meta['inputs'][root.name]={k:sha(root/k) for k in ('results.json','trace.jsonl','config.json')}
        cfg=read(root/'config.json')
        if any(cfg[k]!=j[k] for k in ('name','label','seeds','split','colors','cases','A')):
            raise ValueError('config/plan mismatch')
        if cfg['norm_sha']!=meta['norm_sha256']:raise ValueError('demonstration normalization mismatch')
        seqs=[[] for s in j['seeds']]
        with (root/'trace.jsonl').open() as f:
            for row in map(json.loads,f):
                seq=seqs[row['i']]
                if row['q']!=len(seq):raise ValueError('missing packet')
                seq.append(row)
        rs=read(root/'results.json')
        if len(rs)!=len(seqs):raise ValueError('incomplete results')
        for i,(r,seq,s) in enumerate(zip(rs,seqs,j['seeds'])):
            if r['i']!=i or r['seed']!=s:raise ValueError('slot mismatch')
            for a,att in enumerate(r['attempts']):
                b,e=att['start'],att['end']
                rec=dict(seed=s,split=split[s],source=root.name,slot=i,attempt=a,start=b,end=e,
                         A=j['A'],color=j['colors'][i],case=j['cases'][i],
                         success=bool(att['ok']),injected=bool(att['inject']),included=False)
                meta['attempts'].append(rec)
                if not att['ok'] or att['inject']:
                    rec['reason']='forced_release' if att['inject'] else 'not_held'
                    continue
                if not (0<=b<e<=len(seq)):raise ValueError('attempt bounds')
                # A first detection at u=3 may still succeed after three idle packets.
                # Neither fabricate the missing targets nor train on partial attempts.
                if any('input' not in t for t in seq[b:e]):
                    rec['reason']='missing_input'
                    continue
                packet=[example(t,s,a,u) for u,t in enumerate(seq[b:e])]
                if len(packet)!=j['A']+16 or any(p['A']!=j['A'] or p['color']!=rec['color'] for p in packet):
                    raise ValueError('bad clock or colour')
                rec.update(included=True,windows=len(packet))
                yield root,i,packet,rec

def decode(job):
    import cv2,av
    from observe import prepare_frame
    root,i,packet,rec=job
    h=sha256()
    for p in packet:
        views=[]
        for cam in range(3):
            path=root/f"{i}_{p['q']:03}_{cam}.jpg"
            jpg=path.read_bytes()
            h.update(path.name.encode())
            h.update(sha256(jpg).digest())
            bgr=cv2.imdecode(np.frombuffer(jpg,np.uint8),cv2.IMREAD_COLOR)
            if bgr is None:raise ValueError(path)
            views.append(prepare_frame(av.VideoFrame.from_ndarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),format='rgb24')))
        p.update(rgb=np.stack(views),source=f'{root.name}/{i}')
    rec['images_sha256']=h.hexdigest()
    return packet

def stream(jobs):
    with ThreadPoolExecutor(max_workers=5) as pool:
        pending=deque()
        for job in jobs:
            pending.append(pool.submit(decode,job))
            if len(pending)>=7:yield from pending.popleft().result()
        for f in pending:yield from f.result()

def main():
    import cv2,torch
    from audit import OUT as stats
    from features import backbone,encode,SHA
    from fit04 import BASE
    from policy import Agent,restore
    from train import seed,amp
    seed()
    cv2.setNumThreads(1)
    start=time.monotonic()
    jobs,split=inputs(read(PLAN))
    OUT.mkdir(exist_ok=False)
    chk=read('runs/v051_check/check.json')
    norm,base=sha(stats/'norm.json'),sha(BASE/'intact/best.pt')
    if not (chk['passed'] and chk['norm_sha256']==norm and chk['base_sha256']==base):
        raise ValueError('unexpected reference')
    meta=dict(plan=str(PLAN),plan_sha256=sha(PLAN),split=split,inputs={},attempts=[],summary={},files={},
              norm_sha256=norm,weights_sha256=base,dino_sha256=SHA,cache_code=sha(__file__),
              protocol='30Hz sent commands; saved causal features; complete clean successful attempts only')
    net=backbone()
    enc=restore(Agent,BASE/'intact').encoder.requires_grad_(False).eval()
    data=dict(train=[],val=[])
    batch=[]
    def flush():
        if not batch:return
        rgb=np.concatenate([p.pop('rgb') for p in batch])
        state=torch.as_tensor(np.stack([p.pop('zstate') for p in batch]),device='cuda')
        with torch.inference_mode(),amp():
            z=enc(encode(net,rgb).reshape(len(batch),3,384),state).float().cpu().numpy()
        for p,v in zip(batch,z):
            data[split[p['seed']]].append(dict(**p,z=v))
        batch.clear()
    from preloss54 import samples
    from itertools import chain
    meta['preloss_code']=sha('src/preloss54.py')
    meta['protocol']+='; plus training-only matched historical pre-slip packets, mapped to both speed labels'
    for i,p in enumerate(stream(chain(batches(jobs,meta,split),samples(meta))),1):
        batch.append(p)
        if len(batch)==64:flush()
        if i%512==0:print('CACHE54',i,round(time.monotonic()-start,2),flush=True)
    flush()
    for part,rs in data.items():
        if not rs:raise ValueError(('empty',part))
        arr={k:np.stack([r[k] for r in rs]) for k in rs[0]}
        if not np.isfinite(arr['z']).all():raise ValueError('nonfinite features')
        f=OUT/(part+'.npz')
        np.savez(f,**arr)
        meta['files'][f.name]=sha(f)
        episodes=[t for t in meta['attempts'] if t['split']==part]
        meta['summary'][part]=dict(roots=len(set(arr['seed'])),windows=len(rs),attempts=len(episodes),
           excluded_injected=sum(t['injected'] for t in episodes),
           excluded=Counter(t['reason'] for t in episodes if not t['included']),
           accepted=Counter(f"A{t['A']}_r{t['attempt']}" for t in episodes if t['included']))
    (OUT/'metadata.json').write_text(json.dumps(meta,indent=1,allow_nan=False))
    print('CACHE54_DONE',meta['summary'],flush=True)

if __name__=='__main__':main()
