"""Batched V0.5.3 serving. No simulation state, nominal paths, or look-ahead."""
import os,json,sys,contextlib,cv2,av
import torch
import numpy as np
from worker44 import decode as rgb
from features import encode,backbone
from observe import prepare_frame
from train import amp,seed
from policy import Agent,restore
from fit04 import BASE
from audit import ROOT,OUT,load
from net54 import restore as recover,sha,GROUPS,packet,world,lookup

class Engine:
    def __init__(self,key):
        seed()
        cv2.setNumThreads(1)
        fit=load(ROOT/'runs/v053_fit/summary.json')
        info=fit['config']
        if key not in GROUPS:raise ValueError(key)
        self.g=key
        name=key+'_601'
        path=ROOT/'weights/v053'/(name+'.pt')
        self.sha=sha(path)
        assert self.sha==fit['metrics'][name]['sha256'] and info['deploy']==601
        assert info['norm']==sha(OUT/'norm.json')
        assert info['encoder']==sha(BASE/'intact/best.pt')
        for k in ('net54.py','net53.py','space53.py'):
            assert sha(ROOT/'src'/k)==info['code'][k]
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['group']==key and ck['seed']==601 and ck['version']=='v053'
        if key=='Mean':
            self.table=ck['table'].numpy()
        else:
            self.vision=backbone()
            self.model=restore(Agent,BASE/'intact').requires_grad_(False).eval()
            self.head=recover(self.model.control,ck)

    @torch.inference_mode()
    def run(self,items):
        def arr(k):
            dtype=np.int64 if k in ('color','u','A','retry','visible') else np.float32
            return np.asarray([v[k] for v in items],dtype=dtype)
        def ten(v):return torch.as_tensor(v,device='cuda',dtype=torch.float32)
        d={k:arr(k) for k in ('u','A','retry','color','base','target','visible','state')}
        canonical,context,_=packet(d)
        if self.g=='Mean':
            raw=lookup(self.table,d)
            delta=None
        else:
            imgs=np.stack([prepare_frame(av.VideoFrame.from_ndarray(np.ascontiguousarray(im),format='rgb24'))
                          for v in items for im in rgb(v['rgb'])])
            with amp():
                z=self.model.encoder(encode(self.vision,imgs).reshape(len(items),3,384),ten(arr('zstate'))).float()
            act,revision=self.head(self.model.control,z,ten(arr('anchor')),ten(arr('prev')),ten(arr('x')),
                                   ten(canonical),ten(context))
            raw=act.float().cpu().numpy()
            delta=revision.float().cpu().numpy()
        if not np.isfinite(raw).all():raise ValueError('nonfinite prediction')
        cmd,origin,free=world(d,raw,delta)
        return dict(raw=raw.tolist(),arm_cmd=cmd.tolist(),origin=origin.tolist(),unclipped_origin=free.tolist())

def serve():
    engine=Engine(os.environ['MODEL54'])
    yield dict(ready=True,sha=engine.sha)
    for line in sys.stdin:yield engine.run(json.loads(line))

if __name__=='__main__':
    out=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        for y in serve():print(json.dumps(y,allow_nan=False),file=out,flush=True)
