"""Batched inference subprocess. Receives camera images, arm signals and
requested task only. No geometric plan, sample index or physics state."""
import os,json,sys,contextlib,cv2,av
import torch
import numpy as np
from pathlib import Path
from worker44 import decode as rgb
from features import encode,backbone
from observe import prepare_frame
from train import amp,seed
from policy import Agent,restore
from fit04 import BASE
from audit import ROOT,OUT,load
from net53 import restore53,sha
from space53 import features,decode

class Engine:
    def __init__(self,key):
        seed()
        cv2.setNumThreads(1)
        fit=load(ROOT/'runs/v052p_fit/summary.json')
        info=fit['config']
        self.g='Full' if key in ('Guard','Swap') else key
        name=self.g+'_601'
        path=ROOT/'weights/v052p'/(name+'.pt')
        self.sha=sha(path)
        assert self.sha==fit['metrics'][name]['sha256'] and info['deploy']==601
        assert info['norm']==sha(OUT/'norm.json')
        assert sha(BASE/'intact/best.pt')==load(ROOT/'runs/v051_check/check.json')['base_sha256']
        for k in ('net53.py','space53.py','features53.py'):
            assert sha(ROOT/'src'/k)==info['code'][k]
        self.vision=backbone()
        self.model=restore(Agent,BASE/'intact').requires_grad_(False).eval()
        self.head,g=restore53(self.model.control,path)
        assert g==self.g
    @torch.inference_mode()
    def run(self,items):
        def arr(key):return np.asarray([v[key] for v in items])
        def ten(v):return torch.as_tensor(v,device='cuda',dtype=torch.float32)
        imgs=np.stack([prepare_frame(av.VideoFrame.from_ndarray(np.ascontiguousarray(im),format='rgb24'))
                      for v in items for im in rgb(v['rgb'])])
        target=arr('target')
        state=arr('state').astype(np.float32)
        extra=features(arr('q'),arr('color'),target,state)
        with amp():
            z=self.model.encoder(encode(self.vision,imgs).reshape(len(items),3,384),ten(arr('zstate'))).float()
        pred=self.head(self.model.control,z,ten(arr('anchor')),ten(arr('prev')),ten(arr('x')),ten(extra)).float().cpu().numpy()
        if not np.isfinite(pred).all():raise ValueError('nonfinite prediction')
        commands=decode(pred,target,self.g=='Abs')
        return dict(raw=pred.tolist(),arm_cmd=commands.tolist())

def serve():
    engine=Engine(os.environ['MODEL53'])
    yield dict(ready=True,sha=engine.sha)
    for line in sys.stdin:yield engine.run(json.loads(line))

if __name__=='__main__':
    out=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        for y in serve():print(json.dumps(y,allow_nan=False),file=out,flush=True)
