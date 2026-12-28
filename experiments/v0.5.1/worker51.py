"""Batched V051/V052 learned worker. Does not receive ground truth, endpoints, or geometric waypoints."""
import sys, json, contextlib, hashlib
from pathlib import Path
import numpy as np
import cv2
import torch
import av
from features import backbone,encode
from observe import prepare_frame
from policy import Agent, restore
from audit import ROOT,OUT,load
from fit04 import BASE
from skillfit50 import head,predict,masked
from train import amp,seed

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class Engine:
    def __init__(self,model_id):
        cv2.setNumThreads(1)
        seed()
        self.visual=backbone()
        self.policy=restore(Agent,BASE/'intact').eval()
        audit=load(ROOT/'runs/v051_check/check.json')
        assert audit['passed'] and audit['base_sha256']==digest(BASE/'intact/best.pt')
        assert audit['norm_sha256']==digest(OUT/'norm.json')
        if '/' in model_id:
            from train52 import load52
            run,m=model_id.split('/')
            assert run.startswith('v052_') and all(y.replace('_','').isalnum() for y in [run,m])
            path=ROOT/'weights'/run/(m+'.pt')
            self.net,self.method=load52(self.policy.control,path)
            self.level='skill'
        else:
            self.level,self.method=model_id.split('_')
            path=ROOT/'weights/v050_skill'/(model_id+'.pt')
            assert digest(path)==audit['heads'][model_id]['sha256']
            self.net=head(self.method).cuda()
            self.net.load_state_dict(torch.load(path,map_location='cuda',weights_only=True),strict=True)
        self.sha=digest(path)
        self.net.cuda().eval().requires_grad_(False)
        self.policy.eval().requires_grad_(False)

    @torch.inference_mode()
    def run(self,r):
        def tensor(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
        from worker44 import decode
        imgs=np.stack([prepare_frame(av.VideoFrame.from_ndarray(np.ascontiguousarray(im),format='rgb24'))
                        for item in r for im in decode(item['rgb'])])
        get=lambda key:np.asarray([item[key] for item in r],dtype=np.float32)
        x=masked(get('x'),self.level)
        prev,anchor=tensor(get('prev')),tensor(get('anchor'))
        with amp():
            z=self.policy.encoder(encode(self.visual,imgs).reshape(len(r),3,384),tensor(get('zstate'))).float()
        def drive(X):
            return predict(self.net,self.method,self.policy.control,z,anchor,prev,tensor(X)).float().cpu().numpy()
        mu=drive(x)
        if not np.isfinite(mu).all():raise ValueError('invalid actor output')
        out=dict(mu=mu.tolist())
        if 'alt' in r[0]:
            alt=drive(masked(get('alt'),self.level))
            out.update(alt=alt.tolist())
        return out

def serve():
    model=Engine(__import__('os').environ['MODEL51'])
    yield dict(ready=True,sha=model.sha)
    for line in sys.stdin:
        yield model.run(json.loads(line))

if __name__=='__main__':
    stream=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        for item in serve():
            print(json.dumps(item,allow_nan=False),file=stream,flush=True)
