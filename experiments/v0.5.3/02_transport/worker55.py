"""Dynamic actions and a single frozen INTACT reference for all recovery arms."""
import os,sys,contextlib,json,copy
import numpy as np,torch
from worker54 import Engine,packet,world,rgb,prepare_frame,av,amp,encode,ROOT,recover,sha,load

class Paired(Engine):
    def __init__(self,group,sd):
        super().__init__('Full')
        self.refsha=self.sha
        self.ref=copy.deepcopy(self.model.control)
        self.refhead=self.head
        label=group if group in ('Head','BC','Mean') else 'Full'
        key=label+'_'+str(601 if label=='Mean' else sd)
        path=ROOT/'weights/v053'/(key+'.pt')
        ck=torch.load(path,map_location='cpu',weights_only=True)
        self.sha=sha(path)
        assert self.sha==load(ROOT/'runs/v053_fit/summary.json')['metrics'][key]['sha256']
        self.g=label
        if label=='Mean':self.table=ck['table'].numpy()
        else:self.head=recover(self.model.control,ck)
        self.buffer=None
        self.ref.actor[-1].register_forward_pre_hook(self.capture)

    def capture(self,mod,args):self.buffer=args[0].detach().float().cpu().numpy()

    @torch.inference_mode()
    def run(self,items):
        if not items[0].get('shadow'):
            # Freeze coordinate calibration at zero for all 4 motion sources.
            pred=super().run(items)
            d={k:np.asarray([v[k] for v in items]) for k in ['target','state','u','A','base']}
            cmd,origin,_=world(d,np.asarray(pred['raw']),None)
            pred['arm_cmd']=cmd.tolist()
            pred['origin']=origin.tolist()
            return pred
        def arr(k):return np.asarray([v[k] for v in items])
        def ten(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
        d={k:arr(k) for k in ('u','A','retry','color','base','target','visible','state')}
        features,context,_=packet(d)
        imgs=np.stack([prepare_frame(av.VideoFrame.from_ndarray(np.ascontiguousarray(im),format='rgb24'))
                       for v in items for im in rgb(v['rgb'])])
        with amp():
            z=self.model.encoder(encode(self.vision,imgs).reshape(len(items),3,384),ten(arr('zstate'))).float()
        self.buffer=None
        self.refhead(self.ref,z,ten(arr('anchor')),ten(arr('prev')),ten(arr('x')),ten(features),ten(context))
        assert self.buffer.shape==(len(items),1024) and np.isfinite(self.buffer).all()
        return dict(hidden=self.buffer.tolist(),refsha=self.refsha)

if __name__=='__main__':
    out=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        engine=Paired(os.environ['GROUP55'],int(os.environ['SD55']))
        print(json.dumps(dict(ready=True,sha=engine.sha)),file=out,flush=True)
        for line in sys.stdin:
            print(json.dumps(engine.run(json.loads(line)),allow_nan=False),file=out,flush=True)
