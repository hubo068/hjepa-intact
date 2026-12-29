"""One frozen inference service. No branch or physical truth is provided to a model."""
import json,sys,os,contextlib,torch
from worker55 import Paired,ROOT,sha,load,recover
from worker54 import Engine

class Model58(Paired):
    def __init__(self,mode):
        if mode not in ('Full','Head','BC','End'):raise ValueError(mode)
        super().__init__('BC' if mode=='End' else mode,601)
        self.endpoint=mode=='End'
        if self.endpoint:
            p=ROOT/'weights/v054b/End_601.pt'
            self.sha=sha(p)
            assert self.sha==load(ROOT/'runs/v054b_endpoint/summary.json')['sha256']
            ck=torch.load(p,map_location='cpu',weights_only=True)
            assert ck['endpoint_only'] and ck['supervised_step']==5
            self.head=recover(self.model.control,ck)
        else:
            assert self.g==mode and self.sha==sha(ROOT/'weights/v053'/f'{mode}_601.pt')

    def infer(self,b):
        if not self.endpoint:return super().run(b)
        # BC's four unsupervised rows and the unused location estimate never leave the worker.
        from endpoint58 import world_endpoint
        import numpy as np
        raw=np.array(Engine.run(self,b)['raw'])[:,-1,:]
        data={k:np.asarray([x[k] for x in b]) for k in ('target','base','state','u','A')}
        return dict(raw=raw.tolist(),arm_cmd=world_endpoint(data,raw).tolist())

if __name__=='__main__':
    out=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        net=Model58(os.environ['SOURCE58'])
        print(json.dumps(dict(ready=True,sha=net.sha)),file=out,flush=True)
        for line in sys.stdin:
            print(json.dumps(net.infer(json.loads(line)),allow_nan=False),file=out,flush=True)
