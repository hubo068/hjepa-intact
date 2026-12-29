"""Three-colour schedule. Independent skill contexts; RGB and arm states only."""
import numpy as np
from block57 import Controller as Skill
from pathlib import Path
from trial55 import Stream53
import json
from sort04 import detect,backproject
from verifier50 import verify

class Controller:
    def __init__(self,d,j,home,dt,gpu):
        self.home=home
        self.n=len(home)
        self.net=j['net']
        self.memory=j.get('memory',False)
        self.anchors=j.get('start',[0,28,56])
        self.ends=[t+58 for t in self.anchors]
        self.parts=[]
        self.req=[0,1,2]
        self.history=[[] for _ in home]
        self.d,self.dt,self.gpu=d,dt,gpu
        for c in self.req:
            p=d/('skill'+str(c))
            p.mkdir()
            cfg=dict(A=7,colors=[c]*self.n,arms=[int(c!=1)]*self.n,net=False)
            # Skill reads the normalization from the project root associated with d.
            pick=Skill(d,cfg,home,dt,gpu)
            self.parts.append(pick)
        if self.net:
            from trial55 import Client55,sha
            import os
            os.environ.update(GROUP55='Joint',SD55='601')
            self.child=Client55(gpu,d)
            (d/'model.json').write_text(json.dumps(dict(weights=self.child.sha)))
            for c in (0,2):self.parts[c].net=True;self.parts[c].child=self.child
    def act(self,q,readings,last):
        out=np.tile(last[:,None,:],(1,5,1))
        logs=[dict(active=[],decisions=[]) for _ in last]
        for i,(_,ims,_) in enumerate(readings):
            self.history[i].append(detect(ims[0]))
        for c,ctrl in enumerate(self.parts):
            u=q-self.anchors[c];a=int(c!=1);sl=slice(7*a,7*a+7)
            if self.memory and q==4:
                ctrl.paper_memory=[]
                ctrl.recent=self.history
                for h in self.history:
                    samples=[backproject(det[c,1,:2],-.233) for det in h[-3:] if det[c,1,2]>=.65]
                    ctrl.paper_memory.append(np.median(samples,axis=0) if len(samples)>=2 else None)
            if 0<=u<58:
                pred,rows=ctrl.act(u,readings,last)
                if u>=4:out[:,:,sl]=pred[:,:,sl]
                for i,row in enumerate(rows):
                    row.pop('det',None)
                    logs[i]['active'].append(row)
            if u>=45 and q%2==0:
                for i in range(len(logs)):
                    if i not in ctrl.goal:continue
                    value=verify(np.array(self.history[i][-3:]),c,ctrl.goal[i])
                    logs[i]['decisions'].append(dict(c=c,status=value['status'],reason=value['reason']))
        return out,logs
    def close(self):
        if self.net:self.child.close()
