"""Post-hoc counterfactual decomposition on validation starts only.
The two requested goals are evaluated from the same observation at packet 4.
Quantify the output frame translation and the inferred compensating offset.
Also compare the 3-seed mean by identical validation layout.
"""
from pathlib import Path
from audit53 import load
from net53 import restore53,sha
from intact import Intact
import numpy as np
import torch,json
from space53 import features,decode,tools

OUT=Path('runs/v052p_report')
@torch.inference_mode()
def first():
    torch.set_num_threads(2)
    stats=load('runs/v052p_fit/summary.json')
    cache=Path('cache/v052p/val.npz')
    assert sha(cache)==load('cache/v052p/metadata.json')['files']['val.npz']
    d=dict(np.load(cache))
    anchor=np.flatnonzero(d['q']==4)
    idx=np.arange(len(anchor))^1
    b={k:v[anchor] for k,v in d.items()}
    assert (b['seed']==b['seed'][idx]).all() and (b['color'][idx]==2-b['color']).all()
    goal=b['target']
    shift=goal-goal[idx]
    direction=shift/np.linalg.norm(shift,axis=1,keepdims=True)
    def proj(x):return (x*direction).sum(1)*1000
    ref=tools(b['y'][:,-1,7:])[:,:3]
    expert=proj(ref-ref[idx])
    extra=features(b['q'],b['color'],goal,b['state'])
    newgoal=goal[idx]
    c=b['color'][idx]
    x=b['x'].copy()
    rows=x[:,:18].reshape(-1,3,2,3)[np.arange(len(idx)),c]
    x[:,116:119]=np.eye(3)[c]
    x[:,125:131]=rows.reshape(len(idx),6)
    x[:,131:133]=(rows[:,1,:2]-rows[:,0,:2])*rows[:,0,2:]*rows[:,1,2:]
    plus=features(b['q'],c,newgoal,b['state'])
    # Clamp only the decoder origin or only the residual to isolate linear contributions.
    engine=Intact().eval()
    res={}
    for name in stats['config']['groups']:
        k=name+'_601'
        path=Path('weights/v052p')/(k+'.pt')
        assert sha(path)==stats['metrics'][k]['sha256']
        net,g=restore53(engine,path)
        def act(new_x,more,t):
            vals=[torch.as_tensor(v) for v in (b['z'],b['anchor'],b['prev'],new_x,more)]
            y=net(engine,*vals).numpy()
            return tools(decode(y,t,g=='Abs'))[:,-1,:3]
        r=act(b['x'],extra,goal)
        alt=act(x,plus,newgoal)
        base=np.zeros(len(idx)) if g=='Abs' else proj(shift)
        net_effect=proj(r-alt)-base
        res[name]=dict(shift_mm=float(base.mean()),learned_mm=float(net_effect.mean()),
            net_mm=float(proj(r-alt).mean()),positive=int((proj(r-alt)>0).sum()),
            direct_endpoint_error_mm=float((np.linalg.norm(r-ref,axis=1)*1000).mean()))
    return dict(n=len(idx),layout_count=len(np.unique(b['seed'])),teacher_mm=float(expert.mean()),
                definition='Mean signed mm along assigned minus alternative colour, step 25; validation q4, seed 601, CPU FP32, no guards. Opposite visual coordinate comes from the paired reset. Teacher term uses two actual demonstrations.',models=res)

def main():
    fit=load('runs/v052p_fit/summary.json')
    ids=load('cache/v052p/metadata.json')['summary']['val']['seeds']
    r=fit['metrics']
    def per(g):
        return np.mean([[r[g+'_'+str(sd)]['validation']['per_root'][str(s)]['tcp_mm'] for s in ids]
                            for sd in fit['config']['seeds']],0)
    out={}
    for g in ('Head','Random','One','Abs','BC'):
        dif=per('Full')-per(g)
        interval=np.random.default_rng(5207).choice(dif,(20000,len(ids))).mean(1)
        out[g]=dict(diff_mm=float(dif.mean()),n_lower=int((dif<0).sum()),ci=np.percentile(interval,[2.5,97.5]).tolist())
    data=dict(offline_delta=out,first_packet=first())
    OUT.mkdir(exist_ok=True)
    (OUT/'factor.json').write_text(json.dumps(data,indent=1,allow_nan=False))
    print('FACTOR',out)
    print('q4',data['first_packet']['teacher_mm'],data['first_packet']['models']['Full'])
if __name__=='__main__':main()
