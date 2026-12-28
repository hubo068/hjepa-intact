"""Read-only intervention on held-out successful historical simulation grabs."""
from pathlib import Path
import os,json
import torch
import numpy as np
from train import seed
from policy import Agent,restore
from fit04 import BASE
from audit import ROOT,OUT,load,save
from skillfit50 import head,predict,masked
from train52 import load52,swap_red_green,sha,simulation,verify_cache
from bridge51 import to_world
from score51 import _tcp

@torch.inference_mode()
def main():
    seed()
    out=ROOT/'runs'/os.environ.get('RUN','v051_shadow')
    out.mkdir(exist_ok=False)
    base=load(ROOT/'runs/v050_skill/skillfit.json')
    sims=simulation(ROOT/'cache/v052_sim')
    verify_cache(ROOT/'cache/v052_sim',sims,base)
    val=sims['val']
    src=np.load(ROOT/'cache/v052_sim/val.npz')
    x=val['x']
    sw,keep=swap_red_green(x)
    ii=np.flatnonzero(keep)
    lookup={}
    for item in np.unique(src['source'][ii]):
        run,i=item.split('/')
        if run in lookup:continue
        data={}
        for r in map(json.loads,(ROOT/'runs'/run/'trace.jsonl').open()):
            data[r['i'],5*r['q']]=r
        lookup[run]=data
    origins=[]
    axes=[]
    for k in ii:
        run,i=src['source'][k].split('/')
        r=lookup[run][int(i),int(src['frame'][k])]
        assert r['color']==src['color'][k]
        origins.append(lookup[run][int(i),0]['obs'])
        obj=r['objects']
        a,b=[np.array(obj[c+'_brick'][:2]) for c in ('red','green')]
        d=a-b if r['color']==0 else b-a
        axes.append(d/max(np.linalg.norm(d),1e-6))
    axes=np.array(axes)
    norm=load(OUT/'norm.json')['action']
    index=torch.arange(len(x),device='cuda')
    arm=torch.as_tensor(src['arm'],device='cuda').long()
    scale=torch.tensor(norm['std'],device='cuda',dtype=torch.float32)
    m=restore(Agent,BASE/'intact').eval()
    p,q,z,y=[torch.as_tensor(val[k],device='cuda') for k in ('anchor','prev','z','y')]
    results={}
    check=load(ROOT/'runs/v051_check/check.json')
    names=list(check['heads'])
    if 'TRAIN52' in os.environ:names+=['T1','T2','T3','T4','BC']
    for name in names:
        if name in check['heads']:
            level,kind=name.split('_')
            pt=ROOT/'weights/v050_skill'/(name+'.pt')
            assert sha(pt)==check['heads'][name]['sha256']
            net=head(kind).cuda()
            net.load_state_dict(torch.load(pt,map_location='cuda',weights_only=True),strict=True)
        else:
            pt=ROOT/'weights'/os.environ['TRAIN52']/(name+'_601.pt')
            net,kind=load52(m.control,pt)
            level='skill'
        net.eval()
        def evaluate(x):
            return predict(net,kind,m.control,z,p,q,torch.as_tensor(masked(x,level),device='cuda')).float()
        mu,alt=evaluate(x),evaluate(sw)
        swap=((mu-alt)*scale).reshape(-1,5,2,7)[index,-1,arm,:3].norm(dim=1).cpu().numpy()[ii]*1000
        def tcp(u):
            dest=u[ii,-1,:].cpu().numpy()*norm['std']+norm['mean']
            world=np.stack([to_world(d,h) for d,h in zip(dest,origins)])
            return _tcp(world.reshape(-1,2,7)[np.arange(len(ii)),src['arm'][ii]])
        along=((tcp(mu)-tcp(alt))[:,:2]*axes).sum(1)*1000
        e=(mu-y).abs().mean((1,2)).cpu().numpy()
        delta=((mu-y)*scale).reshape(-1,5,2,7)[index,-1,arm,:3].norm(dim=1).cpu().numpy()*1000
        roots=val['seed']
        means=[float(np.mean(along[roots[ii]==s])) for s in np.unique(roots[ii])]
        results[name]=dict(mae=float(e.mean()),mae_macro=float(np.mean([e[roots==s].mean() for s in np.unique(roots)])),
            active_xyz5_error_mm=float(delta.mean()),swap_mm=float(swap.mean()),
            tcp_along_mm=float(along.mean()),positive=int((along>1e-5).sum()),positive_layouts=int((np.array(means)>1e-5).sum()),
            by_stage={str(i):float(delta[val['stage']==i].mean()) for i in (0,1,2)})
        print(name,results[name],flush=True)
    save(out/'result.json',dict(total=len(x),kept=len(ii),visible_layouts=len(means),models=results))
if __name__=='__main__':main()
