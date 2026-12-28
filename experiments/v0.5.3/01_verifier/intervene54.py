"""Validation counterfactuals only, keeping observed state, images and expert label fixed.
Never alter any deployed parameters. Only use the preselected 601 models.
"""
import torch,numpy as np,json,copy
from pathlib import Path
from train54 import read,forward,ten,dataset,packet,world,tools,Agent,restore,BASE,DATA,seed
from net54 import restore as restore54
from study51 import digest,save

def run():
    seed()
    score=read('runs/v053_fit/summary.json')
    va=dataset('val',read(DATA/'metadata.json'))
    d=va[0]
    policy=restore(Agent,BASE/'intact').eval().requires_grad_(False)
    c=policy.control
    full=torch.load('weights/v053/Full_601.pt',map_location='cuda',weights_only=True)
    head=restore54(c,full)
    original=torch.load('weights/v052p/Full_601.pt',map_location='cuda',weights_only=True)
    frozen=torch.load('weights/v053/Head_601.pt',map_location='cuda',weights_only=True)
    assert all(torch.equal(v,frozen['actor'][k]) for k,v in original['actor'].items())
    assert any(not torch.equal(v,full['actor'][k]) for k,v in original['actor'].items())
    ref=tools(d['y'][:,:,7:])[:,:,:3]
    a=d['A']
    u=d['u']
    mask={'all':u>=0,'retry':d['retry']==1,'check':u>=a+11,
          'updated':(np.linalg.norm(d['target']-d['base'],axis=1)>.015)&(u<a+11),
          'approach':u<a,'lift':(u>=a+7)&(u<a+11)}
    results={}
    def measure(key,states,raw,revision):
        nonlocal normal
        y=tools(world(states,raw,revision)[0])[:,:,:3]
        if normal is None:normal=y
        err=np.linalg.norm(y-ref,axis=2)*1000
        change=np.linalg.norm(y-normal,axis=2)*1000
        row={}
        for k,ix in mask.items():
            if not ix.any():continue
            row[k]=dict(n=int(ix.sum()),layouts=int(len(set(d['seed'][ix]))),tcp_mm=float(err[ix].mean()),
                        command_change_mm=float(change[ix].mean()),max_command_change_mm=float(change[ix].max()))
        results[key]=row
        print(key,[round(z['tcp_mm'],3) for z in row.values()])
    normal=None
    raw,delta=forward(head,c,va)
    measure('normal',d,raw,delta)
    assert abs(results['normal']['all']['tcp_mm']-score['metrics']['Full_601']['validation']['all']['tcp_mm'])<1e-4
    measure('visual_origin_only',d,raw,None)
    for key,field,value in [('remove_retry_flag','retry',np.zeros_like(u)),('keep_first_coordinates','target',d['base'])]:
        alt=dict(d)
        alt[field]=value
        base,ctx,_=packet(alt)
        measure(key,alt,*forward(head,c,(alt,va[1][:4]+[ten(base),ten(ctx)])))
    c.actor.load_state_dict(original['actor'])
    measure('replace_actor_with_start',d,*forward(head,c,va))
    save(Path('runs/v053_fit/interventions.json'),dict(seed=601,independent_val_only=True,
         measure='TCP vs demonstration, five native commands per observed packet. Counterfactuals do not roll out.',
         results=results,model=digest('weights/v053/Full_601.pt')))
if __name__=='__main__':run()
