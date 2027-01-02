"""Post hoc CPU diagnosis only. Relate saved protection flags to measured approach."""
from pathlib import Path
import json
import numpy as np

FLAGS=("xyz","angle","jaw","boundary","separation")

def evaluate():
    from score51 import _tcp
    from pick51 import project
    from measure57 import xyz
    from protocol121 import ROOT,digest,load,artifact,MDEV,MPAIR
    data={}
    for name in (MDEV,MPAIR):
        for panel in artifact(name,"verify")["records"]:
            job=panel["job"]
            d=ROOT/"runs"/job
            for key in ("state.npz","network.npz","config.json"):
                assert digest(d/key)==panel["source"][key]
            names=load(d/"config.json")["objects"]
            task=panel["rows"][0]["task"]
            targets={"sort_blocks":[("yellow_brick",.02),("red_brick",.02),("green_brick",.02)],
                     "fruits_to_basket":[("apple",.036),("banana",0.),("pear",0.)],
                     "buttons_contact":[(k,0.) for k in names]}[task]
            assert len(targets)==3
            with np.load(d/"state.npz") as s,np.load(d/"network.npz") as z:
                cmd=s["commands"]
                requests=z["sim30"]
                arms=s["arm"]
                obj=s["objects"]
            output=[]
            for i,r in enumerate(panel["rows"]):
                hands=np.stack([_tcp(arms[20:,i,c:c+7]) for c in (0,7)],axis=1)
                points=np.stack([xyz(obj[20:,i,names.index(k)],h) if h else obj[20:,i,names.index(k),:3]
                                 for k,h in targets],axis=1)
                gap=np.linalg.norm(hands[:,:,None,:]-points[:,None,:,:],axis=-1)
                counts={k:0 for k in FLAGS}
                edits=0
                for q in range(114):
                    t=20+q*5
                    a,flags=project(cmd[t-1,i].astype(np.float32),requests[q,i])
                    np.testing.assert_allclose(a,cmd[t:t+5,i],atol=1e-7,rtol=0)
                    edits+=int((abs(a-requests[q,i])>1e-6).sum())
                    for group in flags:
                        for k in set(group):
                            counts[k]+=1
                assert edits==r["edits"]
                output.append(dict(root=r["seed"],edits=edits,flags=counts,closest=float(gap.min()*1000),
                                   jaw=float(arms[20:,i,[6,13]].min())))
            data[job]=output
    return dict(records=data,source=digest(Path(__file__)))

def audit(o,pil,main):
    from science_delivery import digest
    assert o["source"]==digest(Path(__file__))
    panels=pil["records"]+main["records"]
    assert len(o["records"])==len(panels)==15
    for panel in panels:
        for a,b in zip(o["records"][panel["job"]],panel["rows"],strict=True):
            assert a["root"]==b["seed"] and a["edits"]==b["edits"] and set(a["flags"])==set(FLAGS)
            assert all(0<=v<=570 for v in a["flags"].values())
            assert np.isfinite([a["closest"],a["jaw"]]).all()

if __name__=="__main__":
    print(json.dumps(evaluate(),allow_nan=False,separators=(",",":")))
