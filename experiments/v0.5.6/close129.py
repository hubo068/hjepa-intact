"""Additional CPU action audit on archived development inputs. No simulator, no fitting."""
from pathlib import Path
import json
import numpy as np

SHA="9aacf3ce5bdc2f71941c7c0f4dc770e87d5b587c2f0d977a657c32cad71dd82e"
DEV="v056_dev123"


def evaluate():
    import os,torch,live123
    from protocol121 import ROOT,digest,load,artifact
    assert not os.environ.get("CUDA_VISIBLE_DEVICES") and not torch.cuda.is_available()
    torch.set_num_threads(2)
    plan=ROOT/"runs/research"/DEV/"plan.json"
    assert digest(plan)==SHA
    jobs=load(plan)["plan"]["campaign"]["jobs"]
    rec=artifact(DEV,"verify")["records"]
    samples=[]
    for j,b in zip(jobs,rec,strict=True):
        assert j["run"]==b["job"]
        raw=ROOT/"runs"/j["run"]/"deployed.npz"
        assert digest(raw)==b["source"][raw.name]
        with np.load(raw,allow_pickle=False) as z:
            for i,y in enumerate(b["yellow"]):
                if "miss" not in y:
                    continue
                q,k=divmod(y["closed"]-21,5)
                assert q>=28 and (z["ids"][i,q,0]-1)//54==1
                x={key:z[key][i,q] for key in live123.dyn122.ds.INPUT}
                samples.append((y,q,k,x))
    obs={k:torch.as_tensor(np.stack([s[3][k] for s in samples]),
                          dtype=torch.long if k in ("skills","ids") else torch.float32)
         for k in live123.dyn122.ds.INPUT}
    entries=[]
    for y,q,k,x in samples:
        entries.append(dict(source=y["group"],root=y["seed"],step=y["closed"],aim=x["goals"][0,:2].tolist(),cmd={}))
    with torch.inference_mode():
        for j in jobs:
            if j["policy"]=="Repeat":
                continue
            net=live123.frozen(j)
            y,ref,_=net.predict_packet(obs)
            assert y.shape==(len(entries),5,14) and torch.isfinite(y).all()
            for item,(_,q,k,x),act,base in zip(entries,samples,y,ref,strict=True):
                item["cmd"][j["policy"]]=act[:,0:3].tolist()
                if j["policy"]=="R12":
                    item["cmd"]["Reference"]=base[:,:3].tolist()
    return dict(records=entries,plan=SHA,source=digest(Path(__file__)))


def audit(o,dev):
    from science_delivery import digest
    assert o["plan"]==SHA and o["source"]==digest(Path(__file__))
    expected=[y for b in dev["records"] for y in b["yellow"] if "miss" in y]
    assert len(expected)>0
    rows=[]
    for u,y in zip(o["records"],expected,strict=True):
        assert (u["source"],u["root"],u["step"])==(y["group"],y["seed"],y["closed"])
        k=(y["closed"]-21)%5
        current=u["source"] if u["source"]!="Repeat" else "R12"
        cmd={g:np.asarray(v) for g,v in u["cmd"].items()}
        assert all(v.shape==(5,3) and np.isfinite(v).all() for v in cmd.values())
        np.testing.assert_allclose(cmd[current][k],y["requested"],atol=1.e-5,rtol=0)
        np.testing.assert_allclose(cmd["Reference"][k],y["ref"],atol=1.e-5,rtol=0)
        off={g:np.linalg.norm(v[:,:2]-u["aim"],axis=1)*1000 for g,v in cmd.items()}
        assert abs(y["offset"]-off[current][k])<.01
        rows.append({g:[off[g][k],off[g][4],np.linalg.norm(v-cmd["Reference"],axis=1).mean()*1000]
                     for g,v in cmd.items()})
    return rows


if __name__=="__main__":
    print(json.dumps(evaluate(),allow_nan=False,separators=(",",":")))
