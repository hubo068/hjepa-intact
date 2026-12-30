"""Privileged offline diagnostics only. Copy true t, keeping the object ID fixed."""
import numpy as np
from objects68 import labels, _trajectories, DECISIONS, SPAN, HORIZONS


def errors(arms,objects,names,ids):
    target=(ids-1)//SPAN
    y=labels(arms,objects,names,ids)
    base=np.zeros_like(y["future"],dtype=np.float64)
    for c,a,pose,owner,_ in _trajectories(arms,objects,names):
        ix=np.flatnonzero(target[:,a]==c)
        base[ix,a,:,:]=pose[DECISIONS[ix]-1,None,:]
        np.testing.assert_array_equal(y["risk"][ix,a,:]>0,
                    (owner[DECISIONS[ix]-1,None]>0)&(y["valid"][ix,a,:]>0))
    delta=(base-y["future"])*1000.
    return {str(h):np.linalg.norm(delta[:,:,j][y["valid"][:,:,j]>0].reshape(-1,2,3),axis=-1)
            for j,h in enumerate(HORIZONS)}


def main():
    from baseline62 import save,digest
    from screen69 import PLAN
    from design65 import read
    from schedule68 import ROOT
    dest=ROOT/"v055g_report"
    results=read(dest/"forecasts.json")
    pool={}
    for j in read(PLAN)["jobs"]:
        key=j["key"]
        if key not in results:
            continue
        d=ROOT/j["run"]
        cfg=read(d/"config.json")
        assert cfg["job"]==j
        hashes=read(dest/(j["run"]+".json"))["source"]
        for name in ("config.json","deployed.npz","state.npz"):
            assert digest(d/name)==hashes[name]
        with np.load(d/"state.npz") as f,np.load(d/"deployed.npz") as b:
            arm,obj,ids=f["arm"],f["objects"],b["ids"]
        p=pool.setdefault(key,[])
        for i in range(len(ids)):
            p.append(errors(arm[:,i],obj[:,i],cfg["objects"],ids[i]))
    assert set(pool)==set(results)
    out={}
    for key,records in pool.items():
        assert len(records)==40
        out[key]={}
        for horizon,experiment in results[key]["forecasts"]["normal"].items():
            e=np.concatenate([r[horizon] for r in records])
            assert len(e)==experiment["count"]
            out[key][horizon]=dict(count=len(e),xyz_mm=float(e[:,0].mean()),
                                    relative_mm=float(e[:,1].mean()))
    save(dest/"persistence.json",out)
    print("checked",len(pool),"models")


if __name__=="__main__":
    main()
