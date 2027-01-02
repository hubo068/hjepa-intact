"""CPU audit of dispatched targets and issued actions. No policy fitting on these roots."""
from collections import Counter
import numpy as np
from protocol121 import ROOT,HISTORY,SCENE,artifact,contract,load,digest

def design():
    paths=["src/vision100.py","src/sensor65.py"]
    for b in artifact(HISTORY,"verify")["records"]:
        paths.extend("runs/"+b["job"]+"/"+k for k in ("state.npz","vision100.json","deployed.npz"))
    return contract(SCENE,paths,dict(unit={},pilot={},fit={},evaluate={},verify={}),
        "Recover complete yellow dispatch diagnostics, including absent and unclosed attempts",
        hypothesis="Some failures precede dispatch. Others have a target but fail during execution.",
        criterion="All 640 previous attempts once, preserving overlapping diagnostics and separating target availability. Repeat extraction. No training or selection.")
def reason(p,d,home):
    if not p["target"]:
        a=d["block"]!="consensus"
        b=d["paper"] not in ("primary","consensus")
        assert a or b
        return "both" if a and b else "block" if a else "paper"
    if p["event"] and p["passed"]:return "complete" if home else "not_home"
    if p["slip"]:return "slip"
    if p["empty"]:return "empty"
    if not p["event"]:return "no_lift" if not p["pickup"] else "incomplete_transfer"
    return "not_placed"
def extract(b):
    from sensor65 import tcp
    path=ROOT/"runs"/b["job"]
    for k in ("deployed.npz","state.npz","vision100.json"):
        assert digest(path/k)==b["source"][k]
    tracks=load(path/"vision100.json")["tracks"]
    with np.load(path/"state.npz") as z,np.load(path/"deployed.npz") as w:
        arm=tcp(z["arm"].swapaxes(0,1).reshape(10,590,2,7))
        sent=tcp(z["commands"].swapaxes(0,1).reshape(10,590,2,7))
        raw,ref=(w[k].reshape(10,570,2,7) for k in ("raw","affine"))
    out=[]
    objs=[o for o in b["objects"] if o["color"]=="yellow"]
    for i,(r,v,o) in enumerate(zip(b["rows"],tracks,objs,strict=True)):
        p=r["pieces"]["yellow"]
        d=v["decisions"][1]
        assert d["q"]==32 and r["seed"]==o["seed"] and p["target"]==(d["direct"] or d["used"])
        item=dict(seed=r["seed"],training=r["training"],group=r["group"],event=p["event"],slip=p["slip"],
                  status=reason(p,d,r["home"]),steps=p["event_steps"],target=p["target"],closed=o["crossing"],decision=d)
        if o["crossing"] is not None and o["target"]:
            t=o["crossing"]-1
            h=arm[i,t,0,:3]
            y=raw[i,t-20,0,:3]
            refp=ref[i,t-20,0,:3]
            cmd=sent[i,t,0,:3]
            item.update(vz=float(6000*(h[2]-arm[i,t-5,0,2])),ref=refp.tolist(),residual=(y-refp).tolist(),
                        requested=y.tolist(),sent=cmd.tolist(),actual=h.tolist(),
                        **{k:o[k] for k in ("stale","offset","guard","track","miss","vertical")})
            assert abs(np.linalg.norm((cmd-h)[:2])*1000-o["track"])<.001
        out.append(item)
    return out
def execute(stage,plan):
    data=artifact(HISTORY,"verify")["records"]
    if stage=="unit":return dict(n=len(data),tests=[reason(dict(target=False),{"block":b,"paper":p},True)
            for b,p in (("conflict","primary"),("consensus","conflict"),("conflict","conflict"))])
    if stage=="pilot":return dict(sample=extract(data[0])[0])
    if stage=="fit":return dict(updates=0)
    rows=[r for b in data for r in extract(b)]
    assert len(set((r["seed"],r["training"],r["group"]) for r in rows))==len(rows)==640
    result=dict(rows=rows,counts={g:dict(Counter(r["status"] for r in rows if r["group"]==g)) for g in sorted({r["group"] for r in rows})})
    if stage=="verify":assert result==load(ROOT/"runs/research"/SCENE/"attempts/evaluate/1/out/result.json")["result"]
    return result
