"""Training-only supplemental label for separation *during* a measured opening.

Keep collect73 labels and all acceptance outcomes intact. This is an added,
disjoint event, identified on train and locked before screening. No dev rows.
"""
import sys
import numpy as np


def during_open(row, sent, jaw, gap_mm):
    # Arrays start at the first command to open. Step numbers in the log are 1-based.
    if row["requested"]!="open" or row["kind"]!="no_failure_evidence" or row["usable"]:
        return False
    from teacher73 import RELEASE, CLEAR
    start=5*RELEASE
    ob=row["observation"]
    onset=ob["first_separation"]
    proof=ob["first_proof"]
    if not ob["separated"] or ob["slip"] or not proof or proof>start or not onset:
        return False
    k=onset-start-1
    if not 0<k<len(sent)-1 or len(jaw)!=len(sent) or len(sent)!=5*(CLEAR-RELEASE):
        return False
    # Command exceeds 4 before separation, jaw is opening by the event but
    # crosses 4 only after it. Verify persistent separation and a full opening.
    return bool(jaw[0]<3.2 and (sent[:k]>4.).any() and jaw[k]-jaw[0]>.5
                and (jaw[:k+1]<=4.).all() and (sent[k:]>4.).all()
                and (jaw[-3:]>4.).all() and (gap_mm[-3:]>=40.).all())


def labels():
    from collect73 import (ROOT, LOCK, TAGS, read, REPORT, digest, _center,
                           _tcp, RELEASE, CLEAR, COLORS, teach_mask)
    summary=read(REPORT/"summary.json")
    out=[]
    for j in read(LOCK)["jobs"]:
        if j["tag"] not in TAGS[:7]:
            continue
        rec=summary["batches"][j["tag"]]
        d=ROOT/j["run"]
        assert digest(d/"state.npz")==rec["source"]["state.npz"]
        assert digest(d/"config.json")==rec["source"]["config.json"]
        names=read(d/"config.json")["objects"]
        s=slice(5*RELEASE,5*CLEAR)
        with np.load(d/"state.npz") as z:
            obs,act,obj=(z[k][s] for k in ("arm","commands","objects"))
        for i,r in enumerate(rec["rows"]):
            if r["requested"]!="open":
                continue
            c=r["c"]
            col=7*int(c!=1)
            h=obs[:,i,col:col+7]
            center=_center(obj[:,i,names.index(COLORS[c]+"_brick")])
            gap=np.linalg.norm(center-_tcp(h),axis=1)*1000.
            sent=act[:,i,col+6]
            jaw=h[:,6]
            if during_open(r,sent,jaw,gap):
                # Same regrasp and postcondition checks as collect73, no edits on disk.
                m=teach_mask(dict(r,kind="opening_transition"),c)
                out.append(dict(seed=r["seed"],color=c,packets=int(m.sum()),
                    separation=r["observation"]["first_separation"],
                    command=5*RELEASE+1+int(np.flatnonzero(sent>4.)[0]),
                    observed=5*RELEASE+1+int(np.flatnonzero(jaw>4.)[0])))
    assert len(out)==len({r["seed"] for r in out})
    return out


def extend(data,records):
    from teacher73 import START,CLEAR,END
    for r in records:
        if not r["packets"]:
            continue
        idx=np.flatnonzero(data["seed"]==r["seed"])
        assert len(idx)==3 and idx[-1]>=140
        i=idx[-1]
        a=int(r["color"]!=1)
        assert not data["teach"][i].any()
        m=data["teach"][i,:,a]
        m[CLEAR-START:END-START]=True
        assert int(m.sum())==r["packets"] and (data["ids"][i,m,a]>0).all()
    return data


def train(run,rank):
    import fit72
    from design65 import PROJECT,read
    assert run=="v055i_screen" and rank in range(4)
    folder=PROJECT/"runs"/run
    items=read(folder/"models.json")
    transition=read(folder/"opening.json")
    assert transition==labels()
    original=fit72.samples
    def augmented(extra):
        assert extra
        d,p=original(extra)
        return extend(d,transition),p
    fit72.samples=augmented
    try:
        fit72.train(run,items[rank::4],True)
    finally:
        fit72.samples=original


if __name__=="__main__":
    train(sys.argv[1],int(sys.argv[2]))
