"""Exploratory action-conditioned retrieval for impending separation, CPU only.

Memory is the training partition. No optimization on any evaluation rollout.
The proposed packet is available after safety projection, before stepping.
The label, physical grip and root id are never retrieval features.
"""
import numpy as np
from metrics74 import DECISIONS, HORIZONS, threshold, score


def motion(robot, prev, packet):
    n=len(robot)
    scale=np.array([.15,.26,.16,1.,1.,1.,1.])
    assert robot.shape==(n,114,5,28) and packet.shape==prev.shape==(n,114,5,14)
    def hands(a):
        return a.reshape(n,114,5,2,7).swapaxes(2,3)
    h=hands(robot[...,:14])*scale
    sent=hands(prev)*scale
    planned=hands(packet)
    current=h[...,4,:]
    x=[current[...,2:3]/.03, current[...,6:]/.02]
    for a in (sent[...,4,:],h[...,0,:],planned[...,0,:],planned[...,4,:]):
        # Motion magnitudes permit matching the opposite arm and new locations.
        delta=a-current
        x.extend((np.linalg.norm(delta[...,:2],axis=-1,keepdims=True)/.02,
                  delta[...,2:3]/.01, delta[...,6:]/.02))
    v=np.concatenate(x,axis=-1)
    assert np.isfinite(v).all()
    return v


def retrieve(x,q,y,k=64):
    from scipy.spatial import cKDTree
    assert len(x)==len(y) and len(x)>=k
    dist,i=cKDTree(x).query(q,k=k,workers=1)
    w=(1.+dist)**-2
    return (w[...,None]*y[i]).sum(1)/w.sum(1,keepdims=True)


def train_memory():
    from fit72 import samples
    d,_=samples(True)
    roots=d["seed"]
    assert len(roots)==210 and len(set(roots))==70
    assert np.array_equal(roots[:70],roots[70:140]) and np.array_equal(roots[:70],roots[140:])
    x=motion(d["robot"],d["prev"],d["y"])
    targets=np.concatenate([d["object_lost"],d["object_risk"][...,1:]],axis=-1)
    valid=(d["ids"]>0)&(DECISIONS[None,:,None]+20<=590)
    keys=np.broadcast_to(roots[:,None,None],valid.shape)[valid]
    x,targets=x[valid],targets[valid]
    oof=np.full_like(targets,np.nan,dtype=float)
    for group in roots[:70].reshape(7,10):
        test=np.isin(keys,group)
        assert not np.isfinite(oof[test]).any()
        oof[test]=retrieve(x[~test],x[test],targets[~test])
    assert np.isfinite(oof).all()
    cut=[threshold(oof[:,j],targets[:,j],len(roots)) for j in range(2)]
    return x,targets,roots,cut


def diagnostic(batches,events):
    x,y,roots,cut=train_memory()
    keys=("seed","ids","object_lost","object_risk","robot","prev","y")
    d={k:np.concatenate([r[k] for r in batches]) for k in keys}
    assert not set(d["seed"])&set(roots)
    features=motion(d["robot"],d["prev"],d["y"])
    active=d["ids"]>0
    out=np.zeros((*active.shape,3))
    out[active]=retrieve(x,features[active],y)
    joint,held=out[...,:2],out[...,2]
    cond=np.clip(joint/np.maximum(held[...,None],1.e-12),0,1)
    r=score(d,cond,held,joint>cut,events)
    return dict(k=64,cut=cut,rows=len(x),scores=r)
