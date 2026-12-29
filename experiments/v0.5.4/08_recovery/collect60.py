"""Capture true per-slot physical snapshots. The controller has no physics input."""
import numpy as np
from controller58 import Worker
from controller59 import Controller
from fork56 import extras,exported,flat,dump


class Worker60(Worker):
    program="worker60.py"
    features=None
    def batch(self,items):
        self.features=None
        result=super().batch(items)
        if "hidden" in result:
            self.features=np.asarray(result.pop("hidden"),np.float32)
        return result


class Track60(Controller):
    core=None
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        assert self.j["source"]=="Full" and self.j["sd"]==601 and not self.j["recover"]
        self.codes=np.zeros((self.n,3,1024),np.float32)
        self.latest=np.full((self.n,3),-1,dtype=int)

    def nominal(self,q,frames,last):
        self.child.features=None
        out,rows=super().act(q,frames,last)
        return out,rows

    def commit(self,q,rows):
        # Called AFTER decisions at q; a decision can only see packets through q-1.
        if self.child.features is None:return
        entries=[(i,r["c"]) for i,row in enumerate(rows) for r in row["active"] if "normalized" in r]
        assert self.child.features.shape==(len(entries),1024)
        for (i,c),h in zip(entries,self.child.features):
            assert c in (0,2)
            self.codes[i,c]=h
            self.latest[i,c]=q


def intervene(cmd,u,case):
    # Training-only actuator challenges. Keep sensors and physics unmodified.
    if case=="edge" and 6<=u<=19:
        cmd[:,1]+=.014*min((u-5)/3,1.,(20-u)/3)
    if case=="weak" and 15<=u<=20:
        cmd[:,6]=2.65
    if case=="low" and 18<=u<=22:
        t=(u-18)*5+np.arange(1,6)
        cmd[:,2]-=.052*(.5-.5*np.cos(np.pi*np.minimum(1.,t/12)))


def snapshot(controller,q,c,rows):
    """Side channel for the recorder only. No return value or feedback to control."""
    u=q-4-c*28
    state=flat(exported(controller.core),extras(controller.core))
    dump(controller.d/f"fork_{q}.npz",state)
    for i,row in enumerate(rows):
        r=next(v for v in row["active"] if v["c"]==c)
        if "goal" in r and c!=1:
            assert controller.latest[i,c]==4+28*c+min(u-1,22)
    np.savez_compressed(controller.d/f"code_{q}.npz",actor=controller.codes[:,c],packet=controller.latest[:,c])


class Capture60(Track60):
    def act(self,q,frames,last):
        out,rows=self.nominal(q,frames,last)
        for c in range(3):
            u=q-4-28*c
            if self.j["perturb"] and 6<=u<=22:
                for i,row in enumerate(rows):
                    if 0 not in self.parts[i][c].goal:continue
                    case=("edge","weak","low")[(i+c)%3]
                    arm=7*int(c!=1)
                    intervene(out[i,:,arm:arm+7],u,case)
                    row["challenge"]=[c,case]
            if 20<=u<=32:
                snapshot(self,q,c,rows)
        self.commit(q,rows)
        return out,rows
