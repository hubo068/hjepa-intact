"""One causal decision per target, including the option to continue without intervention."""
import numpy as np
from study51 import digest
from collect60 import Track60
from loss60 import Loss60
from actions60 import Move60, side, features
from value60 import Value60
from guard60 import Guard60


class Online60(Track60):
    def __init__(self,d,j,home,dt,gpu):
        super().__init__(d,j,home,dt,gpu)
        self.method60=j["method"]
        if self.method60!="old":
            self.sensors=[[Loss60(int(c!=1),c) for c in range(3)] for _ in home]
        self.guards=[Guard60(h) for h in home]
        self.moves=[{} for _ in home]
        self.checks=[[[] for _ in range(3)] for _ in home]
        self.bases=[{} for _ in home]
        self.value=None
        if self.method60 in ("obs","intact"):
            path=d.parent.parent/j["weight"]
            assert digest(path)==j["value_sha"]
            self.value=Value60(path)
            assert self.value.group==self.method60

    def act(self,q,frames,last):
        out,rows=self.nominal(q,frames,last)
        for i,(state,_,_) in enumerate(frames):
            row=rows[i]
            row.update(moves=[],choices=[],guard=None)
            for check in row["checks"]:
                c,u=check["c"],check["u"]
                assert not check["trigger"] and len(self.checks[i][c])==u
                self.checks[i][c].append(check)
                if u==23:self.bases[i][c]=last[i,side(c)].copy()
                if self.method60=="off" or u<23 or c in self.moves[i]:continue
                if 0 not in self.parts[i][c].goal:continue
                if not (check["recover"] or check["label"]=="dip"):continue
                assert 23<=u<=32
                goal=self.parts[i][c].goal[0]
                x=features(c,u,self.checks[i][c],np.asarray(state),goal)
                h=self.codes[i,c]
                assert self.latest[i,c]==(-1 if c==1 else 4+c*28+22)
                fixed=2 if check["recover"] else 1
                pred=self.value.predict(x,h) if self.value else None
                zero=self.value.predict(x,np.zeros_like(h)) if self.value else None
                action=pred["action"] if pred else fixed
                record=dict(c=c,u=u,action=action,label=check["label"],x=x,pred=pred,zero=zero,
                            actor=h.tolist(),feature_q=int(self.latest[i,c]),fixed=fixed)
                row["choices"].append(record)
                sl=side(c)
                self.moves[i][c]=Move60(action,c,q,last[i,sl],self.home[i,sl],
                                        goal,self.bases[i][c],check["label"])
            for c,move in self.moves[i].items():
                if q>=(60 if c==0 else 118):continue
                sl=side(c)
                if move.choice==0 and (q-move.start)*5>=move.cost:continue
                cmd,note,meta=move.step(q,self.history[i],last[i,sl])
                if move.choice==0:
                    np.testing.assert_allclose(cmd,out[i,:,sl],rtol=0.,atol=1.e-6)
                else:
                    out[i,:,sl]=cmd
                row["moves"].append(meta)
                if note is not None:row["retries"].append(note)
            if self.method60 in ("guard","obs","intact"):
                out[i],row["guard"]=self.guards[i].apply(q,last[i],out[i],state,row)
        if self.method60=="off":
            from collect60 import snapshot
            for c in range(3):
                if 23<=q-4-28*c<=32:snapshot(self,q,c,rows)
        self.commit(q,rows)
        return out,rows
