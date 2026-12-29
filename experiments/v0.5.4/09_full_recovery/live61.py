"""Stateful collection and continuation for paired first-risk interventions.

The object written at an alert includes sensor memory, the current observational
decision and planned commands, but never world state. Physical snapshots used
by the simulator are separate. State files are local trusted run artifacts.
"""
import pickle
import numpy as np
from actions60 import Move60, features,side
from collect60 import Track60,intervene
from fork56 import flat,exported,extras
from guard61 import Guard61
from loss60 import Loss60
from retry61 import Retry61
from study51 import save,digest

SLOTS=('home','parts','history','anchors','sensors','trials','locks','codes','latest',
       'checks','bases','guards','moves','fired')


class Live61(Track60):
    core=None
    def __init__(self,d,j,home,dt,gpu):
        super().__init__(d,j,home,dt,gpu)
        self.sensors=[[Loss60(int(c!=1),c) for c in range(3)] for _ in home]
        self.guards=[Guard61(h) for h in home]
        self.checks=[[[] for _ in range(3)] for _ in home]
        self.moves=[{} for _ in home]
        self.bases=[{} for _ in home]
        self.fired=[False]*self.n

    def store(self,i,q,last,state,out,row,event):
        assert not self.moves[i] and self.fired[i] and self.core is not None
        cache={k:getattr(self,k)[i:i+1] for k in SLOTS}
        assert len(cache["history"][0])==q+1
        # Snapshot after sensing and before the q-th command. No future data.
        path=self.d/f"control_{i}.pkl"
        with path.open("xb") as f:
            pickle.dump((cache,q,last,state,out,row,event),f,protocol=5)
        phy=self.d/f"physical_{i}.npz"
        data=flat(exported(self.core),extras(self.core))
        assert int(data["episode"][i])==5*q
        np.savez(phy,**{k:v[i].cpu().numpy().copy() for k,v in data.items()})
        save(self.d/f"event_{i}.json",dict(**event,slot=i,q=q,seed=self.j["seeds"][i],
             ctrl_sha=digest(path),phy_sha=digest(phy),challenge=self.j["challenge"][i]))

    @classmethod
    def resume(cls,src,rec,child):
        path=src/f"control_{rec['slot']}.pkl"
        assert digest(path)==rec["ctrl_sha"]
        with path.open("rb") as f:cache,q,last,state,out,row,event=pickle.load(f)
        assert set(cache)==set(SLOTS) and q==rec['q'] and event['x']==rec['x']
        self=object.__new__(cls)
        self.__dict__.update(cache)
        self.n=1;self.child=child;self.d=src
        self.j=dict(source="Full",sd=601,op="finish",time="base",assist="steady",
                    edge=True,fix="both",fault=False,recover=False)
        self.method="Full"
        return self,q,last,state,out,row,event

    def choose(self,i,q,state,last,row):
        found=None
        for v in row["checks"]:
            c,u=v['c'],v['u']
            assert not v['trigger'] and len(self.checks[i][c])==u
            self.checks[i][c].append(v)
            if u==23:self.bases[i][c]=last[side(c)].copy()
            if not 23<=u<=32 or c in self.moves[i] or 0 not in self.parts[i][c].goal:continue
            alarm=bool(v['recover'] or v['label']=='dip')
            control=False
            if self.j['op']=='record' and self.j['split']!='fresh':
                control=not self.fired[i] and self.j['challenge'][i][0]==c and u==32
            if not alarm and not control:continue
            assert self.latest[i,c]==(-1 if c==1 else 4+c*28+22)
            goal=self.parts[i][c].goal[0]
            x=features(c,u,self.checks[i][c],np.asarray(state),goal)
            assert found is None
            found=dict(c=c,u=u,alarm=alarm,label=v['label'],x=x,goal=np.asarray(goal).tolist(),
                        actor=self.codes[i,c].tolist(),feature_q=int(self.latest[i,c]))
        return found

    def control(self,i,q,state,last,out,row,event,forced=None):
        row.update(moves=[],choices=[],guard=None)
        if event:
            c=event['c']
            action=forced if forced is not None else (1 if event['label']=='dip' else 3)
            row["choices"].append(dict(c=c,action=action,label=event['label'],first=forced is not None))
            goal=np.asarray(event['goal'])
            sl=side(c)
            if action<=2:
                m=Move60(action,c,q,last[sl],self.home[i,sl],goal,self.bases[i][c],event['label'])
            else:
                context=dict(history=self.history[i],pick=self.parts[i][c].target[0][:2].tolist(),
                         other_busy_until=max([v.start+v.cost//5 for k,v in self.moves[i].items()
                                               if side(k)!=sl and v.choice>0]+[0]))
                m=Retry61(action,c,q,last,self.home[i],goal,self.bases[i][c],event['label'],context)
            self.moves[i][c]=m
        out=out.copy()
        for c,m in self.moves[i].items():
            if q>=(60 if c==0 else 118):continue
            if m.choice<=2:
                sl=side(c)
                cmd,note,meta=m.step(q,self.history[i],last[sl])
                if m.choice==0:
                    if (q-m.start)*5>=m.cost:continue
                    np.testing.assert_allclose(cmd,out[:,sl],rtol=0.,atol=1.e-6)
                else:out[:,sl]=cmd
                meta.update(arm=int(c!=1),switched=False)
            else:
                out,note,meta=m.step(q,self.history[i],last,out,state)
            row['moves'].append(meta)
            if note is not None:row['retries'].append(note)
        out,row['guard']=self.guards[i].apply(q,last,out,state,row)
        return out

    def act(self,q,frames,last):
        out,rows=self.nominal(q,frames,last)
        self.commit(q,rows)
        for i,(state,_,_) in enumerate(frames):
            if self.j["op"]=="record" and not self.fired[i]:
                c,case=self.j["challenge"][i]
                u=q-4-28*c
                if case!='none' and 6<=u<=22 and 0 in self.parts[i][c].goal:
                    arm=out[i,:,side(c)]
                    if case=='open' and 18<=u<=20:arm[:,6]=4.5
                    elif case=='miss' and 11<=u<=19:arm[:,6]=4.5
                    else:intervene(arm,u,case)
                    rows[i]["challenge"]=[c,case]
            event=self.choose(i,q,state,last[i],rows[i])
            forced=None
            if event and not self.fired[i]:
                self.fired[i]=True
                self.store(i,q,last[i],state,out[i],rows[i],event)
                forced=0
            out[i]=self.control(i,q,state,last[i],out[i],rows[i],event,forced)
        return out,rows
