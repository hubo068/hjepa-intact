"""Final isolated historical probe. Does not change the locked full panel."""
import numpy as np
from tight61 import offset,transfer
from retry61 import Retry61, _radius, _sl
from retryplus59 import profile
from moves43 import grab,path,pose
from sort04 import interpolate


class Landing61(Retry61):
    def _select(self,q,point,state,nominal):
        if not self.context.get("isolated"):
            raise RuntimeError("historical single-target experiment only")
        if _radius(point,self.original)>.64 and _radius(point,1-self.original)<.54:
            self.arm,self.switched=1-self.original,True
            return "isolated_nearer"
        return "keep"

    def _plan(self,q,state,last,nominal):
        super()._plan(q,state,last,nominal)
        if not self.target:return
        i=self.choice-3
        target=self.target
        p=np.asarray(target["camera"][:2])
        goal=self.goal.copy()
        angle=0.
        if self.switched:
            # Move the aim inside the same sheet toward the near edge.
            pitch,yaw=76.,0.
            goal += [(-.040,-.052,-.037)[i],(1 if self.arm==0 else -1)*(.074,.086,.063)[i]]
            az=np.degrees(np.arctan2(goal[1]-(-.52518 if self.arm else .00682),goal[0]+.32165))
            down,drop_yaw,z=(43.,38.,47.)[i],float(az),-.17
        elif self.c==1:
            pitch,yaw=((80.,-45.),(85.,-90.),(87.,0.))[i]
            down,drop_yaw,z=((17.,-34.,-.153),(21.,-68.,-.15),(24.,-5.,-.151))[i]
            angle=(0.,.55,-.65)[i]
        else:
            pitch,yaw=((90.,43.),(88.,50.),(87.,41.))[i]
            down,drop_yaw,z=((61.,0.,-.173),(52.,12.,-.172),(70.,0.,-.184))[i]
            goal+=np.array([-.014,.024 if self.arm else -.024])
        delta,n=offset(self.frames,p,self.c,pitch)
        if self.switched:delta=np.array([-.003,0.])
        at=_sl(self.arm)
        op=4.5 if self.switched else 4.3
        closed=1.88
        total=self.cost-20
        approach=min(20,total-90)
        steps=profile(grab(p+delta,pitch,yaw,z=-.216,op=op,close=closed),
                      [approach,10,0,10,5,15,0])
        lift=np.stack([x for _,x in path(last[at],[s for s in steps if s[1]])])
        end=pose(goal,z,closed,down,drop_yaw)
        end[3]=angle
        opened=end.copy()
        opened[6]=4.5
        high=opened.copy()
        high[2]+=.080
        carry=30 if total>=120 else 20
        back=total-len(lift)-carry
        assert back>=30
        leave=np.vstack((interpolate(end,opened,5),np.tile(opened,(3,1)),
                         interpolate(opened,high,7),interpolate(high,self.home[at],back-15)))
        self.motion=np.vstack((lift,transfer(lift[-1],end,carry),leave)).reshape(-1,5,7)
        self.lengths=(len(lift),carry,back)
        target.update(tip=(p+delta).tolist(),pitch=pitch,yaw=yaw,neighbors=n,
                      adjust_mm=(delta*1000).tolist(),open=op,drop_pitch=down,
                      drop_yaw=drop_yaw,drop_roll=angle,drop_z=z,drop_xy=goal.tolist())


def schedule():
    from study61 import L,read,publish,lane,TAG
    next_k=read(L/f'{TAG}_after_fresh.json')
    publish("pilot99",[(g,k,dict(read(L/f"{lane(g)}_04.json"),refine=True,landing=True))
                       for g,k in enumerate(next_k)])


if __name__=="__main__":schedule()
