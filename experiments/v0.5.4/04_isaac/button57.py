"""Specified-order contact diagnostic only. No card or trigger channel is given to control."""
from scene57 import Script,pose,np

class Controller(Script):
    kind='button'
    def plan(self,i,coords):
        logs=[];legs=[]
        order=self.j['orders'][i]
        for c in order:
            p=coords[c]
            if p is None:
                logs.append(None)
                continue
            a=int(p[1]<-.259);h=self.h[i,a*7:a*7+7]
            radius=np.linalg.norm(p-[-.32165,(-.52518 if a else .00682)])
            pitch=90 if radius<.475 else 62 if radius<.54 else 50
            z=self.j.get('z',-.202)
            def point(height):return pose(p,height,.3,pitch)
            legs.append((a,[(f'aim{c}',35,point(-.118)),(f'press{c}',20,point(z)),
                     (f'hold{c}',10,point(z)),(f'clear{c}',15,point(-.118)),(f'back{c}',30,h)]))
            logs.append(dict(c=c,a=a,p=p.tolist(),pitch=pitch))
        return self.render(i,legs),dict(plan=logs)
