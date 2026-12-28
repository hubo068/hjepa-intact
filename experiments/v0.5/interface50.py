"""Isolation boundary for the official sort_blocks simulator."""
import json,hashlib
from run43 import Child
from control50 import Sort50


class Manager(Child):
    program='worker50.py'

    def actions(self,ctx,views):
        return self.forward(ctx,views)['actions']

    def forward(self,ctx,views):
        print(json.dumps(dict(ctx=ctx,rgb=views),allow_nan=False),file=self.proc.stdin,flush=True)
        return self.receive()


class ShortPlacement(Sort50):
    """Perturb the first release trajectory only, leaving the visual goal unchanged."""
    def move(self,segments):
        if self.leg=='red' and not getattr(self,'injected',False) and segments[0][0]=='carry':
            self.injection=True
            self.injected=True
        active=getattr(self,'injection',False) and segments[0][0] in ('carry','lower')
        if not active:self.injection=False
        if active:
            altered=[]
            for stage,n,end in segments:
                target=end.copy()
                target[0]-=.105
                altered.append((stage,n,target))
            segments=altered
        for stage,cmd in super().move(segments):
            self.perturbed=active
            yield stage,cmd
        if active and segments[0][0]=='lower':self.injection=False


def make_controller(method,advisor,root,case):
    if case not in ('clean','short_place'):raise ValueError(case)
    cls=ShortPlacement if case=='short_place' else Sort50
    return cls(method,advisor,root/'weights/v050')


def metadata(root):
    paths=[root/'src'/(k+'.py') for k in ('control50','context50','plan50','interface50','verifier50','worker50','execute50',
           'learn50','worker45','contact45','control45','phase04','protocol50','fit04')]
    paths+=sorted((root/'weights/v050').glob('*.npz'))
    return dict(version='0.5',snapshot={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
