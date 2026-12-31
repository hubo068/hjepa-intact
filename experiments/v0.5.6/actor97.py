"""Short-goal Robot92 adaptation. Cxyz crosses loss, reference origin and training goal.
All labels, motion weights and target features are used only in objective().
The causal actor, the first-block deployment path and its reference are separate.
"""
import torch
from torch import nn
import torch.nn.functional as F
from robot92 import Robot,stats92,base92,ds
import original90 as original
from stats96 import CUBE,MAIN

AUX=MAIN[:4]
LEGACY=MAIN[4:]
GROUPS=CUBE+AUX
HORIZON=3


def options(group):
    assert group in GROUPS
    bits=group[1:] if group in CUBE else "101"
    return dict(mean=bits[0]=="1",issued=bits[1]=="1",predicted=bits[2]=="1",
                motion=group in AUX,forward=group not in ("DropF","NoneAux"),
                local=group not in ("DropI","NoneAux"))


class Skill(Robot):
    def __init__(self,name,beta,stats):
        super().__init__(name)
        self.opts=options(name)
        # Each frame is independent even while training. Small camera bottleneck
        # keeps measured poses visible alongside the three frozen DINO vectors.
        self.camera=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,32),nn.GELU())
        self.observation=nn.Sequential(nn.Linear(140+96,384),nn.LayerNorm(384),nn.GELU(),
                                       nn.Linear(384,192),nn.LayerNorm(192))
        self.core.projector=nn.Identity()
        self.core.predictor.requires_grad_(self.opts["forward"])
        self.core.pred_proj.requires_grad_(self.opts["forward"])
        self.register_buffer("beta",beta.clone())
        for k,v in stats.items():
            self.register_buffer("norm_"+k,v.clone())

    def state(self,x):
        visual=self.camera(x["views"].float()).flatten(-2)
        return self.observation(torch.cat((x["robot"].float().flatten(-2),visual),-1))

    def reference(self,x):
        return base92(x,self.beta,"NoFeedback" if self.opts["issued"] else "Hand")

    def predict_packet(self,x):
        assert set(x)==set(ds.INPUT)
        z=self.state(x)
        goal=self.target(z,x)
        h=self.core.action_encoder(x["prev"].flatten(-2)[:,None])[:,0]
        mu=self.core.intent_actor.action_mean(z,goal-z,h)
        base=self.reference(x)
        return base+ds.decode91(mu.reshape(-1,5,14),stats92(self)),base,mu

    def objective(self,s):
        m=self.core
        z=self.state(s)
        cur=z[:,:7]
        task={k:s[k][:,:7] for k in ds.INPUT}
        # Padded indices are ignored for both teacher-dependent terms.
        # This only affects the final two boundaries of a trajectory.
        target=z[:,HORIZON:HORIZON+7].detach()
        valid=s["valid_goal"].float()
        prediction=self.target(cur,task)
        def avg(err,mask):
            return (err*mask).sum()/mask.sum().clamp_min(1)
        terms=dict(adapter=avg((prediction-target).square().mean(-1),valid),
                   sig=m.sigreg(z[:,:8].transpose(0,1)))
        total=.05*terms["adapter"]+.02*terms["sig"]
        y=s["y"][:,:7]
        a=ds.normalize91(y-self.reference(task),stats92(self))
        # Identical absolute issued history and forward supervision irrespective
        # of which reference was subtracted when forming the regression target.
        h=m.action_encoder(task["prev"].flatten(-2))
        if self.opts["forward"]:
            absolute=(y/y.new_tensor(ds.SCALE)).flatten(-2)
            fwd=original.forward90(m,z[:,:8],m.action_encoder(absolute))
            terms["forward"]=F.mse_loss(fwd,z[:,1:8])
            total=total+.1*terms["forward"]

        def error(delta):
            mu,log=m.intent_actor(cur,delta,h)
            mu=mu.reshape_as(a)
            if not self.opts["mean"]:
                log=log.reshape_as(a)
                return (.5*(a-mu).square()*torch.exp(-2*log)+log).mean((-1,-2))
            loss=F.smooth_l1_loss(mu,a,reduction="none")
            if not self.opts["motion"]:
                return loss.mean((-1,-2))
            # No clock, color, arm or episode ID enters the motion weighting.
            # Use displacement of each demonstrated command from the preceding
            # issued endpoint, including both opening and closing transitions.
            y0=task["prev"][...,-1:,:]*y.new_tensor(ds.SCALE)
            swing=(y-y0).abs()/y.new_tensor([.025,.025,.015,.3,.3,.3,.25]*2)
            weight=(1+2*swing.clamp(max=1))*y.new_tensor([1.5,1.5,2.,.5,.5,.5,2.]*2)
            shape=F.smooth_l1_loss(mu[:,:,1:]-mu[:,:,:-1],a[:,:,1:]-a[:,:,:-1],reduction="none")
            return (loss*weight).mean((-2,-1))+.25*shape.mean((-2,-1))

        if self.opts["local"]:
            terms["local"]=error(z[:,1:8]-cur).mean()
            total=total+.1*terms["local"]
        endpoint=prediction if self.opts["predicted"] else target
        terms["goal"]=avg(error(endpoint-cur),valid)
        return total+terms["goal"],terms


def create(name,seed,beta,stats):
    torch.manual_seed(seed)
    return Skill(name,beta,stats)


def sequence(data,ij):
    # 8 state boundaries plus 2 target-only lookaheads, never cross a layout.
    ix=torch.as_tensor(ij,device=data["y"].device)
    assert ix.ndim==2 and ix.shape[1]==2
    times=ix[:,1:]+torch.arange(7+HORIZON,device=ix.device)
    size=data["y"].shape[1]
    assert (times[:,7]<size).all() and (ix>=0).all()
    r={k:data[k][ix[:,:1],times.clamp(max=size-1)] for k in (*ds.INPUT,"y")}
    r["valid_goal"]=times[:,HORIZON:]<size
    return r


def restore(path):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    m=create(ck["name"],ck["seed"],ck["beta"],ck["stats"])
    m.load_state_dict(ck["model"],strict=True)
    return m.eval()


@torch.inference_mode()
def step(m,x,cache,mode):
    assert mode=="one" and cache is None and set(x)==set(ds.INPUT)
    if m.name in LEGACY:
        y,_,_,_,ref=m(**x)
        raw=y.new_zeros(len(y),70)
    else:
        y,ref,raw=m.predict_packet(x)
    # Pad only the archival container used by the old independent checker.
    # This controller computes exactly one packet. It never queues the pad.
    return y,ref,None,F.pad(raw[:,None],(0,0,0,4)),0
