"""Deployable bridge from the pinned single-task INTACT to two-arm TCP control."""
from pathlib import Path
import copy
import torch
from torch import nn
from torch.nn import functional as F
import original90 as original
import robotdata91 as ds
from policy72 import Feedback

BASELINES=("Split","BC","I00","Fwd","Blind")
BRIDGE=("Abs","Hand","NoFwd","NoLocal","GoalOnly","TwoHeads","Matched","Separate",
        "Detach","OnePair","Mean","NoGoal","Weighted","PredGoal","NoSkill","NoFeedback",
        "NoError","LegacyUnit")
GROUPS=BASELINES+BRIDGE
ONLINE=("Abs","Hand","BC","I00","Split","NoFwd","NoLocal","GoalOnly","TwoHeads","Matched","Direct2","Copy2")
SEEDS=(3072,3073)
MODE={"Direct2":"two","Copy2":"copy"}
STEPS=600
BATCH=16
TESTS=("Hand-Split","Hand-I00","Hand-BC","Hand-NoFwd","Hand-NoLocal","Direct2-Copy2")
CAPTURE="v056_roots93"
FIT="v056_fit92"
PAIR="v056_pair93"


def key92(name,seed):
    return ("Hand" if name in MODE else name)+"_"+str(seed)


def stats92(m):
    return {k:getattr(m,"norm_"+k) for k in ("mean","std","absolute_mean","absolute_std")}


def base92(data,beta,name):
    if name=="NoFeedback":
        x=dict(data)
        x["robot"]=torch.cat([data["prev"],data["robot"][...,14:]],-1)
        return ds.hand25(x,beta)
    return ds.hand25(data,beta)


class Robot(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        self.absolute=name=="Abs"
        self.core=original.build90(70,False)
        self.observation=nn.Sequential(nn.LayerNorm(3*384+140),nn.Linear(3*384+140,384),
                                       nn.GELU(),nn.Linear(384,192))
        self.phase=nn.Embedding(163,48)
        self.goal=nn.Sequential(nn.Linear(192+132,512),nn.LayerNorm(512),nn.GELU(),nn.Linear(512,192))
        lib,_=original.modules90()
        if name=="Matched":
            # Match the combined number of actor parameters to the shared network.
            width=min(range(600,800),key=lambda w:abs(2*(2*w*w+917*w+140)-sum(
                p.numel() for p in self.core.intent_actor.parameters())))
            self.core.intent_actor=lib.IntentActionActor(embed_dim=192,action_emb_dim=192,
                                                        action_dim=70,hidden_dim=width)
        if name in ("Matched","Separate"):
            self.local=copy.deepcopy(self.core.intent_actor)
        elif name=="TwoHeads":
            self.local=copy.deepcopy(self.core.intent_actor.net[-1])

    def state(self,x):
        lead=x["ids"].shape[:-1]
        robot=x["robot"]
        if self.name=="NoError":
            # Remove the channel which, together with measured TCP, would
            # allow exact reconstruction of the last command in z(t+1).
            robot=torch.cat((robot[...,:14],torch.zeros_like(robot[...,14:])),dim=-1)
        v=torch.cat([x["views"].reshape(-1,1152).float(),robot.reshape(-1,140).float()],1)
        return self.core.projector(self.observation(v)).view(*lead,192)

    def target(self,z,x):
        ids=x["ids"].long()
        skills=x["skills"].long()
        flag=ids>0
        color=F.one_hot(((ids-1)//54).clamp_min(0),3)*flag.unsqueeze(-1)
        side=torch.eye(2,device=z.device).expand(*ids.shape,2)*flag.unsqueeze(-1)
        if self.name=="NoSkill":
            ids=flag.long()
            skills=skills*0
        xy=(x["robot"][...,-1,:14]*z.new_tensor(ds.SCALE)).reshape(*ids.shape,7)[...,:2]
        goals=x["goals"].float()
        offset=(goals[...,:2]-xy)*flag.unsqueeze(-1)
        relation=goals[...,2:]-goals[...,:2]
        c=torch.cat((self.phase(ids),F.one_hot(skills,5),color,side,5*goals,5*offset,5*relation),-1)
        # No image of a later state is available at deployment. Learn a
        # prediction of the training endpoint from actively assigned goals.
        return self.goal(torch.cat((z.detach(),c.flatten(-2)),-1))

    def loss(self,s):
        z=self.state(s)
        cur=z[:,:7]
        predicted=self.target(z,s)[:,:7]
        a,prev=(s[k][:,:7].flatten(-2) for k in
                (("absolute","prev_absolute") if self.absolute else ("action","history")))
        m=self.core
        terms={"sig":m.sigreg(z.transpose(0,1)),
               "adapter":F.mse_loss(predicted,z[:,7:].detach().expand_as(predicted))}
        total=.02*terms["sig"]+terms["adapter"]
        local,goal=original.intents90(z)
        if self.name=="Detach":
            local=z[:,1:].detach()-cur
        if self.name=="PredGoal":
            goal=predicted-cur
        if self.name not in ("GoalOnly","NoFwd"):
            y=original.forward90(m,z,m.action_encoder(a),1 if self.name=="OnePair" else 3)
            terms["forward"]=(y-z[:,1:]).square().mean()
            total=total+terms["forward"]
        emb=m.action_encoder(prev)
        def nll(label,delta):
            actor=m.intent_actor
            if label=="local" and self.name in ("Separate","Matched"):
                actor=self.local
            if label=="local" and self.name=="TwoHeads":
                shared=actor.net[:-1](actor.actor_features(cur,delta,emb))
                mu,log=self.local(shared).chunk(2,-1)
                log=log.clamp(-5,2)
            else:
                mu,log=actor(cur,delta,emb)
            if self.name=="Mean":
                return F.smooth_l1_loss(mu,a)
            return (.5*(a-mu).square()*torch.exp(-2*log)+log).mean()
        if self.name not in ("NoLocal","GoalOnly"):
            terms["local"]=nll("local",local)
            total=total+.1*terms["local"]
        if self.name!="NoGoal":
            terms["goal"]=nll("goal",goal)
            total=total+(.1 if self.name=="Weighted" else .05)*terms["goal"]
        return total,terms


def model92(name,seed,beta,stats):
    assert name in GROUPS
    torch.manual_seed(seed)
    if name in BASELINES:
        m=Feedback("Hand25",name)
        m.beta.copy_(beta)
    else:
        m=Robot(name)
        m.register_buffer("beta",beta.cpu().clone())
    m.name=name
    for k,v in stats.items():
        m.register_buffer("norm_"+k,v.cpu().clone())
    return m


def restore92(path,device):
    ck=torch.load(Path(path),map_location="cpu",weights_only=True)
    m=model92(ck["name"],ck["seed"],ck["beta"],ck["stats"])
    m.load_state_dict(ck["model"])
    return m.eval().to(device)


@torch.inference_mode()
def step92(m,x,cache,mode):
    assert set(x)==set(ds.INPUT) and mode in ("one","two","copy")
    if m.name in BASELINES:
        assert mode=="one"
        y,_,_,_,base=m(**x)
        return y,base,None,y.new_zeros(len(y),5,70),0
    stats=stats92(m)
    base=x["prev"].new_zeros(len(x["prev"]),5,14) if m.absolute else base92(x,m.beta,m.name)
    if cache is not None and cache["queued"] is not None:
        assert mode in ("two","copy")
        plan=cache["queued"]
        index=1
    else:
        z=m.state(x)
        g=m.target(z,x)
        prev=ds.previous91(x,stats,None if cache is None else cache["ref"],m.absolute)
        plan,_=original.direct90(m.core,z,g,prev.flatten(1),"copy" if mode=="copy" else "normal")
        index=0
    delta=ds.decode91(plan[:,index].view(-1,5,14),stats,m.absolute)
    cache={"queued":plan if index==0 and mode!="one" else None,"ref":base}
    return base+delta,base,cache,plan,index
