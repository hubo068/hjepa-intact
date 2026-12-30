"""Descriptive offline diagnostics. No modified actions are sent to Isaac."""
import torch
from fit92 import prepare,WEIGHTS,restore92,ds,key92,stats92,SEEDS


def metrics(cmd,target):
    error=(cmd-target).reshape(10,114,5,2,7)
    return dict(xyz=float(error[...,:3].norm(dim=-1).mean()*1000),jaw=float(error[...,6].abs().mean()))


@torch.inference_mode()
def sensitivity():
    torch.set_num_threads(2)
    b=prepare("cpu")[0][1]
    out={"reference":metrics(b["ref"],b["y"])}
    # Read each current state separately. Roll only across the 10 roots
    # at the same tick, never across time. Only the latent target changes.
    for seed in SEEDS:
        for name in ("Abs","Hand","PredGoal","NoError","NoGoal"):
            key=key92(name,seed)
            m=restore92(WEIGHTS/(key+".pt"),"cpu")
            states={k:b[k] for k in ds.INPUT}
            z=m.state(states)
            goal=m.target(z,states)
            physical=b["history" if not m.absolute else "prev_absolute"]
            action=m.core.action_encoder(physical.reshape(1140,1,70))[:,0].reshape_as(z)
            def issue(g):
                y=m.core.intent_actor.action_mean(z,g-z,action)
                return ds.decode91(y.reshape_as(b["y"]),stats92(m),m.absolute)+(0 if m.absolute else b["ref"])
            correct=issue(goal)
            wrong=issue(goal.roll(1,0))
            blank=issue(z)
            out[key]=dict(control=metrics(correct,b["y"]),swapped=metrics(wrong,b["y"]),
                          zero=metrics(blank,b["y"]),change=metrics(correct,wrong))
    return out
