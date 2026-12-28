"""Five-step re-observation control. No expert actions or stored predictions enter the policy."""
import argparse

import av
import numpy as np
import torch

from audit import ROOT, OUT, load, save, paths
from features import backbone, encode
from train import seed, amp, latents
from policy import BC, Agent, Frames, errors, restore
from goal import freeze_for_goal
from diagnose import Probe, fit, predict

MODES = {"history_only":0, "observed_bc":0, "observed_goal5":5}


def motion(previous, current):
    """Interpolate k-4 through k from the two observed endpoints, normalized like action."""
    t = torch.arange(1,6,device=current.device,dtype=current.dtype).reshape(1,5,1)/5
    return torch.lerp(previous[:,None],current[:,None],t)


class Observations(Frames):
    def prev(self, ix):
        recent = motion(self.anchor[(ix-5).clamp_min(0)],self.anchor[ix])
        return torch.where((self.clock[ix]>=5)[:,None,None],recent,self.raw_zero)


def prepare_frame(frame):
    scale = 224/max(frame.width,frame.height)
    w,h = round(frame.width*scale), round(frame.height*scale)
    x,y = (224-w)//2,(224-h)//2
    rgb = np.full((224,224,3),114,np.uint8)
    rgb[y:y+h,x:x+w] = frame.reformat(width=w,height=h,format="rgb24",
                                      interpolation="BILINEAR").to_ndarray()
    return rgb


class OfflineController:
    """For recorded inputs sampled every five frames. No transport or robot connection."""
    def __init__(self,base,folder,mode="observed_bc"):
        seed()
        self.dino = backbone()
        self.model = restore(Agent,base/"intact")
        self.net = restore(lambda:Probe(MODES[mode]>0),folder/mode)
        self.mode = mode
        n = load(base/"input.json")["norm"]
        self.sm,self.ss,self.am,self.std = [torch.tensor(n[k][stat],device="cuda")
            for k in ("state","action") for stat in ("mean","std")]
        self.reset()

    def reset(self):
        self.previous = None

    @torch.inference_mode()
    def step(self, images, state):
        """Three uint8 HWC RGB views, face / left / right, and measured 14D state."""
        if len(images)!=3 or any(im.dtype!=np.uint8 or im.ndim!=3 or im.shape[2]!=3 for im in images):
            raise ValueError("Expected three RGB uint8 images")
        s = torch.as_tensor(state,dtype=torch.float32,device="cuda")
        if s.shape!=(14,) or not torch.isfinite(s).all():
            raise ValueError("Expected one finite 14D observation")
        frames = [av.VideoFrame.from_ndarray(np.ascontiguousarray(im),format="rgb24") for im in images]
        return self._step(np.stack([prepare_frame(f) for f in frames]),s)

    @torch.inference_mode()
    def _step(self,rgb,s):
        visual = encode(self.dino,rgb).unsqueeze(0)
        anchor = ((s-self.am)/self.std)[None]
        if self.previous is None:
            prev = (-self.am/self.std).expand(1,5,14)
        else:
            prev = motion(self.previous,anchor)
        with amp():
            z = self.model.encoder(visual,((s-self.sm)/self.ss)[None])
            if self.mode == "history_only":
                z = torch.zeros_like(z)
            pred = self.net(z,prev,anchor,self.model.control)[0]
        out = pred[0].float()*self.std+self.am
        if out.shape!=(5,14) or not torch.isfinite(out).all():
            raise ValueError("Invalid predicted block")
        self.previous = anchor.clone()
        return out.cpu().numpy()


@torch.no_grad()
def evaluate(root,folder,model,nets,va,z):
    base = restore(lambda:BC(True),root/"bc_delta")
    ctrl = model.control
    summary = {}
    for scope,idx in (("matched",va.starts[35]),("every_fifth",va.starts[4][va.clock[va.starts[4]]%5==0])):
        results = {}
        def add(name,x):
            results.setdefault(name,[]).append(x.float())
        with amp():
            for i,j in zip(idx.split(512),idx.roll(len(idx)//2).split(512)):
                add("bc_delta",base(va.visual[i],va.state[i],va.anchor[i]))
                wrong = model.encoder(va.visual[j],va.state[i])
                for name,net in nets.items():
                    add(name,predict(net,ctrl,z[i],va,i,name)[0])
                    if name!="history_only":
                        add(name+"_wrong_views",predict(net,ctrl,wrong,va,i,name)[0])
        labels = va.target(idx)
        pred = {name:torch.cat(values) for name,values in results.items()}
        scores = {name:errors(p,labels,va.std) for name,p in pred.items()}
        lengths = [n-35 if scope=="matched" else n//5 for n in va.lengths]
        by_ep = {key:np.array([part.mean().item() for part in (p-labels).abs().split(lengths)])
                 for key,p in pred.items()}
        save(folder/(scope+"_episodes.json"),dict(ids=va.episodes,mae={k:v.tolist() for k,v in by_ep.items()}))
        paired = {}
        draw = np.random.default_rng(20261226).integers(0,len(va.episodes),size=(10000,len(va.episodes)))
        for candidate,ref in (("observed_bc","bc_delta"),("observed_bc","history_only"),
                               ("observed_goal5","observed_bc"),("observed_goal5","bc_delta")):
            diff = by_ep[candidate]-by_ep[ref]
            paired[candidate+" minus "+ref] = dict(mean=float(diff.mean()),wins=int((diff<0).sum()),
                 ci95=np.percentile(diff[draw].mean(1),[2.5,97.5]).tolist())
        summary[scope] = dict(blocks=len(idx),metrics=scores,paired=paired)
        print(scope,{k:v["norm_mae"] for k,v in scores.items()})
    save(folder/"observations.json",summary)


def check_raw(base,folder,va):
    controller = OfflineController(base,folder)
    # Exercise the public RGB interface with synchronized recorded validation images.
    images = []
    for path in paths(va.episodes[0])[1]:
        with av.open(str(path)) as stream:
            views = []
            for i,frame in enumerate(stream.decode(video=0)):
                if i in (0,5,10):
                    views.append(frame.to_ndarray(format="rgb24"))
                if i>=10:
                    break
            images.append(views)
    state = (va.state[:11]*va.ss+va.sm).cpu().numpy()
    requests = [([x[i] for x in images],state[t]) for i,t in enumerate((0,5,10))]
    outcomes = {}
    for name in ("observed_bc","observed_goal5"):
        controller.mode = name
        controller.net = restore(lambda:Probe(MODES[name]>0),folder/name)
        controller.reset()
        predicted = np.stack([controller.step(*req) for req in requests])
        controller.reset()
        reset = controller.step(*requests[0])
        np.testing.assert_allclose(reset,predicted[0],rtol=1e-5,atol=1e-5)
        with torch.no_grad(),amp():
            ix = torch.tensor([0,5,10],device="cuda")
            z = controller.model.encoder(va.visual[ix],va.state[ix])
            replay = predict(controller.net,controller.model.control,z,va,ix,name)[0]
            reference = (replay.float()*va.std+va.am).cpu().numpy()
        outcomes[name] = dict(return_shape=list(predicted.shape),reset_error=float(np.abs(reset-predicted[0]).max()),
              rgb_vs_cached_normalized_mae=float(np.abs((reference-predicted)/va.std.cpu().numpy()).mean()))
    save(folder/"raw_check.json",dict(episode=va.episodes[0],frames=[0,5,10],results=outcomes))
    print("Raw RGB check",outcomes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("base")
    args = parser.parse_args()
    root,folder = ROOT/"runs"/args.base,ROOT/"runs"/args.run
    folder.mkdir()
    save(folder/"source.json",dict(base=args.base,history="linear interpolation of states t-5,t. Raw zero if t<5"))
    seed()
    tr,va = Observations("train"),Observations("val")
    model = restore(Agent,root/"intact")
    freeze_for_goal(model)
    z,zv = latents(model,tr),latents(model,va)
    nets = {name:fit(folder,tr,va,model,z,zv,name,h) for name,h in MODES.items()}
    evaluate(root,folder,model,nets,va,zv)
    check_raw(root,folder,va)


if __name__=="__main__":
    main()
