"""Common supervised windows and multi-camera policy heads."""
import numpy as np
import torch
from torch import nn

from audit import OUT, load, arrays
from features import cache_path, CACHE
from intact import Intact
from goal import GoalNet


def indices(lengths, shift, device):
    """Indices of complete windows in a concatenation, and within-episode clock."""
    if min(lengths) <= shift:
        raise ValueError("Trajectories must be longer than prediction horizon")
    starts = np.cumsum([0]+lengths[:-1])
    t = np.concatenate([np.arange(n) for n in lengths])
    idx = np.concatenate([start+np.arange(n-shift) for n,start in zip(lengths,starts)])
    return torch.as_tensor(idx,device=device),torch.as_tensor(t,device=device)


def history(action, ix, clock, raw_zero):
    j = torch.arange(-5,0,device=ix.device)
    idx = ix.unsqueeze(-1)+j
    valid = clock[ix].unsqueeze(-1)+j >= 0
    return torch.where(valid.unsqueeze(-1), action[idx.clamp_min(0)], raw_zero)


class Frames:
    def __init__(self, split, limit=None, device="cuda"):
        if split not in ("train","val"):
            raise ValueError("Sealed evaluation split")
        self.episodes = load(OUT/"split.json")["partitions"][split][:limit]
        if limit is None and not (CACHE/"complete.json").exists():
            raise RuntimeError("Incomplete visual features")
        s, a, v = [], [], []
        for ep in self.episodes:
            state, action, _ = arrays(ep)
            views = np.load(cache_path(ep),mmap_mode="r")
            assert views.shape == (len(state),3,384)
            s.append(state[:,:14])
            a.append(action[:,:14])
            v.append(views)
        self.lengths = list(map(len,s))
        self.device = device
        self.visual = torch.as_tensor(np.concatenate(v),device=device)
        norm = load(OUT/"norm.json")
        self.sm,self.ss,self.am,self.std = [torch.tensor(norm[k][stat],device=device)
                for k in ("state","action") for stat in ("mean","std")]
        self.state = (torch.as_tensor(np.concatenate(s),device=device)-self.sm)/self.ss
        self.action = (torch.as_tensor(np.concatenate(a),device=device)-self.am)/self.std
        self.anchor = (self.state*self.ss+self.sm-self.am)/self.std
        self.raw_zero = -self.am/self.std
        self.starts = {}
        for offset in (4,20,35):
            self.starts[offset],self.clock = indices(self.lengths,offset,device)
        self.steps = torch.arange(5,device=device)
        self.obs = torch.arange(0,36,5,device=device)

    def prev(self, ix):
        return history(self.action, ix, self.clock, self.raw_zero)

    def target(self, ix):
        return self.action[ix.unsqueeze(-1)+self.steps]

    def clip(self, ix):
        at = ix[:,None]+self.obs
        return at, self.target(at[:,:-1]), self.prev(at[:,:-1])


class Fusion(nn.Module):
    """Frozen DINO embeddings plus robot state. Only fuse tokens from a single instant."""
    def __init__(self):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(14,128),nn.GELU(),nn.Linear(128,384))
        self.visual = nn.LayerNorm(384)
        self.view = nn.Parameter(torch.randn(4,384)*.04)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(384,6,1536,0.,activation="gelu",batch_first=True,norm_first=True)
            for _ in range(2)])
        self.out = nn.LayerNorm(384)

    def forward(self, views, state):
        s = self.state(state).reshape(-1,1,384)
        v = self.visual(views.reshape(-1,3,384).float())
        x = torch.cat((s,v),dim=1)+self.view
        for layer in self.layers:
            x = layer(x)
        return self.out(x[:,0]).view(*state.shape[:-1],384)


class BC(nn.Module):
    def __init__(self, residual=False):
        super().__init__()
        self.encoder = Fusion()
        self.actor = nn.Sequential(nn.Linear(384,512), nn.GELU(), nn.Linear(512,512),
                                   nn.GELU(), nn.Linear(512,70))
        self.residual = residual

    def forward(self, views, state, anchor):
        pred = self.actor(self.encoder(views,state)).view(-1,5,14)
        return anchor[:,None] + .2*pred if self.residual else pred


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Fusion()
        self.control = Intact(w_sig=.02,w_local=.1,w_goal=.05)

    def forward(self, data, ix):
        at, actions, prev = data.clip(ix)
        z = self.encoder(data.visual[at],data.state[at])
        return self.control(z,actions,prev)


def errors(pred,target,std):
    """MAE pooled over time, both arms and relevant dimensions. Angles use shortest arc."""
    delta = (pred.float()-target.float())
    err = (delta*std).reshape(-1,5,2,7)
    xyz = err[...,:3].abs()
    angles = err[...,3:6]
    rpy = torch.atan2(angles.sin(),angles.cos()).abs()
    return {"norm_mae":delta.abs().mean().item(),
            "xyz_mae":xyz.mean().item(), "rpy_mae":rpy.mean().item(),
            "grip_mae":err[...,6].abs().mean().item(),
            "xyz_step1":xyz[:,0].mean().item(),"xyz_step5":xyz[:,-1].mean().item()}


def restore(cls, directory):
    model = cls().cuda()
    model.load_state_dict(torch.load(directory/"best.pt",weights_only=True,map_location="cuda"))
    return model.eval()
