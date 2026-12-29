"""NumPy-only action-conditioned value head for a frozen Full_601 Actor.

Action indices 0, 1, 2 mean continue, relift, regrab. The caller supplies
only a 32-vector of causal observations and the latest 1024 Actor activations.
The all-zero Actor sentinel is reserved for unavailable features (left arm).
"""
import numpy as np


ACTIONS = ("continue", "relift", "regrab")
GROUPS = ("intact", "obs", "constant")
VERSION = "value60.1"
OBS, ACTOR, RANK, WIDTH = 32, 1024, 8, 16
MAX_STEPS = 180.
PENALTY = .10
SHAPES = dict(mean=(OBS,), scale=(OBS,), center=(ACTOR,), axes=(ACTOR,RANK),
              w=(OBS+RANK,WIDTH), embedding=(3,WIDTH), out=(3,WIDTH,2),
              prior=(3,), success_mask=(3,), cost_mean=(3,), cost_sd=(3,))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def array(values, shape, name):
    a = np.asarray(values)
    require(a.shape == shape and a.dtype.kind in "fiu" and np.isfinite(a).all(),
            f"Expected finite {name} of shape {shape}")
    return a.astype(np.float64, copy=False)


def utility(prob, cost):
    return prob - PENALTY*cost/MAX_STEPS


def inputs(group, par, x, actor):
    """The observation-only ablation has identical layer shapes and a zero Actor input."""
    z = np.clip((x-par["mean"])/par["scale"], -4., 4.)
    h = np.zeros((len(x), RANK))
    if group == "intact":
        active = np.any(actor != 0, axis=1)
        h[active] = np.clip((actor[active]-par["center"]) @ par["axes"], -3., 3.)
    return np.concatenate((z, h), axis=1)


def forward(par, z):
    # Explicit one-hot action embeddings condition a common state projection.
    hidden = np.tanh((z @ par["w"])[:,None,:] + par["embedding"])
    delta = np.einsum("naw,awo->nao", hidden, par["out"])
    q = par["prior"]
    logits = np.log(q)-np.log1p(-q) + delta[:,:,0]*par["success_mask"]
    p = 1./(1.+np.exp(-np.clip(logits, -60., 60.)))
    return p, delta[:,:,1], hidden


class Value60:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            require(str(f["version"]) == VERSION and tuple(f["actions"]) == ACTIONS and
                    float(f["penalty"]) == PENALTY and float(f["max_steps"]) == MAX_STEPS,
                    "Incompatible checkpoint or utility")
            self.group = str(f["group"])
            require(self.group in GROUPS, "Unknown model")
            shapes = SHAPES if self.group != "constant" else {k:(3,) for k in ("prior","cost_mean")}
            self.params = {k:array(f[k], shape, k) for k,shape in shapes.items()}
        p = self.params
        require(np.all((0 <= p["prior"]) & (p["prior"] <= 1)) and
                np.all((0 <= p["cost_mean"]) & (p["cost_mean"] <= MAX_STEPS)), "Invalid means")
        if self.group != "constant":
            require(np.all((p["prior"]>0) & (p["prior"]<1)) and np.all(p["scale"]>0) and
                    np.all(p["cost_sd"]>=0) and np.isin(p["success_mask"],[0,1]).all(),
                    "Invalid scaling or class prior")

    def batch(self, x, actor):
        x = array(x, (len(x),OBS), "observations")
        actor = array(actor, (len(x),ACTOR), "actor features")
        par = self.params
        if self.group == "constant":
            p,c = (np.broadcast_to(par[k],(len(x),3)) for k in ("prior","cost_mean"))
        else:
            z = inputs(self.group, par, x, actor)
            p, cost_z, _ = forward(par, z)
            c = np.clip(par["cost_mean"]+cost_z*par["cost_sd"], 0., MAX_STEPS)
        u = utility(p,c)
        require(np.isfinite(u).all(), "Nonfinite branch scores")
        return p,c,u

    def predict(self, x, actor):
        """Single-state JSON result. np.argmax breaks exact ties in execution order."""
        p,c,u = self.batch([x],[actor])
        return dict(action=int(np.argmax(u[0])), prob=p[0].tolist(),
                    cost=c[0].tolist(), utility=u[0].tolist())
