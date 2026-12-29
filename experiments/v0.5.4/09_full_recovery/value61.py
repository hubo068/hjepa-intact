"""NumPy deployment of a six-action recovery head for the frozen Full_601 Actor.

The only model inputs are pre-decision features and the last executed Actor
activation. Left-arm targets use the all-zero Actor sentinel.
"""
import numpy as np


VERSION = "value61.1"
ACTIONS = ("continue", "relift", "regrab", "view", "pose", "switch")
GROUPS = ("obs", "intact")
OBS, ACTOR, RANK, WIDTH = 32, 1024, 8, 16
N = len(ACTIONS)
MAX_STEPS = 590
PIECE_WEIGHT, COUNT_WEIGHT, PENALTY, COST_SCALE = .20, .10, .10, 180.
SCORING = (PIECE_WEIGHT, COUNT_WEIGHT, PENALTY, COST_SCALE)
SHAPES = dict(mean=(OBS,), scale=(OBS,), center=(ACTOR,), axes=(ACTOR, RANK),
              w=(OBS+RANK, WIDTH), embedding=(N, WIDTH), out=(N, WIDTH, 4),
              prior=(N, 3), mask=(N, 3), cost_mean=(N,), cost_sd=(N,))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def array(values, shape, name):
    a = np.asarray(values)
    require(a.shape == shape and a.dtype.kind in "fiu" and np.isfinite(a).all(),
            f"Expected finite {name} of shape {shape}")
    return a.astype(np.float64, copy=False)


def utility(prob, piece, count, cost):
    return prob + PIECE_WEIGHT*piece + COUNT_WEIGHT*count/3. - PENALTY*cost/COST_SCALE


def inputs(group, par, x, actor):
    z = np.clip((x-par["mean"])/par["scale"], -4., 4.)
    h = np.zeros((len(x), RANK))
    if group == "intact":
        active = np.any(actor != 0, axis=1)
        h[active] = np.clip((actor[active]-par["center"]) @ par["axes"], -3., 3.)
    return np.concatenate((z, h), axis=1)


def forward(par, z):
    """Logits for full success, target and other pieces given failure, plus cost."""
    h = np.tanh((z @ par["w"])[:, None, :] + par["embedding"])
    delta = np.einsum("naw,awo->nao", h, par["out"])
    prior = par["prior"]
    logits = np.log(prior)-np.log1p(-prior) + delta[:, :, :3]*par["mask"]
    return logits, delta[:, :, 3], h


def sigmoid(logits):
    return 1./(1.+np.exp(-np.clip(logits, -60., 60.)))


class Value61:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            require(str(f["version"]) == VERSION and tuple(f["actions"]) == ACTIONS
                    and tuple(f["scoring"]) == SCORING and int(f["max_steps"]) == MAX_STEPS,
                    "Incompatible model or utility")
            self.group = str(f["group"])
            self.seed = int(f["seed"])
            require(self.group in GROUPS, "Unknown model")
            self.params = {k:array(f[k], shape, k) for k,shape in SHAPES.items()}
        p = self.params
        require(np.all((p["prior"] > 0) & (p["prior"] < 1)) and np.all(p["scale"] > 0)
                and np.all(p["cost_sd"] >= 0) and np.isin(p["mask"], [0,1]).all()
                and np.all((p["cost_mean"] >= 0) & (p["cost_mean"] <= MAX_STEPS)),
                "Invalid model scaling or priors")

    def batch(self, x, actor):
        x = array(x, (len(x), OBS), "observations")
        actor = array(actor, (len(x), ACTOR), "actor features")
        par = self.params
        logits, cost_z, _ = forward(par, inputs(self.group, par, x, actor))
        # Full success implies all three pieces passed. Conversely, a failed
        # withdrawal can leave three passed pieces without full success.
        whole, target_fail, others_fail = np.moveaxis(sigmoid(logits), -1, 0)
        piece = whole + (1.-whole)*target_fail
        count = piece + 2.*(whole + (1.-whole)*others_fail)
        cost = np.clip(par["cost_mean"]+cost_z*par["cost_sd"], 0., MAX_STEPS)
        scores = utility(whole, piece, count, cost)
        require(np.isfinite(scores).all(), "Nonfinite branch scores")
        return whole, piece, count, cost, scores

    def predict(self, x, actor):
        """Return six candidates per field. Exact ties choose the first index."""
        p, t, n, c, score = self.batch([x], [actor])
        return dict(action=int(score[0].argmax()), prob=p[0].tolist(), piece=t[0].tolist(),
                    count=n[0].tolist(), cost=c[0].tolist(), utility=score[0].tolist())
