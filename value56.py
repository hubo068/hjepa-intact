"""Inference for the three post-grasp branches. NumPy only.

This head ranks recovery actions. The caller separately decides whether a
recovery is needed. Only first['prob'] and first['frames'] are read here.
"""
import numpy as np


VERSION = "v56.value.1"
ACTIONS = ("lift", "relocate", "search")
CLASSES = ("held", "miss", "descent", "slip")
GROUPS = ("INTACT", "Obs", "Shuffle")
HIDDEN = 1024
RANK = 12
WIDTH = 16
STEP_COST = .05 / 250.
MM_COST = .02 / 1000.
COST = dict(per_step=STEP_COST, per_mm=MM_COST)

# Camera and proprioceptive features from the verifier55 observation schema.
# Absolute hand XY, object poses, intervention tags and layout IDs are omitted.
CHANNELS = {0: "height", 1: "jaw", 2: "front_inner", 7: "det_gap",
            8: "wrist_center", 12: "wrist_spread", 13: "dark_near",
            14: "dark_dist", 17: "dark_y", 18: "dark_wrist", 21: "dark_wrist_sd",
            22: "pad_center", 25: "edge", 26: "pad_near"}
NAMES = tuple("p_" + k for k in CLASSES) + ("slow",)
NAMES += tuple(k + "_" + s for s in ("now", "prior_peak", "change") for k in CHANNELS.values())
NAMES += ("height_lost", "jaw_reopen", "jaw_min", "pad_min",
          "front_motion", "wrist_motion", "hand_motion")


def steps(action, A):
    if A not in (7, 10) or action not in ACTIONS:
        raise ValueError("Unknown recovery duration or action")
    return 50 if action == "lift" else int((14 + A + 26) * 5)


def utility(p, steps, mm):
    """Same score for predicted branches, empirical rules and realized costs."""
    return p - STEP_COST * steps - MM_COST * mm


def choose(scores):
    """Maximize utility, breaking exact ties in ACTIONS order."""
    if set(scores) != set(ACTIONS) or not all(np.isfinite(scores[k]["utility"]) for k in ACTIONS):
        raise ValueError("Expected all three finite action utilities")
    return max(ACTIONS, key=lambda k: scores[k]["utility"])


def features(first, A):
    """Four causal observations, ending immediately before recovery."""
    probs, seq = first["prob"], first["frames"]
    if A not in (7, 10) or len(seq) < 10 or set(probs) != set(CLASSES):
        raise ValueError("Expected A=7/10, four verifier scores and >=10 packets")
    p = np.array([probs[k] for k in CLASSES], float)
    if p.shape != (4,) or np.any(p < 0) or not np.isclose(p.sum(), 1., atol=1e-5):
        raise ValueError("Invalid verifier scores")
    f = np.array([seq[i] for i in (-10, -7, -4, -1)], float)
    if f.shape != (4, 29) or not np.isfinite(f).all():
        raise ValueError("Invalid verifier history")
    x = f[:, list(CHANNELS)]
    movement = [np.linalg.norm(np.diff(f[:, k:k+2], axis=0), axis=1).sum()
                for k in (16, 19, 27)]
    return np.r_[p, float(A == 10), x[-1], x[:-1].max(0), x[-1] - x[-2],
                 f[:, 0].max() - f[-1, 0], f[-1, 1] - f[:, 1].min(), f[:, 1].min(),
                 f[:, 22].min(), movement]


def normalize(model, x, hidden):
    """Shared train-only observation scaling and actor feature projection."""
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != len(NAMES) or not np.isfinite(x).all():
        raise ValueError("Invalid observation vector")
    z = np.clip((x - model["mean"]) / model["scale"], -4., 4.)
    h = np.zeros((len(z), RANK))
    if model["group"] != "Obs":
        raw = np.asarray(hidden, float)
        if raw.shape != (len(z), HIDDEN) or not np.isfinite(raw).all():
            raise ValueError("Expected one finite Full_601 activation per observation")
        h = .5 * np.clip((raw - model["center"]) @ np.asarray(model["projection"]), -3., 3.)
    return np.column_stack((z, h))


def forward(params, z):
    shared = np.tanh(z @ np.asarray(params["w"]) + params["b"])
    head = (shared @ np.asarray(params["out"]) + params["bias"]
            + z[:, :5] @ np.asarray(params["skip"]))
    logits, distance_z = head[:, :3], head[:, 3:]
    p = 1. / (1. + np.exp(-np.clip(logits, -60., 60.)))
    return shared, p, distance_z


def batch(model, x, hidden):
    """Return independent success probabilities and expected TCP paths in mm."""
    _, p, standardized = forward(model, normalize(model, x, hidden))
    mm = np.maximum(0., standardized * model["mm_scale"] + model["mm_mean"])
    if p.shape != (len(x), 3) or mm.shape != p.shape or not np.isfinite([p, mm]).all():
        raise ValueError("Invalid recovery values")
    return p, mm


def predict(model, first, hidden, A):
    """Return {action: {p, mm, steps, utility}}. Hidden may be None for Obs."""
    if (model["version"] != VERSION or model["group"] not in GROUPS or
            tuple(model["actions"]) != ACTIONS or tuple(model["features"]) != NAMES
            or model["cost"] != COST):
        raise ValueError("Incompatible value checkpoint")
    p, mm = batch(model, features(first, A)[None], None if hidden is None else [hidden])
    result = {}
    for i, action in enumerate(ACTIONS):
        n = steps(action, A)
        result[action] = dict(p=float(p[0, i]), mm=float(mm[0, i]), steps=n,
                              utility=float(utility(p[0, i], n, mm[0, i])))
    return result
