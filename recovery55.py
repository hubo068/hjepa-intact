"""Observation-only, one-decision recovery policy for V0.5.3 supplement.

Online interface is deliberately limited to verifier scores, a causal camera /
robot history and (for Joint) the final 1024-channel INTACT actor activation.
No physical labels, intervention flags, seeds or trial outcomes are accepted.
"""
import numpy as np


VERSION = "v53b.recovery.1"
CLASSES = ("held", "miss", "descent", "slip")
ACTIONS = ("accept", "lift", "relocate", "search")
HIDDEN = 1024
RANK = 12
WIDTH = 16
BASE = ("height", "jaw", "front_inner", "front_outer", "front_other", "front_y",
        "det_conf", "det_gap", "wrist_center", "wrist_region", "wrist_other",
        "wrist_y", "wrist_spread")
NAMES = tuple(f"p_{c}" for c in CLASSES)
NAMES += tuple(f"{name}_{t}" for t in ("now", "peak", "change") for name in BASE)
NAMES += ("height_loss", "jaw_min", "jaw_reopen", "wrist_fade", "front_fade")


def features(probs, frames):
    """Use the 13 common verifier channels at times 0, -15, -30 and -45 steps."""
    if set(probs) != set(CLASSES) or len(frames) < 10:
        raise ValueError("Expected four verifier scores and >=10 packet observations")
    p = np.array([probs[k] for k in CLASSES], float)
    if p.shape != (4,) or np.any(p < 0.) or not np.isclose(p.sum(), 1., atol=1e-5):
        raise ValueError("Invalid verifier scores")
    a = np.array([frames[i][:len(BASE)] for i in (-10, -7, -4, -1)], float)
    if a.shape != (4, len(BASE)) or not np.isfinite(a).all():
        raise ValueError("Invalid camera / robot observation")
    peak = a[:-1].max(axis=0)
    return np.r_[p, a[-1], peak, a[-1] - a[-2], a[:, 0].max() - a[-1, 0],
                 a[:, 1].min(), a[-1, 1] - a[:, 1].min(),
                 peak[9] - a[-1, 9], peak[2] - a[-1, 2]]


def inputs(model, x, hidden):
    """Training and inference share this standardization and projection."""
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != len(NAMES) or not np.isfinite(x).all():
        raise ValueError("Invalid observations")
    # Train-only standardization. The two arms differ only by the final block.
    y = np.clip((x - model["mean"]) / model["scale"], -4., 4.)
    h = np.zeros((len(y), RANK))
    if model["group"] == "Joint":
        raw = np.asarray(hidden, float)
        if raw.shape != (len(y), HIDDEN) or not np.isfinite(raw).all():
            raise ValueError("Joint requires finite 1024-channel INTACT activations")
        # Limit leverage of out-of-distribution activations on this small fit.
        h = .5 * np.clip((raw - model["center"]) @ np.asarray(model["projection"]), -3., 3.)
    elif model["group"] != "Obs":
        raise ValueError("Unknown recovery group")
    return np.column_stack((y, h))


def forward(model, u):
    """Score all four actions with learned weights. No class-to-action rule."""
    layer = np.tanh(u @ np.asarray(model["w"]) + model["b"])
    logits = (layer @ np.asarray(model["out"]) + model["bias"]
              + u[:, :4] @ np.asarray(model["skip"]))
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return layer, e / e.sum(axis=1, keepdims=True)


def predict(model, probs, frames, hidden=None):
    """Normalized policy scores, not empirical action success probabilities."""
    if (model["version"] != VERSION or tuple(model["actions"]) != ACTIONS
            or tuple(model["features"]) != NAMES):
        raise ValueError("Incompatible recovery policy")
    x = features(probs, frames)[None]
    u = inputs(model, x, None if hidden is None else [hidden])
    _, scores = forward(model, u)
    if scores.shape != (1, 4) or not np.isfinite(scores).all():
        raise ValueError("Invalid recovery output")
    return dict(zip(ACTIONS, map(float, scores[0])))
