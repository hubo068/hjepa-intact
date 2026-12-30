"""Robot bridge for contiguous 8-observation, 7-transition experiments.

These are cached 30 Hz simulation actions and three frozen 6 Hz DINO views.
The 20-step settling prefix precedes packet 0. The cache is not an RGB ViT
training set. Only INPUT belongs in a deployed observation. Other fields are
training targets, masks, or diagnostics. In particular an eight-frame window
must never be handed to a single online decision.
"""
from pathlib import Path
import hashlib
import json

import numpy as np

INPUT = ("robot", "prev", "views", "ids", "skills", "goals")
SCALE = (.15, .26, .16, 1., 1., 1., 1.) * 2
TAGS = tuple(f"train{i:02d}" for i in range(7))
PACKETS, FRAMES = 114, 8
STARTS = PACKETS - FRAMES + 1
EPS = 1.e-6


def inputs91():
    """Direct files to freeze in addition to transitive code dependencies."""
    files = ["logs/v055c_design.json", "cache/v055c/dino65.pt"]
    for tag in (*TAGS, "dev"):
        files.extend(f"{prefix}{tag}.{ext}" for prefix in ("cache/v055c/", "cache/v055f/label_")
                     for ext in ("npz", "json"))
    return files


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _roots(train, dev):
    a, b = np.asarray(train["seed"]), np.asarray(dev["seed"])
    _require(a.ndim == b.ndim == 1 and len(a) and len(b), "empty roots")
    _require(len(set(a.tolist()+b.tolist())) == len(a)+len(b), "repeated root across tracks")
    _require(not train["fix"].any() and not dev["fix"].any(), "correction trace in ordinary split")
    taught = np.asarray(train["teach"], bool)
    _require(taught.shape == (len(a), PACKETS, 2), "imitation mask")
    full = taught.all((1, 2))
    _require(full.any() and np.array_equal(full, taught.any((1, 2))), "partial or absent supervision")
    return full


def _check(x):
    n = len(x["seed"])
    shapes = dict(robot=(5, 28), prev=(5, 14), views=(3, 384), goals=(2, 4),
                  ids=(2,), skills=(2,), y=(5, 14), teach=(2,), fix=(),
                  object_future=(2, 2, 6), object_valid=(2, 2), object_hold=(2, 2),
                  object_lost=(2, 2), object_risk=(2, 2), next_robot=(5, 28),
                  next_views=(3, 384), far_views=(3, 384), next_valid=(), far_valid=())
    for key, tail in shapes.items():
        _require(x[key].shape == (n, PACKETS, *tail) and np.isfinite(x[key]).all(),
                 f"invalid {key}")
    _require(np.array_equal(x["next_robot"][:, :-1], x["robot"][:, 1:]), "next state alignment")
    for lag, label in ((1, "next"), (4, "far")):
        _require((x[label+"_valid"] == (np.arange(PACKETS)+lag < PACKETS)).all(), "future mask")
        _require(np.array_equal(x[label+"_views"][:, :-lag], x["views"][:, lag:]), "view alignment")
    # Independent reconstruction from the cache of issued, post-projection TCP.
    _require(np.allclose(x["prev"][:, 1:]*np.asarray(SCALE), x["y"][:, :-1],
                         atol=1.e-6, rtol=0), "past packet differs from actual issue")


def hand25(inputs, beta):
    """Hand25 in physical TCP units. Match net65.reference + control68 + policy72."""
    import torch
    ids, goals = inputs["ids"], inputs["goals"]
    prev, robot = inputs["prev"], inputs["robot"]
    lead = tuple(ids.shape[:-1])
    _require(ids.shape[-1] == 2 and goals.shape == (*lead, 2, 4)
             and prev.shape == (*lead, 5, 14) and robot.shape == (*lead, 5, 28)
             and beta.shape == (2, 163, 5, 35), "Hand25 input dimensions")
    with torch.autocast(device_type=ids.device.type, enabled=False):
        loc = goals.float().reshape(-1, 2, 4)
        x = torch.cat((torch.ones_like(loc[..., :1]), loc*10.), -1)
        w = beta[torch.arange(2, device=ids.device), ids.reshape(-1, 2)]
        fit = (x.unsqueeze(2) @ w.float()).reshape(-1, 2, 5, 7)
        fit = fit.transpose(1, 2).reshape(*lead, 5, 14)
        last = prev[..., -1:, :].float()
        scale = last.new_tensor(SCALE)
        xyz = last.new_tensor([1., 1., 1., 0., 0., 0., 0.]*2)
        reference = .25*fit + .75*last*scale
        return reference + .75*((robot[..., -1:, :14].float()-last)*scale*xyz)


def normalize91(y, stats, absolute=False):
    prefix = "absolute_" if absolute else ""
    return (y.float()-stats[prefix+"mean"])/stats[prefix+"std"]


def decode91(x, stats, absolute=False):
    """Unstandardize. In Hand25 mode this gives a residual, not the full command."""
    prefix = "absolute_" if absolute else ""
    return x.float()*stats[prefix+"std"]+stats[prefix+"mean"]


def previous91(inputs, stats, previous_ref=None, absolute=False):
    """Use last *issued* command, not the pre-projection prediction.

    For residual mode, cache the prior decision's reference per environment.
    Pass None on the first post-settle packet, including after every reset.
    Absolute mode has the measured settling commands available immediately.
    """
    prev = inputs["prev"].float()
    issued = prev*prev.new_tensor(SCALE)
    if absolute:
        return normalize91(issued, stats, True)
    if previous_ref is None:
        return normalize91(issued.new_zeros(issued.shape), stats)
    _require(previous_ref.shape == prev.shape, "previous reference must align with issued packet")
    return normalize91(issued-previous_ref, stats)


def _moments(y, ref):
    """Population moments per physical channel, once per training command."""
    stats = {}
    for prefix, values in (("", y-ref), ("absolute_", y)):
        flat = values.double().reshape(-1, 14)
        stats[prefix+"mean"] = flat.mean(0).float()
        stats[prefix+"std"] = flat.std(0, unbiased=False).clamp_min(EPS).float()
    return stats


def _actions(data, stats):
    import torch
    y, ref = data["y"], data["ref"]
    data["action"] = normalize91(y-ref, stats)
    data["absolute"] = normalize91(y, stats, True)
    head = previous91({"prev":data["prev"][:, :1]}, stats)
    tail = previous91({"prev":data["prev"][:, 1:]}, stats, ref[:, :-1])
    data["history"] = torch.cat([head, tail], 1)
    data["prev_absolute"] = previous91(data, stats, absolute=True)


def load91(device="cuda"):
    """Load ordinary successes for training, and *all* development trajectories.

    Returns train, dev, beta, stats, meta. Every data tensor has leading
    dimensions [root,114]. Root IDs stay in meta, never in the model tensors.
    """
    import torch
    import dataset69 as ds
    import design65
    import net65
    import sensor65
    from baseline62 import digest

    _require(__debug__, "cache checks require standard Python")
    _require(INPUT == tuple(net65.INPUT) and tuple(sensor65.SCALE)*2 == SCALE
             and sensor65.BINS == 163, "deployment interface drift")
    _require(tuple(design65.TAGS[:8]) == (*TAGS, "dev"), "source tag drift")
    lock = design65.read(design65.LOCK)["seeds"]
    visual = digest(Path("cache/v055c/dino65.pt"))
    for i, tag in enumerate((*TAGS, "dev")):
        _require(lock[tag] == list(design65.SEEDS[10*i:10*(i+1)]), "layout drift")
        _require(design65.read(Path(f"cache/v055c/{tag}.json"))["dino"] == visual,
                 "visual checkpoint mismatch")
    train, dev = ds.load(TAGS, False), ds.load(["dev"], False)
    _check(train)
    _check(dev)
    accepted = _roots(train, dev)
    _require((len(accepted), int(accepted.sum()), len(dev["seed"])) == (70, 34, 10),
             "ordinary source split drift")
    chosen = {k:v[accepted] for k,v in train.items()}
    fitted = net65.affine_fit({k:chosen[k] for k in ("ids", "goals", "y")})
    _require(np.isfinite(fitted).all(), "nonfinite prior")
    beta = torch.as_tensor(fitted, dtype=torch.float32)

    def convert(d):
        fields = {k:torch.as_tensor(v, dtype=torch.long if k in ("ids","skills") else torch.float32)
                  for k,v in d.items() if k!="seed"}
        fields["ref"] = hand25(fields, beta)
        return fields

    # Fit statistics on CPU once, independent of the execution device.
    a, b = convert(chosen), convert(dev)
    stats = _moments(a["y"], a["ref"])
    for x in (a,b):
        _actions(x, stats)
    parameters = {k:v.tolist() for k,v in stats.items()}
    meta = dict(train_seeds=chosen["seed"].tolist(), dev_seeds=dev["seed"].tolist(),
                excluded_train_seeds=train["seed"][~accepted].tolist(),
                train_windows=len(a["y"])*STARTS, dev_windows=len(b["y"])*STARTS,
                packets=PACKETS, frame_count=FRAMES, train_steps=len(a["y"])*PACKETS*5,
                stats=parameters, std_floor=EPS, dino_sha256=visual,
                beta_sha256=hashlib.sha256(fitted.tobytes()).hexdigest(),
                stats_sha256=hashlib.sha256(json.dumps(parameters, sort_keys=True,
                    allow_nan=False).encode("utf8")).hexdigest())
    def move(d):
        return {k:v.to(device) for k,v in d.items()}
    return move(a), move(b), beta.to(device), move(stats), meta


def window91(data, trajectory, start):
    """Sample exact within-root sequences and the same seven transitions flattened.

    The first return contains targets as well as observations. Do not include
    the eighth action in the loss. The second return excludes the endpoint.
    """
    import torch
    device = data["y"].device
    def index(value, size):
        a = torch.as_tensor(value, device=device)
        _require(a.ndim == 1 and len(a) and a.dtype in (torch.int32, torch.int64),
                 "window indices must be nonempty integer vectors")
        _require(bool(((a>=0)&(a<size)).all()), "out-of-bounds window")
        return a.long()
    rows = index(trajectory, len(data["y"]))
    columns = index(start, STARTS)
    _require(rows.shape == columns.shape and data["y"].shape[1] == PACKETS,
             "invalid temporal index")
    ticks = columns[:, None]+torch.arange(FRAMES, device=device)
    seq = {k:v[rows[:, None], ticks] for k,v in data.items()}
    return seq, {k:v[:, :-1].flatten(0, 1) for k,v in seq.items()}
