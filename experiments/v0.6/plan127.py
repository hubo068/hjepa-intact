"""V0.6.1. Two-stage, action-conditioned micro-planning for a frozen 5x14 actor.

An intervention is a pair of coarse vertical motion intents on one assigned
arm. Predict after five controls and after another fifteen. Replan every five.
This does not select a color or an arm, nor identify counterfactual outcomes
from unpaired demonstrations. The two arms share parameters, not decisions.
Red, yellow and green assignments still come from the common dispatcher.

Temporal contract: policy tensors end at t. Only offline examples contain
demonstrated intent IDs or observed outcomes. At inference we enumerate all
nine possibilities. The adapter receives desired (success-only) relations,
not predicted failures. The actor computes z_star - z exactly once.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import robotdata91 as ds


SEEDS = (3072, 3073)
LOW = ("BC", "I11")
FITS = ("H0", "HJ", "NoAction")
MODES = (*FITS, "Copy", "Permute", "Forced", "ZeroIntent")
STEPS, BATCH = 600, 128
UPDATES = STEPS * (len(FITS) + len(LOW))
VERSION = "V06-127a"
H = (1, 4)
Z, R = 96, 8
COLORS = ("red", "yellow", "green")
# Sum of two increments: at t+5 relative to t, then t+20 relative to t+5.
# 0 level, 1 up, 2 down. These are quantization bins for training labels,
# never an output height, a pick threshold or a command correction.
BINS = (.005, .015)
LOWDIR = Path("weights/v056_fit122")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _path(seed, low):
    _require(seed in SEEDS and low in LOW, "unregistered executor or seed")
    return LOWDIR / f"{low}_{seed}.pt"


def inputs(seed):
    return list(ds.inputs91()) + [_path(seed, name).as_posix() for name in LOW]


def _digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _hash(module):
    h = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def teacher(views):
    # Same frozen 3x384 -> 96 DINO projection as hjepa86.teacher.
    return views.float().reshape(*views.shape[:-2], Z, 12).mean(-1)


def inputs_now(x):
    """Validate one decision. No score, elapsed episode time or future frame."""
    _require(set(x) == set(ds.INPUT), "unexpected observation channel")
    b = len(x["ids"])
    for k, shape in dict(ids=(2,), skills=(2,), goals=(2, 4), robot=(5, 28),
                         prev=(5, 14), views=(3, 384)).items():
        _require(x[k].shape == (b, *shape), f"incorrect {k} time axis")
    ids = x["ids"].long()
    active = ids > 0
    color = (F.one_hot(((ids - 1) // 54).clamp_min(0), 3) * active[..., None]).float()
    skill = F.one_hot(x["skills"].long(), 5).float()
    target = x["goals"].float()
    robot = x["robot"].float()
    hands = (robot[:, -1, :14] * robot.new_tensor(ds.SCALE)).reshape(b, 2, 7)
    # Deliberately omit the clock token within each color from the planner.
    # The unchanged actor still receives the original tokens and fitted prior.
    obj = torch.cat((color, skill, target, (target[..., :2] - hands[..., :2]) *
                     active[..., None]), -1)
    raw = torch.cat((robot.flatten(1), x["prev"].float().flatten(1), obj.flatten(1)), -1)
    side = torch.eye(2, device=raw.device).expand(b, 2, 2)
    return raw, teacher(x["views"]), torch.cat((color, skill, side), -1), active


def _intent(y0, y1, y4):
    a = torch.stack((y1 - y0, y4 - y1), -1)
    bins = a.new_tensor(BINS)
    c = (a > bins).long() + 2 * (a < -bins).long()
    return 3 * c[..., 0] + c[..., 1]


def _code(k):
    return F.one_hot(torch.stack((k // 3, k % 3), -1), 3).flatten(-2).float()


def _task(d):
    return {k: d[k] for k in ds.INPUT}


def _take(d, ix):
    return {k: v[ix] for k, v in d.items()}


def _named(seed, device):
    import dyn122
    return {g: dyn122.restore(_path(seed, g), device=device, expected=(g, seed)).eval().requires_grad_(False)
            for g in LOW}


def _data():
    """Check cache digests and original splits before constructing labels."""
    import dataset69
    train = dataset69.load(ds.TAGS, False)
    dev = dataset69.load(["dev"], False)
    ds._check(train)
    ds._check(dev)
    complete = ds._roots(train, dev)
    _require((len(complete), int(complete.sum()), len(dev["seed"])) == (70, 34, 10),
             "unexpected training or development roots")
    meta = dict(train=train["seed"].tolist(), dev=dev["seed"].tolist(),
                successful=train["seed"][complete].tolist())

    def episodes(d, tags):
        rows = []
        for tag in tags:
            with Path(f"cache/v055c/{tag}.json").open(encoding="utf8") as file:
                rows.extend(json.load(file)["rows"])
        _require([r["seed"] for r in rows] == d["seed"].tolist(), "misaligned outcomes")
        _require([bool(r["bridge"] and r["event"]) for r in rows] ==
                 d["teach"].all((1, 2)).tolist(), "teaching mask changed")
        completed = np.array([[p["event"] and p["passed"]
                               for p in (r["pieces"][c] for c in COLORS)]
                              for r in rows], np.float32)
        return _examples(d, completed)
    return episodes(train, ds.TAGS), episodes(dev, ["dev"]), meta


def _examples(d, completed):
    """Supervision from the executed continuation, never a label for other candidates."""
    n, t = d["ids"].shape[:2]
    _require(t == ds.PACKETS and completed.shape == (n, 3), "invalid outcomes")
    raw = {k: torch.as_tensor(d[k], dtype=torch.long if k in ("ids", "skills")
                              else torch.float32) for k in (*ds.INPUT, "y", "teach",
                              "object_future", "object_hold", "object_valid", "object_lost")}
    x = {k: raw[k].flatten(0, 1) for k in ds.INPUT}
    _, _, _, active = inputs_now(x)
    # Supervise +20 only on complete continuations of this same assignment.
    # Never concatenate the start of the next root onto the final packet.
    ticks = torch.arange(t)
    def later(key, lag):
        return raw[key][:, (ticks + lag).clamp_max(t-1)].flatten(0, 1)
    ids = x["ids"]
    valid = active & (later("ids", 4) == ids + 4)
    valid &= later("object_valid", 0).bool().all(-1)
    valid &= (ticks + 4 < t).repeat(n)[:, None]
    # Crossing the scripted skill boundary is not an observed continuation
    # of the same active skill. Keep distinct labels for readout and masking.
    same_skill = valid & (later("skills", 4) == x["skills"])
    hand = (x["robot"][:, -1, :14] * x["robot"].new_tensor(ds.SCALE)).reshape(-1, 2, 7)
    def control(lag):
        return later("y", lag)[:, -1].reshape(-1, 2, 7)[..., 2]
    action = _intent(hand[..., 2], control(0), control(3))
    # Path is measured TCP distance over the next 20 simulation controls.
    buffer = torch.cat([later("robot", lag)[:, :, :14] for lag in range(1, 5)], 1)
    pose = (buffer * buffer.new_tensor(ds.SCALE)).reshape(-1, 20, 2, 7)
    dist = torch.diff(torch.cat((hand[:, None], pose), 1)[..., :3], dim=1)
    path = dist.norm(dim=-1).sum(1)
    # Block xyz, object relative to hand xyz, independent sustained grip,
    # measured closure. These annotations never enter inputs_now.
    rel = later("object_future", 0)
    hold = later("object_hold", 0)
    grip = pose[:, [4, 19], :, 6].transpose(1, 2)
    rel = torch.cat((rel / rel.new_tensor(ds.SCALE[:3] * 2),
                     hold[..., None], grip[..., None]), -1)
    color = ((ids - 1) // 54).clamp_min(0)
    success = torch.as_tensor(completed).repeat_interleave(t, dim=0).gather(1, color)
    risk = later("object_lost", 0)[..., 1]
    truth = torch.stack((success, risk, path / .4), -1)
    view = torch.stack([teacher(later("views", lag)) for lag in H], 1)
    teach = later("teach", 0).bool().all(-1)
    batch = dict(**x, y=later("y", 0), action=action, valid=valid, within=same_skill,
                 teach=teach, truth=truth, relations=rel, future=view,
                 next_index=(torch.arange(n*t) + 3).minimum(
                     torch.arange(1, n+1).repeat_interleave(t) * t - 1))
    _require(all(v.isfinite().all() for v in batch.values()), "invalid trajectory")
    return batch


def _mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.LayerNorm(b), nn.GELU(), nn.Linear(b, c))


def _average(value, valid):
    return (value * valid.float()).sum() / valid.sum().clamp_min(1)


def _nrm(x):
    return x.mean(0), x.std(0, unbiased=False).clamp_min(.01)


class Planner(nn.Module):
    """Same weights at initialization. H0 uses parallel direct scores, no rollout."""
    def __init__(self, mode):
        super().__init__()
        _require(mode in FITS, "unknown planner")
        self.mode = mode
        # 140 measured, 70 issued, 2 x 14 object and task features.
        for name, n in (("sensor", 238), ("view", Z)):
            self.register_buffer(name + "_mean", torch.zeros(n))
            self.register_buffer(name + "_std", torch.ones(n))
        self.context = _mlp(238 + Z, 256, 128)
        self.f1 = _mlp(128 + 2 + Z + 3, 256, Z)
        self.f2 = _mlp(128 + 2 + Z + 6, 256, Z)
        self.read = _mlp(2 * Z, 128, 3)
        self.relation = _mlp(Z, 96, R)
        self.desired = _mlp(Z, 96, R)

    @torch.no_grad()
    def calibrate(self, train):
        sensor, view, _, _ = inputs_now(_task(train))
        for name, value in (("sensor", sensor), ("view", view)):
            mu, std = _nrm(value)
            getattr(self, name + "_mean").copy_(mu)
            getattr(self, name + "_std").copy_(std)

    def forward(self, x, actions, intervention=""):
        # actions: [B, arms, K]. Offline K=1 is the observed intent.
        sensor, view, fields, active = inputs_now(x)
        b, _, k = actions.shape
        v = (view - self.view_mean) / self.view_std
        sensor = (sensor - self.sensor_mean) / self.sensor_std
        c = self.context(torch.cat((sensor, v), -1))
        arms = torch.cat((c[:, None].expand(-1, 2, -1), fields[..., -2:]), -1)
        ctx = arms[:, :, None].expand(-1, -1, k, -1)
        here = v[:, None, None].expand(-1, 2, k, -1)
        code = _code(actions)
        if self.mode == "NoAction":
            code = torch.zeros_like(code)
        h1 = self.f1(torch.cat((ctx, here, code[..., :3]), -1))
        if self.mode == "H0":
            h2 = self.f2(torch.cat((ctx, here, code), -1))
        else:
            h1 = here + h1
            h2 = h1 + self.f2(torch.cat((ctx, h1, code), -1))
        pred = torch.stack((h1, h2), -2)
        if intervention == "Copy":
            pred = torch.stack((here, here), -2)
        # Rotate ONLY the consequences used for ranking. Keep proposal identities
        # and desired goals in their original order.
        consequence = pred.roll(1, dims=2) if intervention == "Permute" else pred
        read = self.read(consequence.flatten(-2))
        outcome = torch.cat((read[..., :2].sigmoid(), F.softplus(read[..., 2:])), -1)
        if self.mode == "NoAction" or intervention == "Copy":
            # All candidates are identical. Broadcast one value to avoid a
            # floating-point tie break when GEMM uses different tail kernels.
            outcome = outcome[:, :, :1].expand_as(outcome)
        score = outcome[..., 0] - .25*outcome[..., 1] - .1*outcome[..., 2]
        return dict(score=score, logits=read, predicted=pred, outcome=outcome,
                    desired=self.desired(pred), relation=self.relation(pred),
                    code=code, fields=fields, active=active)

    def objective(self, d):
        out = self(_task(d), d["action"][..., None])
        valid = d["valid"]
        wanted = valid & d["teach"][:, None]
        logits = out["logits"].squeeze(2)
        y = d["truth"]
        terms = dict()
        err = F.binary_cross_entropy_with_logits(logits[..., :2], y[..., :2], reduction="none")
        terms["success"] = _average(err[..., 0], valid)
        terms["risk"] = _average(err[..., 1], valid)
        terms["cost"] = _average(F.smooth_l1_loss(out["outcome"][:, :, 0, 2],
                                                  y[..., 2], reduction="none"), valid)
        def difference(key):
            return F.smooth_l1_loss(out[key].squeeze(2), d["relations"],
                                    reduction="none").mean((-2, -1))
        terms["goal"] = _average(difference("desired"), wanted)
        terms["relation"] = _average(difference("relation"), valid)
        total = terms["success"] + terms["risk"] + .25*terms["cost"] + terms["goal"] + terms["relation"]
        if self.mode != "H0":
            future = (d["future"] - self.view_mean) / self.view_std
            error = (out["predicted"].squeeze(2) - future[:, None]).square().mean((-2, -1))
            terms["latent"] = _average(error, valid)
            total = total + terms["latent"]
        return total, terms

def _bundle(info, choice):
    b, a = choice.shape
    batch = torch.arange(b, device=choice.device)[:, None]
    arm = torch.arange(a, device=choice.device)[None]
    # Selected intents are always legal. A masked out arm contributes zeros.
    mask = info["active"].float()
    code = info["code"][batch, arm, choice]
    intent = torch.cat((info["fields"], code), -1) * mask[..., None]
    g = info["desired"][batch, arm, choice] * mask[..., None, None]
    return intent.flatten(1), g[:, :, 0].flatten(1), g[:, :, 1].flatten(1), mask


class Adapter(nn.Module):
    """One frozen map per low-level checkpoint for BOTH high-level policies."""
    def __init__(self):
        super().__init__()
        self.u = _mlp(32, 64, 64)
        self.short = _mlp(16, 128, 256)
        self.long = _mlp(16, 128, 256)
        self.info = _mlp(4, 32, 32)
        self.network = nn.Sequential(nn.Linear(800, 768), nn.LayerNorm(768), nn.GELU(),
                                     nn.Linear(768, 384), nn.LayerNorm(384), nn.GELU(),
                                     nn.Linear(384, 192))

    def forward(self, z, nominal, bundle):
        u, gk, gs, active = bundle
        b = torch.cat((active, active.new_tensor((5/30, 20/30)).expand(len(z), 2)), -1)
        # Correct the existing, frozen causal latent goal. The correction
        # vanishes with no assigned arm. Never alter the reference trajectory.
        features = torch.cat((z, self.u(u), self.short(gk), self.long(gs), self.info(b)), -1)
        delta = self.network(features)
        return nominal + delta * active.amax(-1, keepdim=True)


def _adapt_targets(d, model, planners):
    """Frozen, balanced H0/HJ predicted goals on successful training rollouts."""
    valid = d["teach"] & d["valid"].any(-1)
    ix = valid.nonzero().flatten()
    subset = _take(d, ix)
    x = _task(subset)
    target = _task(_take(d, subset["next_index"]))
    with torch.no_grad():
        z = model.state(x)
        nominal = model.target(z, x)
        future = model.state(target)
        bundles = []
        for p in planners:
            info = p(x, subset["action"][..., None])
            bundles.append(_bundle(info, torch.zeros_like(subset["action"])))
        return dict(**x, y=subset["y"], z=z, nominal=nominal, future_state=future,
                    **{f"input{j}": torch.stack(t, 1) for j, t in enumerate(zip(*bundles))})


def _adapt_objective(adapter, actor, d):
    # For each sampled window, give half the examples to H0 and half to HJ.
    # No direct model identity is an input.
    halves = torch.arange(len(d["ids"]), device=d["ids"].device) % 2
    bundle = tuple(d[f"input{j}"][torch.arange(len(halves), device=halves.device), halves]
                   for j in range(4))
    goal = adapter(d["z"], d["nominal"], bundle)
    y, _, _ = actor.predict_packet(_task(d), goal=goal)
    norm = actor.norm_std.float().clamp_min(1.e-6)
    err = F.smooth_l1_loss((y - d["y"]) / norm, torch.zeros_like(y))
    latent = F.mse_loss(goal, d["future_state"])
    penalty = F.mse_loss(goal, d["nominal"])
    return err + .05 * latent + .01 * penalty, dict(action=err, latent=latent, anchor=penalty)


class Hierarchy(nn.Module):
    """Transparent replacement for the policy's current latent goal only."""
    def __init__(self, actor, planner, adapter, mode):
        super().__init__()
        _require(mode in MODES, "unexpected high-level intervention")
        self.actor, self.planner, self.adapter, self.mode = actor, planner, adapter, mode
        self.name, self.absolute = actor.name, False
        self.last = {}

    @property
    def beta(self):
        return self.actor.beta

    @property
    def norm_std(self):
        return self.actor.norm_std

    @property
    def norm_mean(self):
        return self.actor.norm_mean

    def predict_packet(self, x):
        _require(set(x) == set(ds.INPUT), "invalid online input")
        ids = x["ids"]
        actions = torch.arange(9, device=ids.device).expand(len(ids), 2, 9)
        info = self.planner(x, actions, self.mode)
        score = info["score"]
        index = score.argmax(-1)
        if self.mode == "Forced":
            index = torch.zeros_like(index)
        z = self.actor.state(x)
        nominal = self.actor.target(z, x)
        bundle = _bundle(info, index)
        goal = self.adapter(z, nominal, bundle)
        if self.mode == "ZeroIntent":
            goal = z
        active = info["active"]
        outcome = info["outcome"]
        trace = dict(choice=index.masked_fill(~active, -1), active=active, score=score,
                     success=outcome[..., 0], risk=outcome[..., 1], cost=outcome[..., 2]*.4,
                     goal=goal, base_goal=nominal, z=z,
                     u=bundle[0], gk=bundle[1], gs=bundle[2])
        self.last = {k: v.detach() for k, v in trace.items()}
        return self.actor.predict_packet(x, goal=goal)


def _validate_actor(actor, ck):
    _require(actor.name in LOW and not actor.training and
             ck["actor_state"][actor.name] == _hash(actor), "executor differs from training")


def _restore(ck, mode, actor):
    _require(ck["version"] == VERSION and ck["seed"] in SEEDS and
             mode in MODES, "planner version, seed or mode mismatch")
    _validate_actor(actor, ck)
    key = mode if mode in FITS else "HJ"
    p = Planner(key)
    p.load_state_dict(ck["models"][key], strict=True)
    adapter = Adapter()
    adapter.load_state_dict(ck["models"][actor.name], strict=True)
    _require(_hash(p) == ck["records"][key]["after"] and
             _hash(adapter) == ck["records"][actor.name]["after"], "altered planner")
    return Hierarchy(actor, p.to(actor.beta.device), adapter.to(actor.beta.device), mode).eval().requires_grad_(False)


def load(path, mode, actor):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    return _restore(ck, mode, actor)


def _init(seed, mode, data, device):
    torch.manual_seed(seed + 127)
    if mode in FITS:
        model = Planner(mode).to(device)
        model.calibrate(data)
    else:
        model = Adapter().to(device)
    return model


def _draws(seed, n):
    return np.random.default_rng(seed + 127).integers(n, size=(STEPS, BATCH), dtype=np.int64)


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _optimize(seed, name, data, objective, device):
    start = time.perf_counter()
    model = _init(seed, name, data, device)
    initial = _hash(model)
    draw = _draws(seed, len(data["ids"]))
    batches = torch.as_tensor(draw, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.001)
    logs = []
    for i in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss, terms = objective(model, _take(data, batches[i]))
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if i in (0, STEPS//2-1, STEPS-1):
            logs.append(dict(step=i+1, grad=float(grad), loss=float(loss.detach()),
                             terms={k: float(v.detach()) for k, v in terms.items()}))
        opt.step()
    _sync(device)
    params = sum(p.numel() for p in model.parameters())
    record = dict(mode=name, updates=STEPS, n=len(data["ids"]), batch=BATCH, init=initial,
                  draw=hashlib.sha256(draw.tobytes()).hexdigest(), after=_hash(model),
                  parameters=params, logs=logs, seconds=time.perf_counter()-start)
    _require(record["after"] != initial and all(t["grad"] > 0 for t in logs), "dormant module")
    return model.eval().requires_grad_(False), record


def _copy_state(m):
    return {k: v.detach().cpu().clone() for k,v in m.state_dict().items()}


def fit(seed, device, path):
    """Write one exclusive CPU-loadable checkpoint. No screening or reselection."""
    path = Path(path)
    _require(seed in SEEDS and not path.exists(), "invalid seed or occupied checkpoint")
    start = time.perf_counter()
    data, _, split = _data()
    digest = {name: _digest(_path(seed, name)) for name in LOW}
    low = _named(seed, device)
    signatures = {name: _hash(m) for name, m in low.items()}
    d = {k: v.to(device) for k, v in data.items()}
    records, models = {}, {}
    # Only documented, within-assignment continuations carry outcome labels.
    bank = _take(d, d["valid"].any(-1).nonzero().flatten())
    for key in FITS:
        models[key], records[key] = _optimize(seed, key, bank,
                                             lambda m, b: m.objective(b), device)
    for key, actor in low.items():
        targets = _adapt_targets(d, actor, [models["H0"], models["HJ"]])
        models[key], records[key] = _optimize(
            seed, key, targets, lambda m, b: _adapt_objective(m, actor, b), device)
        _require(signatures[key] == _hash(actor), "executor changed during adapter learning")
    for group in (FITS, LOW):
        for field in ("init", "draw", "parameters", "n"):
            _require(len({records[k][field] for k in group}) == 1, "unmatched allocation")
    _require(sum(r["updates"] for r in records.values()) == UPDATES, "step accounting")
    ck = dict(version=VERSION, seed=seed, actors=digest, actor_state=signatures,
              split=split, records=records, models={k:_copy_state(v) for k,v in models.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        torch.save(ck, handle)
    return dict(seed=seed, sha=_digest(path), updates=UPDATES, seconds=time.perf_counter()-start,
                actors=digest, records=records, split=split)

def pilot(seed, require_actor=True):
    """CPU-only same-minibatch probes. Never optimize or read any held-out rollouts."""
    _require(seed in SEEDS, "unknown seed")
    data, dev, split = _data()
    ids = data["valid"].any(-1).nonzero().flatten()
    select = ids[_draws(seed, len(ids))[0]]
    d = _take(data, select)
    probes, models = {}, {}
    for name in FITS:
        p = _init(seed, name, _take(data, ids), "cpu")
        loss, terms = p.objective(d)
        loss.backward()
        probes[name] = dict(init=_hash(p), terms={k:float(v.detach()) for k,v in terms.items()})
        for field in ("f1", "f2", "read", "relation", "desired"):
            v = sum(float(w.grad.square().sum()) for w in getattr(p, field).parameters())
            _require(np.isfinite(v) and v > 0, "missing high-level gradient: " + field)
            probes[name][field] = v ** .5
        models[name] = p.eval().requires_grad_(False)
    _require(len({probes[g]["init"] for g in FITS}) == 1, "planner init mismatch")
    if require_actor:
        for name, actor in _named(seed, "cpu").items():
            eligible = data["teach"] & data["valid"].any(-1)
            ix = eligible.nonzero().flatten()[:BATCH]
            _require(len(ix) == BATCH, "missing successful examples")
            v = _take(data, ix)
            # Use a smaller set than training, while indexing future states in
            # the parent set. No root extension in the pilot.
            with torch.no_grad():
                x = _task(v)
                z = actor.state(x)
                nominal = actor.target(z, x)
                bundles = [_bundle(m(x, v["action"][..., None]),
                                   torch.zeros_like(v["action"])) for m in
                           (models["H0"], models["HJ"])]
                pre = dict(**x, z=z, y=v["y"], nominal=nominal,
                           future_state=actor.state(_task(_take(data, v["next_index"]))),
                           **{f"input{j}": torch.stack(t, 1)
                              for j, t in enumerate(zip(*bundles))})
            adapter = _init(seed, name, {}, "cpu")
            _, terms = _adapt_objective(adapter, actor, pre)
            terms["action"].backward()
            probes[name] = dict(init=_hash(adapter))
            for field in ("u", "short", "long", "network"):
                value = sum(float(p.grad.square().sum()) for p in getattr(adapter, field).parameters())
                _require(np.isfinite(value) and value > 0, "action loss does not train " + field)
                probes[name][field] = value ** .5
            _require(all(p.grad is None for p in actor.parameters()), "executor not frozen")
    return dict(seed=seed, probes=probes, split=split, train_queries=int(data["valid"].sum()),
                dev_queries=int(dev["valid"].sum()), successful_packets=int(data["teach"].sum()))


@torch.no_grad()
def _evaluate_planner(p, d):
    """Compare predictions for the *observed* action only. Never impute other outcomes."""
    out = p(_task(d), d["action"][..., None])
    valid = d["valid"]
    actual = d["truth"]
    outcome = out["outcome"][:, :, 0]
    predictions = out["predicted"][:, :, 0]
    rel = out["relation"][:, :, 0]
    expected = d["relations"]
    visual = (d["future"] - p.view_mean) / p.view_std
    here = (teacher(d["views"]) - p.view_mean) / p.view_std
    report = dict(n=int(valid.sum()), within_skill=int(d["within"].sum()),
                  successes=int((actual[..., 0] * valid).sum()),
                  closed_losses=int((actual[..., 1] * valid).sum()),
                  brier=float(_average((outcome[..., 0] - actual[..., 0]).square(), valid)),
                  risk_brier=float(_average((outcome[..., 1] - actual[..., 1]).square(), valid)),
                  cost_mae_mm=float(_average((outcome[..., 2] - actual[..., 2]).abs(), valid)*400))
    for j, horizon in enumerate(H):
        error = (rel[..., j, 3:6] - expected[..., j, 3:6]) * rel.new_tensor(ds.SCALE[:3])
        m = dict(rel_mm=float(_average(error.norm(dim=-1), valid)*1000))
        if p.mode != "H0":
            target = visual[:, None, j]
            m["mse"] = float(_average((predictions[..., j, :] - target).square().mean(-1), valid))
            m["copy"] = float(_average((here[:, None] - target).square().mean(-1), valid))
        report[f"h{horizon*5}"] = m
    return report


def _xyz(y):
    return y.reshape(-1, 5, 2, 7)[..., :3]


@torch.no_grad()
def _execution(ck, actor, d):
    predictions, decisions, goals = {}, {}, {}
    x = _task(d)
    active = x["ids"] > 0
    base, ref, _ = actor.predict_packet(x)
    true = d["y"]
    for mode in MODES:
        net = _restore(ck, mode, actor)
        y, reference, mu = net.predict_packet(x)
        torch.testing.assert_close(reference, ref, atol=1.e-6, rtol=0)
        torch.testing.assert_close(y, ref + mu.reshape_as(ref) * net.norm_std + net.norm_mean,
                                   rtol=0., atol=2.e-6)
        for a in (y, *net.last.values()):
            _require(a.isfinite().all(), "nonfinite planner output")
        choice = net.last["choice"]
        _require(((choice >= 0) == active).all() and (choice < 9).all(), "invalid decision")
        if mode in ("Copy", "NoAction", "Forced"):
            _require((choice[active] == 0).all(), "control failed to remove candidate information")
        if mode == "ZeroIntent":
            torch.testing.assert_close(net.last["goal"], net.last["z"])
        if mode == "Permute":
            torch.testing.assert_close(net.last["score"], score.roll(1, dims=2))
        if mode == "HJ":
            score = net.last["score"]
        predictions[mode] = y
        decisions[mode] = choice
        goals[mode] = net.last["goal"]
    report = {}
    for mode in MODES:
        y = predictions[mode]
        error = (_xyz(y) - _xyz(true)).norm(dim=-1) * 1000
        changed = (_xyz(y) - _xyz(predictions["HJ"])).norm(dim=-1) * 1000
        movement = (_xyz(y) - _xyz(base)).norm(dim=-1) * 1000
        n = int(active.sum())
        report[mode] = dict(n=n, packets=len(y),
            active_counts=torch.bincount(decisions[mode][active], minlength=9).tolist(),
            changed_choices=int(((decisions[mode] != decisions["HJ"]) & active).sum()),
            delta_goal_mse=float((goals[mode] - goals["HJ"]).square().mean()),
            delta_mm=float(changed.mean()), delta5_mm=float(changed[:, 4].mean()),
            from_default_mm=float(movement.mean()), from_default5_mm=float(movement[:, 4].mean()),
            mm=float(error.mean()), mm_by_root=error.reshape(-1, ds.PACKETS, 5, 2).mean((1,2,3)).tolist())
    return report


def verify(path):
    """Independent CPU reload and action-path evaluation. No trial scoring here."""
    path = Path(path)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    seed = ck["seed"]
    train, dev, split = _data()
    _require(ck["version"] == VERSION and ck["split"] == split, "mismatched split")
    _require(set(ck["records"]) == set(ck["models"]) == set(FITS + LOW), "missing checkpoint")
    rows = train["valid"].any(-1)
    counts = dict(train=int(rows.sum()), teach=int((train["teach"] & rows).sum()))
    metrics = {}
    for name in FITS + LOW:
        n = counts["train" if name in FITS else "teach"]
        record = ck["records"][name]
        ix = _draws(seed, n)
        _require(record["n"] == n and record["draw"] == hashlib.sha256(ix.tobytes()).hexdigest()
                 and record["updates"] == STEPS and record["batch"] == BATCH and
                 [v["step"] for v in record["logs"]] == [1, STEPS//2, STEPS],
                 "training trace does not match predeclared draws")
        if name in FITS:
            p = Planner(name)
            p.load_state_dict(ck["models"][name], strict=True)
            _require(record["after"] == _hash(p), "altered planner")
            metrics[name] = _evaluate_planner(p.eval(), dev)
    for group in (FITS, LOW):
        for field in ("init", "draw", "parameters", "n"):
            _require(len({ck["records"][k][field] for k in group}) == 1, "unmatched allocation")
    _require(ck["actors"] == {name: _digest(_path(seed, name)) for name in LOW}, "wrong actor file")
    actions = {g:_execution(ck, a, dev) for g, a in _named(seed, "cpu").items()}
    output = dict(seed=seed, sha=_digest(path), split=split, counts=counts, predictions=metrics,
                  actions=actions, updates=UPDATES)
    json.dumps(output, allow_nan=False)
    return output
