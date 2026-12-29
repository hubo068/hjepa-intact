"""V0.5.4 shadow observer on frozen sensor features. CPU model only.

The only inference input is a causal list of 29-channel verifier55 frames.
No actor, action ID, seed, intervention, outcomes or simulator state.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import verifier55 as old


ROOT = Path("weights/v054_vobs")
OUT = Path("runs/v054_vobs")
SEEDS = (5701, 5702, 5703)
GROUPS = ("Single", "Pool5", "Causal5", "Events")
NAMES = ("Old", "Refit", *GROUPS, "Vobs")
CLASSES = ("held", "miss", "descent", "slip")
EPOCHS = 160
LOW_MM = 35.
SPECIAL_WEIGHT = .8
torch.set_num_threads(1)


def sequence(frames):
    a = np.asarray(frames, np.float32)
    if a.ndim != 2 or a.shape[1] != 29 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Expected observed verifier55 frames")
    return a


def events(prefix):
    """Closed-jaw and co-motion evidence strictly before the five-frame window."""
    # Compute relative movement only. Never expose absolute XY to the head.
    low = prefix[:, 1] < 3.2
    run = np.flatnonzero(~low)
    segment = prefix[int(run[-1] + 1) if len(run) else 0:]
    if not len(segment):
        return np.zeros(16, dtype=np.float32)
    z, jaw, pad = segment[:, 0], segment[:, 1], segment[:, 22]
    raised = z >= 20
    near = (pad > .1) & (segment[:, 14] < 25)
    together = raised & near
    lost = (np.maximum.accumulate(together) & ~near).any()
    distance = np.linalg.norm(np.diff(segment[:, 27:29], axis=0), axis=1)
    return np.array([1., z.max() - z.min(), z.max() - z[-1], jaw.min(),
                     jaw[-1] - jaw.min(), pad.max(), pad[-1], pad.max() - pad[-1],
                     segment[:, 14].min(), segment[:, 14].max(), raised.any(),
                     together.any(), lost, distance.sum(), distance[together[1:]].sum(),
                     np.max(segment[:, 21])], np.float32)


def features(frames, group):
    """Same capacity. Single repeats its input, Pool5 removes time order."""
    a = sequence(frames)
    if group not in GROUPS:
        raise ValueError(group)
    if group == "Single":
        x = np.repeat(a[-1:, :27], 5, axis=0)
    else:
        if len(a) < 5:
            raise ValueError("Five observations required")
        x = a[-5:, :27]
        if group == "Pool5":
            x = np.repeat(x.mean(0, keepdims=True), 5, axis=0)
    memory = events(a[:-5]) if group == "Events" and len(a) > 5 else np.zeros(16, np.float32)
    return x, memory


def low_features(frames):
    """Complement measured hand height with hand/target image alignment."""
    a = sequence(frames)[-5:]
    f = a[-1]
    return np.array([f[0], f[17], f[18], f[20], f[21], f[22], f[26],
                     a[:, 21].mean(), a[:, 20].mean(), a[:, 22].min(),
                     a[:, 26].max(), a[:, 0].min()], np.float32)


class Observer(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame = nn.Sequential(nn.Linear(27, 24), nn.LayerNorm(24), nn.GELU())
        self.history = nn.GRU(24, 16, batch_first=True)
        self.head = nn.Sequential(nn.Linear(24 + 16 + 16, 20), nn.GELU(),
                                  nn.Dropout(.12), nn.Linear(20, 5))
        self.skip = nn.Linear(27, 5)

    def forward(self, x, memory):
        phi = self.frame(x)
        _, hidden = self.history(phi)
        z = torch.cat([phi[:, -1], hidden[0], memory], 1)
        return self.head(z) + self.skip(x[:, -1])


def vectors(series, group, stats=None):
    x, mem = [np.stack(v) for v in zip(*(features(seq, group) for seq in series))]
    if stats is None:
        stats = []
        for a in (x.reshape(-1, 27), mem):
            stats += [a.mean(0).tolist(), np.maximum(a.std(0), .005).tolist()]
    a, b, c, d = (np.asarray(t, np.float32) for t in stats)
    return (torch.tensor(np.clip((x - a) / b, -4., 4.)),
            torch.tensor(np.clip((mem - c) / d, -4., 4.))), stats


def fit_group(series, ok, truth, group):
    x, stats = vectors(series, group)
    target = torch.tensor(ok, dtype=torch.float32)
    cls = torch.tensor(truth, dtype=torch.long)
    weights = torch.bincount(cls, minlength=4).float().clamp_min(1).rsqrt()
    checkpoints = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Observer()
        opt = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.0002)
        loss_history = []
        for epoch in range(EPOCHS):
            pred = model(*x)
            valid = F.binary_cross_entropy_with_logits(pred[:, 0], target)
            state = F.cross_entropy(pred[:, 1:], cls, weight=weights)
            loss = valid + .5 * state
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            sched.step()
            if epoch in (0, 39, 79, 119, 159):
                loss_history.append((epoch + 1, float(valid.detach()), float(state.detach())))
        checkpoints.append(dict(seed=seed, trace=loss_history, weights=model.state_dict()))
    return dict(group=group, stats=stats, checkpoints=checkpoints)


def fit_low(series, ok):
    from sklearn.ensemble import ExtraTreesClassifier
    x = np.stack([low_features(f) for f in series])
    keep = x[:, 0] <= LOW_MM
    rf = ExtraTreesClassifier(n_estimators=256, max_features=.7, min_samples_leaf=2,
                              random_state=5710, n_jobs=1)
    rf.fit(x[keep], ok[keep].astype(int))
    assert rf.classes_.tolist() == [0, 1]
    forest = []
    for tree in rf.estimators_:
        t = tree.tree_
        nodes = []
        for i, feat in enumerate(t.feature):
            if feat < 0:
                counts = t.value[i, 0]
                nodes.append([-1, float(counts[1] / counts.sum())])
            else:
                nodes.append([int(feat), float(t.threshold[i]),
                              int(t.children_left[i]), int(t.children_right[i])])
        forest.append(nodes)
    expected = rf.predict_proba(x)[:, 1]
    np.testing.assert_allclose([specialist(forest, v) for v in x], expected)
    return dict(trees=forest, n=int(keep.sum()), positive=int(ok[keep].sum()))


def specialist(trees, x):
    p = 0.
    for tree in trees:
        node = tree[0]
        while node[0] >= 0:
            k, t, left, right = node
            node = tree[left if float(x[k]) <= t else right]
        p += node[1]
    return p / len(trees)


def load(path):
    return json.loads(path.read_text())


class Frozen:
    def __init__(self, path=ROOT):
        self.forests = dict(Old=load(Path("weights/v53b/adapted.json")),
                            Refit=load(path / "refit.json"))
        self.low = load(path / "low.json")
        self.models = {}
        self.stats = {}
        for group in GROUPS:
            ck = torch.load(path / f"{group}.pt", weights_only=True, map_location="cpu")
            assert group == ck["group"]
            self.stats[group] = ck["stats"]
            self.models[group] = []
            for rec in ck["checkpoints"]:
                net = Observer()
                net.load_state_dict(rec["weights"], strict=True)
                self.models[group].append(net.eval().requires_grad_(False))

    @torch.inference_mode()
    def raw(self, frames, group):
        if group in self.forests:
            p = old.probabilities(self.forests[group], old.features(frames))[0]
            return float(p[0]), p
        key = "Events" if group == "Vobs" else group
        x, _ = vectors([frames], key, self.stats[key])
        z = torch.cat([m(*x) for m in self.models[key]])
        p = float(z[:, 0].sigmoid().mean())
        status = z[:, 1:].softmax(1).mean(0).numpy()
        if group == "Vobs" and frames[-1][0] <= LOW_MM:
            review = specialist(self.low["trees"], low_features(frames))
            p = (1. - SPECIAL_WEIGHT) * p + SPECIAL_WEIGHT * review
        return p, status


def calibrate(raw_p, temperature):
    p = np.clip(raw_p, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-np.log(p / (1 - p)) / temperature))


def predict(frozen, frames, group, cal):
    """The release/hold decision, abstention option, and diagnostic state."""
    p, probs = frozen.raw(frames, group)
    kind = CLASSES[int(probs.argmax())]
    hold = kind == "held" if group in ("Old", "Refit") else p >= .5
    q = float(calibrate(p, cal["temp"]))
    confidence = q if hold else 1. - q
    return dict(hold=hold, state=kind, p=q, confidence=confidence,
                unknown=confidence < cal["cut"], status=probs.tolist())
