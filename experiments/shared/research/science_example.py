"""CPU-only fixture for the daily science entry, not a robot or a benchmark.

python -B -m experiments science_example.py --id fixture71 --out tmp/fixture71.json
Add --flat for a plan destined for the A10 src layout. Each phase is one
foreground task. No network, data directory, GPU or training framework is used.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re

from science_checks import PHASES, digest, load, require

FLAT = Path(__file__).resolve().parent.name == "src"
GROUPS = {"Linear": ["slope"], "Affine": ["slope", "bias"]}
TRAIN = {1: -2., 2: -1., 3: 1., 4: 2.}
DEV = {5: .75}
ROOTS = {101: .4, 102: 2.2}
SEED = 17
STEPS = 24
LIMIT = .75
THRESHOLD = .08
TASK = "fixture_tracking"


def plan(run_id, flat=FLAT):
    """Generate an explicit research contract with a single-module ablation."""
    require(re.fullmatch(r"[a-z][a-z0-9_]{2,60}", run_id), "invalid id")
    folder = "src" if flat else "experiments/shared/research"
    sources = [f"{folder}/science_entry.py", f"{folder}/science_example.py"]
    sources += [f"{'src' if flat else 'experiments/v0.5.5/'+d}/{n}.py" for d, n in
                (("02_closed_loop", "pairs65"), ("02_closed_loop", "panel66"), ("03_dynamics", "stats68"))]
    models = {g: dict(trainable=modules, online=modules, aux_only=[], losses=[0, 0, 0],
                      actor=g, planner="none") for g, modules in GROUPS.items()}
    s = dict(kind="trial", domain="fixture", tasks=[TASK], groups=list(models), models=models,
             objective="CPU fixture for workflow acceptance only", history="Analytic tracking toy",
             hypothesis="Adding a bias may reduce terminal tracking error",
             criterion="Keep every paired outcome, including negative results",
             next="Inspect causal packet and metric checks before using a separate research plan",
             train=list(TRAIN), dev=list(DEV), blind=[6], layouts=list(ROOTS), seeds=[SEED],
             inputs=["robot"], normalization="train_only", blind_access=False, steps=STEPS,
             primary=["Affine-Linear"], alpha=.05, sample_unit="layout", retention={},
             score=f"fixture mean terminal absolute error <= {THRESHOLD}", packets=1,
             permissions="all 70 synthetic channels", clock="single decision", autonomous=True,
             action_origin="direct", safety=f"clip at +/-{LIMIT}", new_modules=["bias"],
             ablations={"bias": ["Affine", "Linear"]}, stages={k: k for k in PHASES})
    tasks = [dict(id=k, needs=list(PHASES[:i]), script=sources[1], args=[k], cost={"cpu": 1},
                  outputs=["observations.json" if k == "verify" else k+".json"],
                  attempts=2, derived=k == "verify") for i, k in enumerate(PHASES)]
    return dict(run_id=run_id, budget={"cpu": 6}, inputs=sources, research=s, tasks=tasks)


def fingerprint(x):
    return sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def target(x):
    return .3*x+.2


def predict(weights, x):
    return weights["slope"]*x + weights.get("bias", 0.)


def train(g, steps):
    data = [(x, target(x)) for x in TRAIN.values()]
    scale = max(abs(x) for x, _ in data)
    rng = random.Random(SEED)
    initial = rng.uniform(-.1, .1)
    w = {k: initial if k == "slope" else 0. for k in GROUPS[g]}
    gradients = dict.fromkeys(w, 0.)
    order = []
    for _ in range(steps):
        batch = rng.sample(data, len(data))
        order.append(batch)
        # Full-batch analytic gradient of mean squared error.
        errors = [(x/scale, predict(w, x/scale)-y) for x, y in batch]
        for k in w:
            grad = 2*sum(e*(x if k == "slope" else 1.) for x, e in errors)/len(errors)
            gradients[k] += abs(grad)
            w[k] -= .2*grad
    err = sum(abs(predict(w, x/scale)-target(x)) for x in DEV.values())/len(DEV)
    return dict(group=g, seed=SEED, shared_init=fingerprint(initial), draw=fingerprint(order),
                data=fingerprint(data), normalization_sha256=fingerprint(scale), scale=scale,
                steps=steps, losses=[0, 0, 0], gradients=gradients, parameters=w,
                weight=fingerprint(w), offline_error=err)


def initial(layout):
    return [ROOTS[layout] + i/100. for i in range(14)]


def episode(f, layout, s):
    x = initial(layout)
    w = f["parameters"]
    require(fingerprint(w) == f["weight"], "changed fixture weights")

    def command(params):
        y = [predict(params, v/f["scale"]) for v in x]
        return [[a*t/5 for a in y] for t in range(1, 6)]

    raw = command(w)
    active = {}
    for k in w:
        muted = command(dict(w, **{k: 0.}))
        active[k] = max(abs(a-b) for a, b in zip(raw[-1], muted[-1]))
    sent = [[min(LIMIT, max(-LIMIT, a)) for a in r] for r in raw]
    # Synthetic plant with lag. The target function is only used for scoring.
    state = x
    feedback = []
    for row in sent:
        state = [.2*u+.8*v for u,v in zip(state, row)]
        feedback.append(state)
    error = sum(abs(u-target(v)) for u,v in zip(state, x))/len(x)
    p = dict(observation_max=0, decision=0, inputs=["robot"], robot=x,
             raw=raw, decoded=raw, rule=raw, safe=sent, sent=sent, feedback=feedback)
    return dict(task=TASK, group=f["group"], layout=layout, seed=f["seed"], weight=f["weight"],
                start=fingerprint(x), success=error <= THRESHOLD, reason="tracking_error" if error > THRESHOLD else "",
                active=active, packets=[p], error=error,
                **{k: s[k] for k in ("permissions", "safety", "score", "action_origin", "clock")})


def verify(fits, episodes):
    """Independently check the linear update and closed-form lagged plant."""
    for f in fits:
        k = f["group"]
        require(f == train(k, STEPS), "fixture training evidence changed")
        # On these symmetric inputs E[(x/2)^2] = 5/8. The bias decouples.
        expected = .6 + (random.Random(SEED).uniform(-.1, .1)-.6)*(.75**STEPS)
        require(math.isclose(f["parameters"]["slope"], expected), "slope recurrence")
        if "bias" in f["parameters"]:
            require(math.isclose(f["parameters"]["bias"], .2*(1-.6**STEPS)), "bias recurrence")
    for e in episodes:
        f = next(v for v in fits if v["group"] == e["group"])
        p = e["packets"][0]
        x = initial(e["layout"])
        require(p["robot"] == x and e["start"] == fingerprint(x), "changed observation")
        for i, v in enumerate(x):
            y = f["parameters"]["slope"]*v/2 + f["parameters"].get("bias", 0.)
            expected = [y*t/5 for t in range(1, 6)]
            for name in ("raw", "decoded", "rule"):
                require([r[i] for r in p[name]] == expected, "unexpected action")
            sent = [max(-LIMIT, min(a, LIMIT)) for a in expected]
            require([r[i] for r in p["sent"]] == sent, "unexpected projection")
            for t, row in enumerate(p["feedback"], 1):
                pos = v*.2**t + sum(.8*a*.2**(t-j-1) for j,a in enumerate(sent[:t]))
                require(math.isclose(row[i], pos, abs_tol=1e-12), "fixture state drift")
        error = math.fsum(abs(v-.3*u-.2) for u,v in zip(x,p["feedback"][-1]))/14
        require(math.isclose(e["error"], error) and e["success"] == (error <= THRESHOLD), "wrong score")


def execute(stage):
    out = Path(os.environ["HJ_TASK_DIR"])
    deps = {k: Path(p) for k, p in json.loads(os.environ["HJ_NEEDS"]).items()}
    d = plan(os.environ["HJ_RUN_ID"])
    path = out.parents[3]/"plan.json"
    require(digest(path) == os.environ["HJ_PLAN_SHA256"] and load(path)["plan"] == d,
            "fixture must run with its own frozen contract")
    require(stage == os.environ["HJ_TASK_ID"], "wrong phase")
    s = d["research"]
    result = {"domain": "fixture", "stage": stage}
    if stage == "unit":
        require(max(TRAIN.values()) == 2 and sum(TRAIN.values()) == 0, "normalization")
        require(predict({"slope": .5, "bias": .125}, 2.) == 1.125, "affine")
        require(predict({"slope": .5}, 2.) == 1., "linear")
        result["tests"] = ["normalization", "affine", "linear"]
    elif stage == "pilot":
        require(len(load(deps["unit"]/"unit.json")["tests"]) == 3, "missing tests")
        fitted = train("Linear", 1)
        require(math.isfinite(fitted["offline_error"]) and fitted["gradients"]["slope"] > 0, "pilot")
        result["one_step"] = fitted
    elif stage == "fit":
        require(load(deps["pilot"]/"pilot.json")["one_step"] == train("Linear", 1), "pilot changed")
        result["fits"] = [train(g, STEPS) for g in GROUPS]
    else:
        fits = load(deps["fit"]/"fit.json")["fits"]
        if stage == "evaluate":
            result["episodes"] = [episode(f, i, s) for i in ROOTS for f in fits]
        else:
            rows = load(deps["evaluate"]/"evaluate.json")["episodes"]
            verify(fits, rows)
            result.update(fits=fits, episodes=rows)
    name = "observations.json" if stage == "verify" else stage+".json"
    with (out/name).open("x", encoding="utf8") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)


def main():
    if os.environ.get("HJ_TASK_ID"):
        import sys
        execute(sys.argv[1])
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--flat", action="store_true", default=FLAT)
    a = parser.parse_args()
    data = plan(a.id, a.flat)
    dest = a.out.resolve()
    require(dest.is_relative_to(Path.cwd().resolve()/"tmp") and dest.suffix == ".json", "use tmp/*.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf8") as out:
        json.dump(data, out, indent=2)


if __name__ == "__main__":
    main()
