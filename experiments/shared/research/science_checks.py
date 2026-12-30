"""Policy gates shared by the checkout and the flat A10 installation.

Trusted experiment code produces the observations. These checks constrain what
can be concluded from them; a diagnostic without evidence is not a positive result.
"""
from collections import Counter
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path

BASELINE = "3163b0097e3597ce9ab654a51ee114321831294de976988ea56281e0ad71c4aa"
PANELS = {"pilot": 120, "main": 960, "clean": 40, "timing": 80}
INPUTS = {"robot", "prev", "views", "goals", "ids", "skills", "history", "time", "instruction",
          "observed_objects", "task", "mask", "domain", "budget", "predicted_goal"}
PHASES = ("unit", "pilot", "fit", "evaluate", "verify")
FAMILY = {"BC": (0, 0, 0), "I00": (0, 0, 0), "Fwd": (1, 1, 0), "Inv": (0, 0, 1),
          "Split": (1, 1, 1), "Blind": (1, 0, 1)}
HIERARCHY = {"A": ("H0", "BC"), "B": ("HJ", "BC"), "C": ("H0", "INTACT"), "D": ("HJ", "INTACT")}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _pairs(items):
    d = dict(items)
    require(len(d) == len(items), "duplicate JSON key")
    return d


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"), object_pairs_hook=_pairs)


def _signed(value):
    # Preserve array order and numeric types (Python's True == 1 is unsafe here).
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def digest(p):
    with Path(p).open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    h = sha256()
    for chunk in iter(lambda: stream.read(1048576), b""):
        h.update(chunk)
    return h.hexdigest()


def fingerprint(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def unique(a):
    return (isinstance(a, list) and bool(a) and
            all(type(k) is int or isinstance(k, str) and k.strip() for k in a)
            and len(set(map(str, a))) == len(a))


def preflight(plan, root):
    s = plan.get("research")
    if s is None:
        return {"mode": "engineering"}
    kind = s["kind"]
    for key in ("objective", "history", "hypothesis", "criterion", "next"):
        require(isinstance(s.get(key), str) and s[key].strip(), "empty research field " + key)
    if kind == "audit055":
        require(s["protocol"] == BASELINE and digest(Path(root)/"logs/v055g_screen.json") == BASELINE,
                "wrong frozen Isaac plan")
        require(plan["budget"].get("gpu", 0) == 0, "CPU audit only")
        return {"mode": kind}
    require(kind == "trial" and s["domain"] in ("isaac", "offline", "mujoco", "fixture"),
            "no live robotics or unknown study")
    for name in ("train", "dev", "blind", "layouts", "seeds", "groups", "tasks", "inputs"):
        require(unique(s[name]), "invalid IDs or duplicates in " + name)
    parts = [set(map(str, s[k])) for k in ("train", "dev", "blind", "layouts")]
    require(not any(a & b for a,b in itertools.combinations(parts, 2)), "root split overlap")
    require(len(parts[-1]) >= 2 and all(type(i) is int and i >= 0 for i in s["layouts"]+s["seeds"]),
            "invalid paired units")
    require(set(s["inputs"]) <= INPUTS, "unknown, future or privileged policy input")
    require(s["normalization"] == "train_only" and s["blind_access"] is False, "locked blind split")
    if "real_blocks" in s:
        p = Path(root)/"artifacts/v01/split.json"
        require("artifacts/v01/split.json" in plan["inputs"] and digest(p)==s["split_sha256"]=="edeb4fd0b152b7103dc3b5dc5165968192c5953f9da138545db31b71832776e3", "v01 split changed")
        data = load(p)["partitions"]
        for key, count in zip(("train", "val", "test"), (361,45,45)):
            ids=s["real_blocks"][key]
            require(unique(ids) and len(ids)==count and all(type(i) is int for i in ids)
                    and set(data[key]) == set(ids), "v01 "+key)
    require(unique(s["primary"]), "primary family")
    require(s["alpha"] == 0.05 and s["score"] and type(s["packets"]) is int and s["packets"]>0,
            "scoring rule")
    require(type(s["autonomous"]) is bool, "missing control mode")
    require(set(s["models"]) == set(s["groups"]), "group definitions")
    for key in s["primary"]:
        a,b = key.split("-")
        require(a!=b and {a,b} <= set(s["groups"]), "unknown paired comparison")
    for name, spec in s["models"].items():
        require(unique(spec["online"]) and unique(spec["trainable"]) and
                (spec["aux_only"] == [] or unique(spec["aux_only"])), "invalid module set")
        require(isinstance(spec["losses"], list) and
                all(type(x) is int and x in (0, 1) for x in spec["losses"]), "invalid loss mask")
        require(not set(spec["aux_only"]) & set(spec["online"]), "auxiliary used online")
        require(set(spec["online"]) and set(spec["trainable"]) and
                set(spec["aux_only"]) <= set(spec["trainable"]), "module inventory")
        if name in FAMILY:
            require(tuple(spec["losses"])==FAMILY[name] and spec["actor"]==("BC" if name=="BC" else "INTACT"),
                    "ablation mismatch "+name)
        if name in HIERARCHY:
            require((spec["planner"],spec["actor"])==HIERARCHY[name], "planner/actor mismatch")
    for module, pair in s["ablations"].items():
        require(unique(pair) and len(pair)==2 and set(pair)<=set(s["groups"]), "ablation pair")
        a,b = (s["models"][g] for g in pair)
        require(module in a["trainable"] and module not in b["trainable"], "no isolated ablation " + module)
        require(all(set(a[k]) - {module} == set(b[k]) for k in ("trainable","online","aux_only"))
                and (a["planner"] == b["planner"] or a["actor"] == b["actor"]),
                "confounded ablation " + module)
    require(set(s["new_modules"]) == set(s["ablations"]), "missing new module ablation")
    require(all(s[k] for k in ("permissions", "clock", "action_origin", "safety", "sample_unit")),
            "declare control authority and reference dependencies")
    require(s["sample_unit"]=="layout" and type(s["steps"]) is int and s["steps"]>0,
            "training budget or sample unit")
    graph = {t["id"]:t for t in plan["tasks"]}
    def parents(node, seen):
        for dep in graph[node]["needs"]:
            if dep not in seen:
                seen.add(dep)
                parents(dep, seen)
        return seen
    phases = s["stages"]
    require(set(phases)==set(PHASES) and len(set(phases.values()))==len(PHASES)
            and set(phases.values())<=set(graph), "invalid research stages")
    for prev, cur in zip(PHASES, PHASES[1:]):
        require(phases[prev] in parents(phases[cur], set()), "unprotected stage "+cur)
    require("observations.json" in graph[phases["verify"]]["outputs"], "verifier must emit observations")
    require("evaluate.json" in graph[phases["evaluate"]]["outputs"], "missing scoring shards")
    require("fit.json" in graph[phases["fit"]]["outputs"], "missing training shards")
    return {"mode": kind, "roots": len(parts[-1])}


def packet_counts(p, s):
    require(finite(p["decision"]) and finite(p["observation_max"]) and
            p["observation_max"] <= p["decision"] and unique(p["inputs"]) and
            set(p["inputs"]) == set(s["inputs"]),
            "policy clock or input differs")
    stages = ("raw", "decoded", "rule", "safe", "sent", "feedback")
    fields = set(stages) | {"observation_max", "decision", "inputs", "override_reason"}
    require(set(p)-fields == set(s["inputs"]), "unrecorded or unapproved policy input")
    arrays = [p[k] for k in stages]
    for x in arrays:
        require(isinstance(x,list) and len(x)==5 and all(isinstance(r,list) and len(r)==14 and
                all(map(finite,r)) for r in x), "invalid dual-arm packet")
    require(arrays[3]==arrays[4], "command mismatch after projection")
    rule, safety = [sum(abs(u-v)>1.e-6 for ra,rb in zip(a,b) for u,v in zip(ra,rb))
                    for a,b in zip(arrays[1:3],arrays[2:4])]
    require(not rule or (isinstance(p.get("override_reason"),str) and p["override_reason"].strip()),
            "unexplained rule")
    require(not s["autonomous"] or not rule, "rule override in autonomous arm")
    return rule,safety


def compare(rows, s):
    """One outcome per root x training seed, stratified by task; one Holm family."""
    import numpy as np
    from stats68 import _holm, _exact_p
    from pairs65 import RNG_SEED, BOOTSTRAPS, _summary
    seeds = sorted(s["layouts"])
    n = len(seeds)
    boot = np.random.default_rng(RNG_SEED).integers(n, size=(BOOTSTRAPS,n))
    tests, totals, extra = {}, {}, {}
    for task in s["tasks"]:
        raw = {g:np.array([[int(rows[task,g,i,t]) for t in s["seeds"]] for i in seeds])
               for g in s["groups"]}
        totals[task] = {g:int(a.sum()) for g,a in raw.items()}
        for pair in s["primary"]:
            a,b = pair.split("-")
            d = raw[a]-raw[b]
            tests[task+"/"+pair] = dict(_summary(d.mean(1),seeds,boot), p=_exact_p(d.sum(1)),
                                      gained=int((d>0).sum()), lost=int((d<0).sum()))
        if set(HIERARCHY)<=set(raw):
            extra[task] = _summary((raw["D"]-raw["B"]-raw["C"]+raw["A"]).mean(1),seeds,boot)
    _holm(tests)
    return {"counts":totals, "tests":tests, "interaction":extra, "independent_layouts":n}


def validate_trial(s, bundle):
    """Require factual evidence separately from proposed analyses."""
    groups, seeds = s["groups"], s["seeds"]
    expected = set(itertools.product(s["tasks"],groups,s["layouts"],seeds))
    runs = set(itertools.product(groups,seeds))
    matched, fitted, offline = {}, {}, {}
    for f in bundle["fits"]:
        g,t = f["group"], f["seed"]
        m = s["models"][g]
        require(type(t) is int and (g,t) in runs, "unexpected or duplicate fit")
        runs.remove((g,t))
        key = tuple(f[k] for k in ("shared_init","draw","data","normalization_sha256"))
        require(all(map(fingerprint,key)) and matched.setdefault(t,key)==key, "unmatched baseline")
        require(type(f["steps"]) is int and f["steps"]==s["steps"] and
                _signed(f["losses"])==_signed(m["losses"]), "loss or step mismatch")
        require(set(f["gradients"])==set(m["trainable"]) and
                all(finite(u) and u>0 for u in f["gradients"].values()), "missing gradient path")
        require(fingerprint(f["weight"]) and f["weight"] not in fitted.values(), "missing or reused fitted weight")
        require(("parameters" in f) != ("weight_file" in f), "specify one weight source")
        if "parameters" in f:
            require(isinstance(f["parameters"],(dict,list)) and f["parameters"] and
                    _signed(f["parameters"])==f["weight"], "weight fingerprint mismatch")
        fitted[g,t] = f["weight"]
        require(finite(f["offline_error"]) and f["offline_error"]>=0, "missing offline comparator")
        offline[f"{g}/{t}"] = f["offline_error"]
    require(not runs, "incomplete fits")
    rows, initial, counts, drops = {}, {}, Counter(), {}
    for e in bundle["episodes"]:
        key = task,g,i,t = tuple(e[k] for k in ("task","group","layout","seed"))
        require(type(i) is int and type(t) is int and key in expected and key not in rows,
                "foreign or duplicate episode")
        require(type(e["success"]) is bool, "invalid scientific result")
        require(fitted[g,t]==e["weight"], "wrong deployed weight")
        require(fingerprint(e["start"]) and initial.setdefault((task,i),e["start"])==e["start"], "unequal start")
        for k in ("score","permissions","clock","action_origin","safety"):
            require(_signed(e[k])==_signed(s[k]), "changed control or score "+k)
        require(set(e["active"])==set(s["models"][g]["online"]) and
                all(finite(x) and x>0 for x in e["active"].values()), "online module bypass")
        require(isinstance(e["packets"],list) and len(e["packets"])==s["packets"], "packet coverage")
        last = None
        for p in e["packets"]:
            r,a = packet_counts(p,s)
            require(last is None or p["decision"] > last, "duplicate or out-of-order decision")
            last = p["decision"]
            counts.update(packets=1, rule=r, safety=a)
        if not e["success"]:
            require(isinstance(e.get("reason"),str) and e["reason"].strip(), "classify negative outcomes")
            counts["failed"]+=1
        rows[key]=e["success"]
    require(set(rows)==expected, "missing episodes")
    results = compare(rows,s)
    for task,ref in s["retention"].items():
        require(task in results["counts"] and set(ref)==set(groups), "old task coverage")
        for g,n in ref.items():
            require(finite(n) and 0<=n<=1, "invalid prior success rate")
            drops[task+"/"+g] = results["counts"][task][g]/(len(s["layouts"])*len(seeds))-n
    results.update(protocol=s["score"], mode=s["domain"], offline=offline, execution=dict(counts),
                   transfer=drops or "not measured", clock=s["clock"], reference=s["action_origin"])
    return results


def accept(plan, root, outputs):
    info = preflight(plan, root)
    s = plan.get("research")
    if not s:
        return info
    if s["kind"]=="audit055":
        d=load(Path(outputs["audit"])/"isaac.json")
        require(d["status"]=="PASS" and d["protocol_sha256"]==BASELINE,"Isaac evidence rejected")
        require({k:r["episodes"] for k,r in d["execution"].items()}==PANELS,"incomplete audit")
        return dict(info,episodes=PANELS)
    # The verifier cannot replace, filter or reorder the upstream trial records.
    names = {"fit":"fit.json", "evaluate":"evaluate.json", "verify":"observations.json"}
    files = {stage:Path(outputs[s["stages"][stage]])/name for stage,name in names.items()}
    require(all(p.is_file() and not p.is_symlink() for p in files.values()), "missing trial evidence")
    evidence = {stage:digest(p) for stage,p in files.items()}
    docs = {stage:load(p) for stage,p in files.items()}
    for stage,doc in docs.items():
        require(doc.get("stage")==stage and doc.get("domain")==s["domain"], "wrong evidence source "+stage)
    for stage,key in (("fit","fits"), ("evaluate","episodes")):
        require(_signed(docs[stage][key]) == _signed(docs["verify"][key]), "verifier changed "+key)
    fit = next(t for t in plan["tasks"] if t["id"]==s["stages"]["fit"])
    directory = files["fit"].parent.resolve()
    for f in docs["fit"]["fits"]:
        if "weight_file" in f:
            name = f["weight_file"]
            require(isinstance(name,str) and name in fit["outputs"] and name!="fit.json",
                    "unregistered weight file")
            p = directory/name
            require(not p.is_symlink() and p.resolve().is_relative_to(directory) and
                    p.is_file() and p.stat().st_size and digest(p)==f["weight"],
                    "wrong fitted weight file")
    result = validate_trial(s, docs["verify"])
    require(evidence=={stage:digest(p) for stage,p in files.items()}, "evidence changed during review")
    return dict(result, evidence=evidence)
