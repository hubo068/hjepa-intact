"""Local independent reconciliation for the eight V055i daily-entry contracts."""
from datetime import datetime
from pathlib import Path
from itertools import product
import json
import os
import random
import sys
import time
from zipfile import ZipFile
from science_delivery import digest, load, info_for_gate, save, raster
from stats76 import analyze76, switch76, render76, PAIR_SIZE, SEED_SIZE, GROUPS, TRAINING, CONTRASTS

ROOT = Path.cwd()
BASE = ROOT / "results/v055i"
RUNS = BASE / "runs"
DOC = ROOT / "reports/v0.5.5"
REPORT = DOC / "V055_feedback.md"
ALL = "pilot transfer risk switch retry more screen score".split()


def verify(d, branch, items):
    name = "v055i_"+branch
    work = RUNS / "research" / name
    with ZipFile(BASE/(name+".zip")) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert sorted(archive.namelist()) == sorted(list(manifest)+["manifest.json"])
        for key, h in manifest.items():
            assert (BASE/key).resolve().is_relative_to(BASE.resolve())
            assert digest(BASE/key) == h
    p = work / "plan.json"
    frozen = load(p)
    plan = frozen["plan"]
    c = plan["campaign"]
    state = load(work / "state.json")
    version = digest(p)
    assert c["blind_access"] is False and plan["run_id"] == name == state["run_id"]
    assert state["status"] == "done" and version == state["plan_sha256"]
    assert digest(work/"events.json") == state["events_sha256"]
    assert not any(state["remaining"].values())
    assert len(state["attempts"]) == len(plan["tasks"]) == len(state["accepted"])
    out = {}
    for node in plan["tasks"]:
        k = node["id"]
        ref = state["accepted"][k]
        file = work / ref["path"] / "out/result.json"
        assert file.resolve().is_relative_to(work.resolve()) and digest(file) == ref["hashes"]["result.json"]
        r = load(file)
        assert r["stage"] == k and r["plan"] == version
        out[k] = r["result"]
    def rel(file):
        return os.path.relpath(file, d)
    config = d / (branch+"_ops.json")
    save(config, dict(progress=dict(events=rel(work/"events.json"), run_id=name,
         expected_version=version, expected_total=len(out), max_age_s=86400, max_idle_s=1800, require_done=True)))
    items.append((branch+"_run", "ops", config))
    folder = RUNS / name
    result = out["verify"]
    if branch=="transfer":
        assert result["jobs"]==36 and result["comparisons"]==8 and result["weight_replay"]
    if branch in ("transfer","more","risk"):
        assert digest(BASE/result["summary"]) == result["sha256"]
    elif branch == "switch":
        assert digest(folder/"causal.json") == result["origin"]
        assert digest(RUNS/"v055i_signal/summary77.json") == result["signal"]
    elif branch == "retry":
        assert digest(folder/"summary.json") == result["sha"]
    elif branch == "score":
        assert digest(RUNS/"v055i_alarm/summary_fresh.json") == result["summary"]
    else:
        verify_panel(d, branch, folder, c, out, rel(p), version, items)
    return version, load(work/"events.json")[-1]["at"]


def verify_summary(folder,ev):
    """File keys for the inputs are literal. Score keys are logical names."""
    assert set(ev["scores"])=={"main","profiles","rows","switch"}
    for f,h in ev["inputs"].items():
        assert digest(folder/f) == h
    for f,h in ev["scores"].items():
        assert digest(folder/(f+".json")) == h


def scoring_order(schedule):
    return sorted(schedule, key=lambda j:(j["key"],j["panel"],j["policy"]))


def verify_panel(d, branch, folder, c, out, source, version, items):
    pilot = branch == "pilot"
    name = folder.name
    fresh = random.Random(720512).sample(range(88000000, 95000000), 50)
    if pilot:
        groups, seeds, layouts = ["Prior50","Hand50","Hand25","Hand0"], [720], c["dev"]
        assert c["fresh"] == fresh and len(set(layouts)) == 10 and set(layouts).isdisjoint(fresh)
        assert out["verify"] == load(folder/"summary.json")
        assert out["verify"]["fit"] == out["fit"]
    else:
        groups, seeds, layouts = list(GROUPS)+["Switch"], list(TRAINING), c["panels"]
        assert c["groups"] == list(GROUPS) and c["training"] == seeds and layouts == fresh
        assert c["tests"] == ["-".join(k) for k in CONTRASTS]
        assert c["selection"] == digest(RUNS/"v055i_pilot/summary.json")
        assert c["variant"] == load(RUNS/"v055i_pilot/summary.json")["choice"]
        assert digest(folder/"evidence.json") == out["verify"]["summary"]
        ev = load(folder/"evidence.json")
        verify_summary(folder,ev)
    assert digest(folder/"schedule.json") == out["evaluate"]["schedule"]
    assert load(folder/"models.json") == c["models"]
    fits = out["fit"]
    assert len(c["models"]) == len(fits) == (4 if pilot else 35)
    assert len({r["sha"] for r in fits.values()}) == len(fits)
    assert all(r["offline"]["xyz_mm"]>=0 for r in fits.values())
    same = {}
    for key, v, g, t in c["models"]:
        f = fits[key]
        assert f["spec"] == [v,g,t] and f["log"][-1]["step"] == 900
        pair = f["init"], f["draw"]
        assert same.setdefault(t,pair) == pair
        if not pilot:
            assert f["repeat_samples"] > 0
            for x in f["log"]:
                grads = x["gradients"]
                assert grads["actor"] > 0
                assert (grads["forward"] > 0) == (g in ("Latent","Blind","Fwd","Split"))
                assert (grads["objects"] > 0) == (g in ("Fwd","Split"))
                assert (grads.get("inverse",0) > 0) == (g in ("Inv","Blind","Split"))
    def lines(rows):
        return "".join(json.dumps(dict(run_id=name, input_sha256=version, status="ok",
              id=f"{r['group']}/{r['training']}/{r['seed']}", score=int(r["bridge"])))+"\n" for r in rows)
    expected = [f"{g}/{t}/{l}" for g,t,l in product(groups,seeds,layouts)]
    schedule = load(folder/"schedule.json")
    jobs = schedule[:4] if pilot else scoring_order(schedule)
    assert len(jobs)*10 == len(expected)
    shards, records = {}, []
    for i,j in enumerate(jobs):
        f = fits[j["key"]]
        assert j["weights"] == f["sha"] and j["dir"] == name
        assert [j["variant"],j["method"],j["training"]] == f["spec"]
        if not pilot:
            assert not j["recovery"]
            assert j["key"] == j["method"]+"_"+str(j["training"])
            if j["policy"]=="Switch":
                assert j["switch_sha"] == load(RUNS/"v055i_risk/summary74.json")["files"]["switch74.pt"]
            else:
                assert "switch" not in j
        assert j["policy"] == (j["key"] if pilot else j["method"]) or (
            j["policy"] == "Switch" and j["method"] == "Split")
        rec = load(folder/(j["run"]+".json"))
        rr = rec["rows"]
        assert rec["job"] == j["run"] and [r["seed"] for r in rr] == j["seeds"]
        assert all((r["group"],r["training"]) == (j["policy"],j["training"]) for r in rr)
        assert all(r["total"] == 114*70 and r["task_edits"] == 0 for r in rr)
        if not pilot:
            assert min(rec["used"])>0 and len(rec["used"])==70
        path = d/(branch+"_"+str(i)+".jsonl")
        path.write_text(lines(rr),encoding="utf8")
        shards[path.name] = digest(path)
        records.extend(rr)
    if pilot:
        for g in groups:
            metrics = out["verify"]["scores"][g]
            assert {k:sum(bool(r[k]) for r in records if r["group"] == g) for k in metrics} == metrics
    else:
        assert records == load(folder/"rows.json") and set(ev["inputs"]) == {j["run"]+".json" for j in jobs}
        stats = analyze76([r for r in records if r["group"]!="Switch"],layouts)
        secondary = switch76(*[[r for r in records if r["group"]==g] for g in ("Split","Switch")],layouts)
        assert stats == load(folder/"main.json") and secondary == load(folder/"switch.json")
        assert stats["counts"] == out["verify"]["counts"] and secondary["counts"] == out["verify"]["clock"]
        render76(stats,d)
    scores = d/(branch+"_scores.jsonl")
    scores.write_text(lines(records),encoding="utf8")
    manifest = d/(branch+"_shards.json")
    save(manifest, dict(shards=shards))
    config = d/(branch+"_input.json")
    save(config,dict(experiment=dict(run_id=name,input=source,input_sha256=version,results=scores.name,
         shards=manifest.name,min_score=0,max_score=1,expected_ids=expected)))
    items.append((branch+"_scores","research",config))


def result(branch,stage="verify"):
    return load(RUNS/"research"/("v055i_"+branch)/"attempts"/stage/"1/out/result.json")["result"]


def lines_for_paper():
    from statistics import mean
    def signed(x):
        return f"{x:+.2f}".replace("-","−") if abs(x)>=.005 else "0.00"
    main = RUNS/"v055i_screen"
    stats,secondary,profiles = [load(main/(n+".json")) for n in ("main","switch","profiles")]
    fits = result("screen","fit")
    for g in (*GROUPS,"Switch"):
        off = [f["offline"]["xyz_mm"] for f in fits.values() if f["spec"][1]==g]
        value = f"{mean(off):.3f}" if off else "未单测"
        c = secondary["counts"][g] if g=="Switch" else stats["counts"][g]
        yield "counts", f"| {g} | {value} | {c['native']} | {c['passed']} | {c['bridge']} | {c['event']} |"
        v = profiles[g]
        skill = v["skill"]
        parts = [str(skill[k]) for k in ("pickup","bridge","event","passed","empty","dip","slip")]
        yield "pieces", "| "+g+" | "+" | ".join(parts)+" |"
        a,b = v["latency_batch_ms"]
        yield "control", (f"| {g} | {v['edits']['edit_steps']:,} | {v['edits']['edit_fifth']:,} | "
               f"{v['wrist_gap_mm']:.2f} | {v['near']} | {v['min_mm']:.1f} | {a:.2f} / {b:.2f} |")
    for a,b in CONTRASTS:
        t = stats["tests"][a+"-"+b]
        v = t["votes"]
        l,h = t["ci"]
        p = "<0.0001" if t["holm"]<.0001 else f"{t['holm']:.4f}"
        yield "tests", (f"| {a} − {b} | {v['wins']} / {v['losses']} | {t['wins']} / {t['losses']} / {t['ties']} | "
               f"{signed(100*t['delta'])} | {signed(100*l)} 至 {signed(100*h)} | {p} |")
    s=result("score")
    assert s==result("score","forecast")
    alarms=load(RUNS/"v055i_alarm/summary_fresh.json")["results"]
    for key,r in {"Split":s["original"],**alarms,"近邻":s["neighbor"]["scores"]}.items():
        d=r["20"]
        x,y,z=d["risk"],d["physical"],d["active"]
        lead=y["median_lead_steps"]
        lead="无" if lead is None else f"{lead:g}"
        yield "alarm", (f"| {key} | {x['tp']}/{x['positives']} | {x['fn']} | {y['warned']}/{y['events']} | "
              f"{lead} | {z['fp']} | {z['fp_per_episode']:.3f} |")
    for g,r in result("pilot")["scores"].items():
        xyz=result("pilot")["fit"][g]["offline"]["xyz_mm"]
        yield "pilot", f"| {xyz:.3f} | {r['native']} | {r['bridge']} | {r['event']} | {r['near']} |"
    trans=load(RUNS/"v055i_transfer/summary75.json")
    for k,r in trans["panels"].items():
        t=trans["tests"][k+"_Transfer-ResetActor"]
        a,b=t["ci"]
        title=("水果" if k[0]=="1" else "按钮")+" "+k.split("_")[1]
        yield "transfer", (f"| {title} | {r['Scratch']['xyz_mm']:.3f} | {r['ResetActor']['xyz_mm']:.3f} | "
            f"{r['Transfer']['xyz_mm']:.3f} | {t['delta_mm']:.3f} [{a:.3f}, {b:.3f}] | "
            f"{r['transfer_forgetting_mm']:+.3f} |").replace("-","−")


def publication(d,items):
    doc=REPORT.read_text(encoding="utf8")
    for label,row in lines_for_paper():
        assert row in doc, (label,row)
    correction=load(RUNS/"v055i_retry/summary.json")["train"]
    extra=result("screen","unit")["opening"]
    assert correction["usable"]==32 and correction["packets"]==2048
    assert len(extra)==19 and sum(x["packets"] for x in extra)==1216
    assert all(x["command"]<x["separation"]<x["observed"] for x in extra)
    rows=load(RUNS/"v055i_screen/rows.json")
    assert len(rows)==2000 and all(r["task_edits"]==0 for r in rows)
    required=["Holm","50 个根布局","1,750 局","228,000","3,264","未启用 45 条最终盲测","下一步"]
    images=[]
    for name,size in (("pairs",PAIR_SIZE),("seeds",SEED_SIZE)):
        f="V055_feedback_"+name+".svg"
        assert digest(d/f)==digest(DOC/f)
        required.append(f)
        raster(d/f,d/(name+".png"))
        images.append(dict(path=name+".png",width=size[0],height=size[1]))
    save(d/"images.json",dict(images=images))
    save(d/"content.json",dict(text=dict(file=os.path.relpath(REPORT,d),count="trim",max=100000,
         required=required,forbidden=["TODO","@@"])))
    items.extend([("charts","media",d/"images.json"),("report","content",d/"content.json")])
    save(d/"published.json",{p.name:digest(p) for p in DOC.glob("V055_feedback*")})

def run(branches, release=False):
    if not __debug__ or not branches or not set(branches)<=set(ALL):
        raise ValueError("use reviewed branch ids under normal Python")
    d = BASE / ("check_"+str(time.time_ns()))
    d.mkdir()
    items, versions, completed = [], {}, []
    for branch in branches:
        v, end = verify(d, branch, items)
        versions[branch] = v
        completed.append(datetime.fromisoformat(end).timestamp())
    if release:
        assert branches == ALL
        publication(d, items)
    ahead = max(completed)-time.time()
    if 0 < ahead <= 60:
        time.sleep(ahead+.2)
    receipts = info_for_gate(d, items)
    save(d/"source.json", dict(versions=versions, checks=receipts))
    print(d.name, receipts)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args==["tables"]:
        for label,line in lines_for_paper():
            print(label,line)
        sys.exit(0)
    run(ALL if args in (["all"],["release"]) else args, args == ["release"])
