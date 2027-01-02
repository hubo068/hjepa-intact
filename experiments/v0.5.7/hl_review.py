"""Local, read-only replay of exported V057 physical evidence and paired analysis."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from math import comb, sqrt
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
from hl_score import COLORS, _physical, _check, _coverage, _native

BASE = Path("results/v057")
CODE = Path(__file__).parent
SKILLS = Path(os.getenv("HJEPA_SKILLS", Path.home()/".codex/skills"))


def digest(raw):
    return sha256(raw).hexdigest()


def archived_code(name):
    """The original C module ends before the separately deployed TrackingRule."""
    data = (CODE/Path(name).name).read_bytes()
    if name == "src/hl_c.py":
        data = data.partition(b"\n\nclass TrackingRule(")[0]
    return data


def encode(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, ensure_ascii=False)


def check(folder, skill, script, config):
    path = folder/(script+".json")
    path.write_text(encode(config), encoding="utf8")
    program = SKILLS/skill/"scripts"/(script+".py")
    r = subprocess.run([sys.executable,"-B",str(program.resolve()),str(path.resolve())],
                       capture_output=True)
    (folder/(script+"_receipt.json")).write_bytes(r.stdout)
    if r.returncode:
        raise ValueError(r.stdout.decode()+r.stderr.decode())


def rate(k,n):
    z = 1.95996398454
    mid, spread = k+.5*z*z, z*sqrt(k*(1-k/n)+z*z/4)
    return [float((mid+s*spread)/(n+z*z)) for s in (-1,1)]


def summarize(rows):
    result = {k:sum(r[k] for r in rows) for k in (
        "native","home","passed","event","count","steps","near","edits","edit_steps","edit_fifth_steps")}
    for c,name in enumerate(COLORS):
        result[name] = [sum(r["targets"][c] for r in rows),sum(r["picked"][name] for r in rows),
                        *[sum(r["pieces"][name][k] for r in rows) for k in ("event","passed")]]
    result.update(n=len(rows),wilson=rate(result["event"],len(rows)),
                  median_slot_p95_ms=float(np.median([r["latency_us"][1] for r in rows])/1000))
    return result


def paired(diffs):
    gains,losses = diffs.count(1),diffs.count(-1)
    m = gains+losses
    p = min(1., 2*sum(comb(m,i) for i in range(min(gains,losses)+1))/2**m)
    dist = np.random.default_rng(570032).choice(diffs,(20000,len(diffs))).mean(1)
    return dict(gains=gains,losses=losses,delta=float(np.mean(diffs)),
                ci=np.quantile(dist,[.025,.975]).tolist(),p=p)


def check_prefix(zipfile, name, stored, copies):
    source = "attempts/evaluate/1/out/"+name+"/"
    for item,h in stored.items():
        if item != "images":
            assert digest(zipfile.read(source+item))==h
    for filename, full in copies:
        with np.load(BytesIO(zipfile.read(source+filename)), allow_pickle=False) as prefix:
            assert set(full)==set(prefix.files)
            for col in prefix.files:
                np.testing.assert_array_equal(prefix[col],full[col][:20])


def first_command(z, cfg, anchor, arrays, rows):
    """Replay through packet four. Later camera images are not all archived."""
    import cv2
    import hl_policy, hl_b, hl_c
    cv2.setNumThreads(1)
    rule = dict(A=hl_policy.Rule, B=hl_b.Rule, C=hl_c.Rule)[cfg["job"]["variant"]]
    source = "attempts/evaluate/1/out/"+anchor+"/"
    start = json.loads(z.read(source+"config.json"))["start"]
    for i,home in enumerate(cfg["home"]):
        policy = rule(np.array(home))
        for q in range(5):
            raw = z.read(f"{source}{i}_{q:03}_0.jpg")
            rgb = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
            obs = arrays["arm"][q*5-1,i] if q else np.array(start[i])
            last = arrays["commands"][q*5-1,i] if q else obs
            packet, meta = policy.step(q,rgb,obs,last)
        expected = rows[i]["dispatch"][0]
        for key in ("pick","paper"):
            actual = meta["dispatch"][key]
            if expected[key] is None:
                assert actual is None
            else:
                np.testing.assert_allclose(actual,expected[key],rtol=0.,atol=1.e-6)
        np.testing.assert_allclose(packet,arrays["request"][20:25,i],rtol=0.,atol=1.e-6)


def diagnostics(z, source, panel, arrays):
    """Audit per-step observations and summarize interventions without changing scores."""
    reasons, corrections = Counter(), []
    records = z.read(source+"trace.jsonl").splitlines()
    assert len(records)==1180
    for n,raw in enumerate(records):
        q,i = divmod(n,10)
        row = json.loads(raw)
        assert (row["q"],row["i"])==(q,i)
        if q<4:
            continue
        np.testing.assert_allclose(row["obs"],arrays["arm"][q*5-1,i],atol=1.e-6,rtol=0.)
        assert len(row["safe"])==5
        for flags in row["safe"]:
            reasons.update(set(flags))
        if "recheck" in row["meta"]:
            c = row["meta"]["recheck"]
            assert q==7+28*c["color"]
            if c["updated"] is not None:
                corrections.append(dict(slot=i, q=q, **c))
    req, sent = (arrays[k][20:].reshape(570,10,2,7) for k in ("request","commands"))
    err = req-sent
    return dict(panel=panel,flags=dict(reasons),corrections=corrections,
                max_translation_mm=float(np.linalg.norm(err[...,:3],axis=-1).max()*1000),
                max_jaw=float(abs(err[...,6]).max()))


def verify(path):
    key = path.stem
    folder = BASE/key
    folder.mkdir(exist_ok=True)
    with ZipFile(path) as z:
        get = lambda file: json.loads(z.read(file))
        state = get("state.json")
        frozen = get("plan.json")
        plan = frozen["plan"]
        stamp = digest(z.read("plan.json"))
        assert state["status"]=="done" and stamp==state["plan_sha256"]
        assert plan["run_id"]==state["run_id"]==key and not any(state["remaining"].values())
        assert digest(z.read("events.json"))==state["events_sha256"]
        assert len(z.namelist())==len(set(z.namelist()))
        for name,h in frozen["files"].items():
            if name.startswith(("src/hl_", "src/test_hl_")):
                assert digest(archived_code(name)) == h, name
        stages = {}
        assert len(state["attempts"])==len(state["accepted"])==len(plan["tasks"])==5
        for task in plan["tasks"]:
            stage = task["id"]
            item = state["accepted"][stage]
            root = item["path"]
            receipt = get(root+"/receipt.json")
            assert receipt["plan"]==stamp and receipt["result"]=="accepted"
            assert receipt["hashes"]==item["hashes"] and set(task["outputs"])==set(item["hashes"])
            for name,h in item["hashes"].items():
                if name!="hl_sim.log":
                    assert digest(z.read(root+"/out/"+name))==h, name
            result = get(root+"/out/result.json")
            assert result["stage"]==stage and result["plan"]==stamp
            stages[stage]=result["result"]
        assert not stages["fit"]["training"] and not stages["pilot"]["networks"]
        assert stages["evaluate"]["gpu_seconds"]<=plan["budget"]["gpu_seconds"]
        jobs = plan["campaign"]["jobs"]
        sched = z.read("attempts/fit/1/out/schedule.json")
        assert json.loads(sched)==jobs and digest(sched)==stages["fit"]["schedule"]
        (folder/"schedule.json").write_bytes(sched)
        (folder/"events.json").write_bytes(z.read("events.json"))
        raw = "attempts/evaluate/1/out/"
        rows = stages["verify"]["rows"]
        ids = [(j["name"],s) for j in jobs if j["mode"]=="sort" for s in j["seeds"]]
        assert [(r["panel"], r["seed"]) for r in rows]==ids
        assert len(rows)==len(set(ids))==plan["budget"]["episodes"]
        index = {(r["panel"],r["seed"]):r for r in rows}
        results, shards, details = [], {}, []
        for j in jobs:
            if j["mode"]=="capture":
                continue
            name = j["name"]
            source = raw+name+"/"
            cfg = get(source+"config.json")
            assert cfg["job"]["variant"]==j["variant"] and cfg["job"]["seeds"]==j["seeds"]
            stored = stages["verify"]["prefixes"][j["anchor"]]
            assert cfg["job"]["state_sha"]==stored["state.npz"]
            def arrays(filename):
                with np.load(BytesIO(z.read(source+filename)), allow_pickle=False) as ar:
                    return {k:ar[k] for k in ar}
            a,b = arrays("state.npz"),arrays("tx62.npz")
            assert a["arm"].shape==(590,10,14) and not a["done"].any()
            prefix_zip = BASE/"v057_hl_a.zip" if j["anchor"]=="dev_cap" else path
            with ZipFile(prefix_zip) as initial:
                check_prefix(initial,j["anchor"],stored,[("state.npz",a),("tx62.npz",b)])
                first_command(initial,cfg,j["anchor"],a,[index[name,s] for s in j["seeds"]])
            details.append(diagnostics(z,source,name,a))
            np.testing.assert_array_equal(a["commands"], b["command_sent"])
            _native(b["native_action"],b["command_sent"],a["links"][:,:,0])
            shard = []
            for i,seed in enumerate(j["seeds"]):
                r = index[name, seed]
                assert r["variant"]==j["variant"]
                phys = _physical(a["arm"][:,i],a["objects"][:,i],cfg["objects"],np.array(cfg["home"][i]))
                _check(phys,r)
                assert r["native"]==bool(a["success"][:,i].any())
                assert phys["picked"]==r["picked"] and sum(phys["placed"].values())==r["count"]
                edits = _coverage(a["request"][20:,i],a["commands"][20:,i],a["arm"][20:,i])
                assert all(r[k]==v for k,v in edits.items() if k!="wrist_gap_mm")
                meta = dict(id=f"{name}-{seed}",run_id=key,input_sha256=digest(sched),status="ok")
                results.append(encode(dict(meta,score=int(r["event"]))))
                shard.append(encode(dict(meta,score=int(phys["event"]))))
            file = folder/(name+".jsonl")
            file.write_text("\n".join(shard)+"\n", encoding="utf8")
            shards[file.name] = digest(file.read_bytes())
        (folder/"shards.json").write_text(encode(dict(shards=shards)),encoding="utf8")
        (folder/"results.jsonl").write_text("\n".join(results)+"\n",encoding="utf8")
        (folder/"rows.json").write_text(encode(rows),encoding="utf8")
        (folder/"diagnostics.json").write_text(encode(details),encoding="utf8")
        check(folder,"research-replay","research_check",dict(experiment=dict(
            run_id=key,input="schedule.json",input_sha256=digest(sched),shards="shards.json",
            results="results.jsonl",expected_ids=[f"{n}-{s}" for n,s in ids],min_score=0,max_score=1)))
        check(folder,"workflow-recheck","ops_check",dict(progress=dict(
            run_id=key,expected_version=stamp,events="events.json",expected_total=5,
            require_done=True,max_idle_s=3600,max_age_s=86400)))
    return plan["campaign"],stamp,stages["evaluate"]["gpu_seconds"],rows,stages["verify"]["prefixes"]


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    checked,summary,groups,seconds = {},{},defaultdict(list),0.
    for token in ("a","b","c","pair"):
        path = BASE/f"v057_hl_{token}.zip"
        if not path.exists():
            break
        campaign,stamp,elapsed,rows,prefixes = verify(path)
        assert campaign["previous"]==checked
        checked[path.stem]=stamp
        seconds+=elapsed
        if token=="a":
            protocol,dev = campaign["protocol"],prefixes
            assert len(set(protocol["dev"]+protocol["heldout"]))==30
        assert campaign["protocol"]==protocol
        if token!="pair":
            assert prefixes==dev and [r["seed"] for r in rows]==protocol["dev"]
            assert all(r["variant"]==token.upper() for r in rows)
            summary[token]=summarize(rows)
        else:
            winner = max(("b","c"),key=lambda s:(summary[s]["event"],summary[s]["count"])).upper()
            for r in rows:
                groups[r["variant"]].append(r)
            assert set(groups)=={"A",winner}
            for rs in groups.values():
                assert [r["seed"] for r in rs]==protocol["heldout"]
            summary["test"] = {v:summarize(rs) for v,rs in groups.items()}
            summary["contrast"]=paired([int(r["event"])-int(b["event"])
                                        for r,b in zip(groups[winner],groups["A"],strict=True)])
    assert checked and seconds<=3600
    summary.update(gpu_seconds=seconds,plans=checked)
    (BASE/"summary.json").write_text(encode(summary),encoding="utf8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
