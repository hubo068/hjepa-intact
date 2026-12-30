"""Local skill bridge. No credentials, remote calls, or training commands."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from science_checks import BASELINE, PANELS, digest, load, require
from science_runner import save, now, lock


def checker(kind):
    home = Path(os.environ.get("HJEPA_SKILLS", Path.home()/".codex/skills")).resolve()
    directory, script = {
        "research":("research-replay","research_check"), "rebuild":("research-replay","rebuild_run"),
        "ops":("workflow-recheck","ops_check"), "gate":("workflow-recheck","gate"),
        "content":("deliverable-check","content_check"), "media":("deliverable-check","media_check")
    }[kind]
    p = home/directory/"scripts"/(script+".py")
    require(p.is_file(), "missing checker "+str(p))
    return p


def invoke(kind,*paths,fail=False):
    result=subprocess.run([sys.executable,"-B","-X","utf8",str(checker(kind)),*map(str,paths)],
                          capture_output=True,encoding="utf8",timeout=900)
    if not result.stdout:
        raise RuntimeError(result.stderr[-600:])
    report=json.loads(result.stdout)
    if fail:
        require(result.returncode==1 and report.get("status")=="FAIL" and report.get("errors"),
                "injection escaped detection")
    else:
        errors={key:v.get("errors") for key,v in report.get("results",{}).items() if v.get("status")!="PASS"}
        require(result.returncode==0 and (kind=="rebuild" or report["status"]=="PASS"),
                f"{kind} blocked: {errors or report.get('errors', str(report)[-450:])}")
    return report


def info_for_gate(directory,items):
    checks=[dict(id=name,type=kind,config=os.path.relpath(path,directory))
            for name,kind,path in items]
    p=directory/"checks.json"
    save(p,dict(run_id=directory.name,checks=checks))
    receipt=directory/"gate.json"
    response=invoke("gate",p,receipt)
    require(load(receipt)==response,"gate receipt changed on readback")
    return {k:v["status"] for k,v in response["results"].items()}


def verified_server(root,folder,actual):
    p=root/"results/research"/folder.name/"isaac.json"
    require(p.is_file() and digest(p)==p.with_suffix(".json.sha256").read_text().strip(),
            "use fetch after completed A10 evidence")
    d=load(p)
    require(d["protocol_sha256"]==BASELINE and d["status"]=="PASS" and d["device"]=="cpu",
            "different replay or protocol")
    design=load(root/"results/logs/v055f_design.json")
    expected={j["key"]:j["weights"] for rank in design["ranks"] for j in rank[:3]}
    expected.update({j["key"]:j["weights"] for j in load(root/"results/logs/v055g_screen.json")["jobs"]})
    require(len(expected)==37 and expected==d["weights"],"historical A10 checkpoint version")
    checks=actual["checks"]
    for k,n in PANELS.items():
        a=d["execution"][k]
        require(a["episodes"]==n and a["packets"]==114*n and a["task_edits"]==0 and
                a["policy_failures"]==checks["policy_failures"][k] and
                a["bridge"]==n-checks["policy_failures"][k],"physical evidence drift "+k)
    a=d["execution"]["main"]
    require(a["empty_grasps"]==checks["empty_grasps"] and a["edit_steps"]==checks["safety_steps"],
            "deployment counts")
    require(all(d["modules"][g]["active_channels"]==70 for g in (*actual["counts"],"Clean")),
            "action coverage")
    return d


def paired_report(r,server):
    rows=["# V0.5.5 第二轮复核","", "目标是验证原成绩与独立贡献的证据。以 40 个布局为配对单位，四个种子保留在布局内。","",
          "| 组别 | 交接整局 | 原生命中 | 独立动作 |","|---|---|---|---|"]
    for g,a in r["counts"].items():
        rows.append(f"| {g} | {a['bridge']}/160 | {a['native']}/160 | {a['event']}/160 |")
    rows+=["","下表为前组减后组。新增与损失按 160 对逐局计数，按布局重采样计算未校正的 95% 区间。八项双侧检验共用 Holm 校正。",
           "","| 对照 | 新增 / 损失 | 差值百分点 | 95% 区间 | 校正 p |","|---|---|---|---|---|"]
    for k,x in r["tests"].items():
        lo,hi=x["ci"]
        v=x["votes"]
        rows.append(f"| {k} | {v['wins']} / {v['losses']} | {100*x['delta']:+.3f} | "
                    f"{100*lo:+.3f} 至 {100*hi:+.3f} | {x['holm']:.5f} |")
    require(all(x["holm"]>=.05 for x in r["tests"].values()),"conclusion changed, investigate")
    signals=server["execution"]["main"]
    rows+=["",f"主组有 {signals['policy_failures']} 局失败，抓空 {signals['empty_grasps']} 次。"
           f"共 {signals['packets']} 个双臂动作包，安全投影改变 {signals['edit_steps']} 个控制步。",
           "",f"相同模型换时钟输入，固定、观测和过滤分别通过 {r['timing']['Clock']}、"
           f"{r['timing']['Observe']} 和 {r['timing']['Filter']} 局，各 40 局。仍有参考轨迹与分臂先验。",
           "", "结论为模型改变了动作，尚未确认独立增益。没有运行 H-JEPA 或真机验证。下一步需要独立布局确认。",
           "", "![配对差](V055_dynamics_pairs.svg)", "", "![按布局](V055_dynamics_layouts.svg)"]
    return "\n".join(rows)+"\n"


def raster(svg,png):
    module=Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/sharp"
    subprocess.run(["node","-e",
        "require(process.argv[1])(process.argv[2]).png().toFile(process.argv[3]).catch(e=>{console.error(e);process.exitCode=1})",
        str(module) if module.exists() else "sharp",str(svg),str(png)],check=True,timeout=90)


def figures(root, ev, out):
    from review70 import render
    render(load(ev/"rows.json"),out)
    images=[]
    # Resvg via Sharp renders the actual SVG. No downloaded fonts or web resources.

    for slug,w,h in (("layouts",1270,1160),("pairs",1330,822)):
        svg=out/("V055_dynamics_"+slug+".svg")
        ref=root/"reports/v0.5.5"/svg.name
        require(svg.read_text(encoding="utf8")==ref.read_text(encoding="utf8"), "published figure mismatch")
        png=svg.with_suffix(".png")
        raster(svg,png)
        images.append(dict(path=png.name,width=w,height=h))
    save(out/"images.json",{"images":images})


def historical_report(root,r):
    path=root/"reports/v0.5.5/V055_dynamics.md"
    doc=path.read_text(encoding="utf8")
    from hashlib import sha256
    require(sha256(doc.encode()).hexdigest()=="4c37e2caf5fc160c4194c0f1e30cf445c95fd559a0b6b695ece6c5403a5a0106",
            "published report revision differs from the reviewed original")
    for g,a in r["counts"].items():
        require(f"| {g} | {a['native']} | {a['passed']} | {a['bridge']} |" in doc, "group claim "+g)
    for k,v in r["tests"].items():
        p=k.replace("-"," − ")
        line=next((s for s in doc.splitlines() if s.startswith("| "+p+" | ")), "")
        parts=[x.strip() for x in line.strip("|").split("|")]
        require(len(parts)==6 and parts[1]==f"{v['votes']['wins']} / {v['votes']['losses']}"
                and abs(float(parts[2])-v["delta"]*100)<1e-6
                and all(abs(float(x)-y*100)<1e-6 for x,y in zip(parts[3].split(" 至 "),v["ci"],strict=True)),
                "effect or interval "+p)
        require(line.endswith(f"| {v['p']:.4f} | {v['holm']:.4f} |"),"significance claim "+p)
    require("尚未证明" in doc and "盲测" in doc,"unsupported claim")
    return path


def workflow_claims(text, r, server):
    """Reconcile the public audit itself, including denominators and the claim about failures."""
    for group,x in r["counts"].items():
        require(f"| {group} | {x['native']} | {x['bridge']} | {x['event']} |" in text,
                "workflow group "+group)
    for panel,label in zip(PANELS,("先导","主对照","去纠正样本 Clean","进度替换"),strict=True):
        x=server["execution"][panel]
        line=next((s for s in text.splitlines() if s.startswith("| "+label+" | ")), "")
        require(line.endswith(f"| {x['bridge']}/{x['episodes']} | {x['policy_failures']} | "
                              f"{x['packets']:,} | {x['edit_steps']:,} | {x['empty_grasps']} |"),
                "workflow panel "+panel)
    for key in ("Split-BC","Split-I00","Split-Inv","Split-Fwd","Split-Blind"):
        x=r["tests"][key]
        a,b=x["ci"]
        claim=(f"| {key.replace('-', ' − ')} | {x['votes']['wins']} / {x['votes']['losses']} | "
               f"{100*x['delta']:+.3f} | {100*a:+.3f} 至 {100*b:+.3f} | {x['holm']:.4f} |")
        require(claim.replace(" -"," −") in text,"workflow contrast "+key)
    n=sum(PANELS.values())
    require(BASELINE in text and f"{n:,} 局、{114*n:,} 个双臂动作包" in text
            and "40 个根布局" in text and "尚未确认 INTACT" in text,"workflow scope")


def finish_trial(folder, state):
    """Post-flight for any trial, including a verified A10 import."""
    from itertools import product
    from science_checks import validate_trial
    plan=folder/"plan.json"
    version=state["plan_sha256"]
    require(digest(plan)==version and state["status"]=="done","unverified trial")
    s=load(plan)["plan"]["research"]
    def get(stage,file):
        ref=state["accepted"][s["stages"][stage]]
        path=folder/ref["path"]/"out"/file
        require(path.resolve().is_relative_to(folder.resolve()) and digest(path)==ref["hashes"][file],
                "invalid "+file)
        return load(path)
    require(state["events_sha256"]==digest(folder/"events.json"),"unverified progress")
    fit=get("fit","fit.json")
    evidence=get("verify","observations.json")
    data=get("evaluate","evaluate.json")
    require(data["episodes"]==evidence["episodes"],"scoring changed between stages")
    require(fit["fits"]==evidence["fits"],"fit changed between stages")
    stats=validate_trial(s,evidence)
    stats["evidence"]={k:state["accepted"][s["stages"][k]]["hashes"][name]
                       for k,name in (("fit","fit.json"),("evaluate","evaluate.json"),("verify","observations.json"))}
    require(stats==state["science"],"conclusions differ on independent readback")
    toolset={k:digest(checker(k)) for k in ("research","ops","content","media","gate")}
    toolset["writer"]=digest(__file__)
    toolset["checks"]=digest(Path(__file__).with_name("science_checks.py"))
    checkpoint=folder/"release.json"
    if checkpoint.is_file():
        previous=load(checkpoint)
        prior=folder/previous["location"]
        if (previous.get("tools")==toolset and previous["version"]==version
            and prior.resolve().parent==folder.resolve() and "gate.json" in previous["files"]
            and all((prior/f).is_file() and digest(prior/f)==v for f,v in previous["files"].items())
            and load(prior/"statistics.json")==stats and load(prior/"gate.json")["status"]=="PASS"):
            return {"reused":True,"location":prior.name,"verified":previous["receipts"]}
    items=[]
    d=folder/("release_"+str(time.time_ns()))
    d.mkdir()
    def key(fields):
        return json.dumps(list(fields),ensure_ascii=True,separators=(",",":"))
    def lines(rows):
        return "".join(json.dumps(dict(run_id=state["run_id"],input_sha256=version,status="ok",
                    id=key(r[k] for k in ("task","group","layout","seed")),score=int(r["success"])))+"\n" for r in rows)
    shards={}
    for i,g in enumerate(s["groups"]):
        f=d/("group_"+str(i)+".jsonl")
        f.write_text(lines(r for r in data["episodes"] if r["group"]==g),encoding="utf8")
        shards[f.name]=digest(f)
    save(d/"shards.json",dict(shards=shards))
    (d/"scores.jsonl").write_text(lines(evidence["episodes"]),encoding="utf8")
    save(d/"inputs.json",dict(experiment=dict(run_id=state["run_id"],input="../plan.json",
         input_sha256=version,results="scores.jsonl",shards="shards.json",min_score=0,max_score=1,
         expected_ids=[key(x) for x in product(s["tasks"],s["groups"],s["layouts"],s["seeds"])])))
    save(d/"ops.json",dict(progress=dict(events="../events.json",run_id=state["run_id"],
         expected_version=version,expected_total=len(state["accepted"]),max_age_s=86400,max_idle_s=1800,
         require_done=True)))
    # Numbers, labels and plot are derived only from the model-independent scorer.
    from panel66 import Figure, INK, ACCENT
    n=len(s["layouts"])*len(s["seeds"])
    title=f"{state['run_id']} · {s['domain']}"
    doc=["# "+title, "",s["objective"],"",s["hypothesis"],"",s["criterion"],"",
         "结果按布局配对。训练种子计入每组分母，不增加独立布局数。",""]
    fig=Figure(1150,200+54*len(s["groups"])*len(s["tasks"]),title,"通过数及总数，按任务分别汇总")
    y=170
    for task,counts in stats["counts"].items():
        for g,wins in counts.items():
            line=f"{task} / {g}   {wins}/{n}"
            doc.append("- "+line)
            fig.text(42,y,line,16,INK)
            fig.box(605,y-15,500*wins/n,15,ACCENT)
            y+=54
    fig.save(d/"counts.svg")
    doc+=["","![分组结果](counts.svg)",""]
    for k,t in stats["tests"].items():
        doc.append(f"- {k} 配对差 {t['delta']:.5f}，95% 区间 {t['ci']}，Holm p = {t['holm']:.6g}")
    doc+=["","## 归因与限制","",f"参考与时钟为 {s['action_origin']} 和 {s['clock']}。"
          f"任务规则改写 {stats['execution']['rule']} 个分量，安全限制改写 {stats['execution']['safety']} 个分量。",
          f"离线误差按组及种子记录为 {stats['offline']}。跨任务回归差为 {stats['transfer']}。",
          f"交互效应为 {stats['interaction'] or '未测'}。"]
    for key,t in stats["tests"].items():
        verdict=("支持正向差异" if t["delta"]>0 else "观察到负向差异") if t["holm"]<.05 else "证据不足，不能宣称优效或等效"
        doc.append(f"- {key} 在冻结评分下{verdict}。")
    doc+=["","仅限已冻结对照。未测的能力不得外推。",s["next"]]
    (d/"report.md").write_text("\n".join(doc)+"\n",encoding="utf8")
    save(d/"content.json",dict(text=dict(file="report.md",count="trim",max=100000,
         required=[title,"Holm","95%",s["criterion"]],forbidden=["TODO","@@"])))
    raster(d/"counts.svg",d/"counts.png")
    save(d/"images.json",dict(images=[dict(path="counts.png",width=1150,height=y+30)]))
    for k,t in (("inputs","research"),("ops","ops"),("content","content"),("images","media")):
        items.append((k,t,d/(k+".json")))
    # A10 and the workstation have different clocks. Never change a source event
    # or the checker. A short positive skew can clear simply by waiting.
    from datetime import datetime
    last=datetime.fromisoformat(load(folder/"events.json")[-1]["at"])
    if last.tzinfo is not None:
        ahead=last.timestamp()-time.time()
        if 0 < ahead <= 60:
            save(d/"clock_wait.json",dict(source=last.isoformat(),seconds=ahead))
            time.sleep(ahead+.25)
    receipt=info_for_gate(d,items)
    require((d/"report.md").read_text(encoding="utf8")=="\n".join(doc)+"\n","generated claims changed")
    save(d/"statistics.json",stats)
    save(folder/"release.json",dict(location=d.name,receipts=receipt,tools=toolset,
         files={f.name:digest(f) for f in d.iterdir() if f.is_file()},version=version))
    return {"verified":receipt,"location":d.name}


def review(root, folder, inject=False):
    from replay055 import replay, inputs
    from science_faults import inject as drills
    folder.mkdir(exist_ok=True,parents=True)
    with lock(folder/"review.lock"):
        files=inputs(root)+list(Path(__file__).parent.glob("*.py"))
        files+=list((root/"reports/v0.5.5").glob("V055_dynamics*"))
        audit_doc=root/"reports/v0.5.5/V055_workflow.md"
        files+=[audit_doc,root/"results/research"/folder.name/"isaac.json"]
        files+=[files[-1].with_suffix(".json.sha256")]
        files+=[root/"experiments/v0.5.5"/p for p in ("02_closed_loop/pairs65.py","02_closed_loop/panel66.py",
                                                       "03_dynamics/stats68.py","03_dynamics/review70.py")]
        def manifest():
            versions={k:digest(checker(k)) for k in ("research","ops","content","media","rebuild","gate")}
            return dict(files={str(p.relative_to(root)):digest(p) if p.is_file() else None for p in files},
                        checks=versions,inject=inject,protocol=BASELINE,training=0,simulation=0)
        expected=manifest()
        # Changing code or the frozen input opens a distinct review. Never reuse old evidence.
        from hashlib import sha256
        revision=sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()
        live=folder
        folder=live/revision
        folder.mkdir(exist_ok=True)
        save(live/"latest.json",dict(revision=revision))
        plan=folder/"review_plan.json"
        if not plan.exists():
            save(plan,expected)
        require(load(plan)==expected,"changed inputs or checkers, preserve receipt and open a new review")
        record=folder/"review_state.json"
        if record.exists():
            old=load(record)
            if old["status"]=="accepted" and all((folder/k).is_file() and digest(folder/k)==v
                                                 for k,v in old["artifacts"].items()):
                return dict(status="accepted",reused=True,receipt=str(Path(revision)/old["receipt"]))
        batch=folder/("review_"+str(time.time_ns()))
        batch.mkdir()
        state=dict(status="running",id=folder.name,version=digest(plan),directory=batch.name,pid=os.getpid(),
                   budget={"gpu":0,"new_episodes":0,"training_steps":0},events=[])
        def event(name):
            state["events"].append(dict(at=now(),run_id=folder.name,version=state["version"],
                                  completed=len(state["events"]),state="done" if name=="verified" else "running"))
            state["phase"]=name
            save(batch/"progress.json",state["events"])
            save(record,state)
        try:
            event("frozen")
            ev=batch/"evidence"
            r=replay(root,ev)
            event("physical")
            server=verified_server(root,live,r)
            event("claims")
            historical=historical_report(root,r)
            workflow_claims(audit_doc.read_text(encoding="utf8"),r,server)
            figures(root,ev,batch)
            report=paired_report(r,server)
            def compare(path):
                require(path.read_text(encoding="utf8")==paired_report(load(ev/"replay.json"),server),
                        "report numbers disagree with recomputed results")
            md=batch/"report.md"
            md.write_text(report,encoding="utf8")
            compare(md)
            items=[(k,"research",ev/(k+".json")) for k in PANELS]
            if inject:
                event("faults")
                drills(root,ev,batch/"faults",r,report,compare,invoke)
                cases=load(batch/"faults/cases.json")
                require(f"{cases['policy_loss']['empty_episodes']} 局含抓空" in audit_doc.read_text(encoding="utf8")
                        and cases["policy_loss"]["rerun"]==0,"workflow grasp failure claim")
                items.append(("process","ops",batch/"faults/process/ops.json"))
            for tag,path,words in (("generated",md,["交接整局","独立增益","Holm"]),
                                   ("published",historical,["参考","校正","失手","盲测","下一步"])):
                save(batch/(tag+".json"),dict(text=dict(file=str(path),count="trim",max=50000,
                    required=words,forbidden=["@@","TODO","待填写"])))
                items.append((tag,"content",batch/(tag+".json")))
            require(manifest()==expected,"input drift during review")
            event("verified")
            save(batch/"ops.json",dict(progress=dict(events="progress.json",run_id=folder.name,
                 expected_version=state["version"],expected_total=len(state["events"])-1,
                 max_age_s=3600,max_idle_s=900,require_done=True)))
            items.extend([("progress","ops",batch/"ops.json"),("rendered","media",batch/"images.json")])
            gates=info_for_gate(batch,items)
            compare(md)
            require(manifest()==expected,"input or checker drift after final gate")
            state.update(status="accepted",receipt=str((batch/"gate.json").relative_to(folder)),
                         artifacts={str(p.relative_to(folder)):digest(p) for p in batch.rglob("*") if p.is_file()},
                         episodes=r["episodes"],repairs=r["repairs"],next="independent layouts, no automatic training")
            save(record,state)
            return dict(status="accepted",checks=gates,receipt=str(Path(revision)/state["receipt"]),repairs=r["repairs"])
        except BaseException as e:
            state.update(status="blocked",reason=str(e)[:1000])
            save(batch/"failure.json",state)
            save(record,state)
            raise
