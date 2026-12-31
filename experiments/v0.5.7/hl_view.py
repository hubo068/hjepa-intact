"""Build the offline V0.5.7 comparison page from sealed local exports only.

From the checkout root, run python -B -m experiments hl_view.py.
The generator copies front-camera JPEG bytes unchanged. It never executes a
policy, extracts arbitrary ZIP entries, or reassigns a missing episode.
"""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile


BASE = Path(__file__).resolve().parents[2] / "results" / "v057"
KEYS = tuple("v057_hl_" + k for k in ("a", "b", "c", "pair"))
TICKS = [4, *range(10, 118, 10), 118]
COLORS = ("red", "yellow", "green")


def require(condition, context):
    if not condition:
        raise ValueError(f"证据缺失或不一致 · {context}")


def digest(data):
    return sha256(data).hexdigest()


def output(archive, state, stage, name):
    receipt = state["accepted"][stage]
    member = f"{receipt['path']}/out/{name}"
    raw = archive.read(member)
    require(digest(raw) == receipt["hashes"][name], member)
    return raw


def records(archive, key, prior):
    """Bind the displayed rows and files to the same completed run."""
    require(len(archive.namelist()) == len(set(archive.namelist())), f"{key} 重复文件")
    manifest = archive.read("plan.json")
    plan = json.loads(manifest)["plan"]
    campaign = plan["campaign"]
    state = json.loads(archive.read("state.json"))
    fingerprint = digest(manifest)
    require(plan["run_id"] == state["run_id"] == key and state["status"] == "done"
            and state["plan_sha256"] == fingerprint and campaign["previous"] == prior
            and state["events_sha256"] == digest(archive.read("events.json")), key)
    stages = {"unit", "pilot", "fit", "evaluate", "verify"}
    require(set(state["accepted"]) == stages, f"{key} 阶段")
    for stage, record in state["accepted"].items():
        path = f"attempts/{stage}/1"
        receipt = json.loads(archive.read(f"{path}/receipt.json"))
        require(record["path"] == receipt["attempt"] == path and receipt["plan"] == fingerprint
                and receipt["result"] == "accepted" and receipt["hashes"] == record["hashes"], path)
    result = json.loads(output(archive, state, "verify", "result.json"))
    require(result["plan"] == fingerprint and result["stage"] == "verify", f"{key} 评分")
    proof = result["result"]
    require(proof["success"] == sum(r["event"] for r in proof["rows"])
            and len(proof["rows"]) == plan["budget"]["episodes"], f"{key} 分母")
    require(json.loads(output(archive, state, "fit", "schedule.json")) == campaign["jobs"],
            f"{key} 分组")
    return fingerprint, campaign, state, proof


def front(archive, state, panel, slot, q):
    """Use a content address, never a ZIP member name, as the file destination."""
    name = f"{panel}/{slot}_{q:03}_0.jpg"
    image = output(archive, state, "evaluate", name)
    require(image.startswith(b"\xff\xd8") and image.endswith(b"\xff\xd9"), name)
    fingerprint = digest(image)
    target = BASE / "frames" / f"{fingerprint}.jpg"
    require(target.resolve() == target, target)
    if not target.exists():
        with target.open("xb") as stream:
            stream.write(image)
    require(digest(target.read_bytes()) == fingerprint, target)
    return "frames/" + target.name


def episode(row):
    pieces = [row["pieces"][c] for c in COLORS]
    flags = [row[k] for k in ("event", "passed", "native", "home")]
    for p in pieces:
        flags.extend(p[k] for k in ("target", "event", "passed", "stable", "released"))
    require(all(type(x) is bool for x in flags), row["seed"])
    for key, limit in (("overlap_steps", 570), ("edit_steps", 570), ("edit_fifth_steps", 114)):
        require(type(row[key]) is int and 0 <= row[key] <= limit, key)
    for p in pieces:
        require(type(p["event_steps"]) is int and 0 <= p["event_steps"] <= 570
                and type(p["progress_mm"]) in (float, int) and isfinite(p["progress_mm"])
                and p["event"] == (p["event_steps"] >= 30 and p["progress_mm"] >= 20), row["seed"])
    count = sum(p["passed"] for p in pieces)
    require(all(p["passed"] == (p["stable"] and p["released"]) for p in pieces)
            and row["count"] == count and row["passed"] == (count == 3 and row["home"])
            and row["event"] == (row["passed"] and all(p["event"] for p in pieces)
                                 and row["overlap_steps"] == 0), row["seed"])
    fields = ("target", "event", "event_steps", "progress_mm", "stable", "released")
    return dict(event=row["event"], native=row["native"], home=row["home"], count=count,
                overlap=row["overlap_steps"], edits=row["edit_steps"], fifth=row["edit_fifth_steps"],
                pieces=[{k: p[k] for k in fields} for p in pieces])


def collect():
    prior, captures, initial = {}, {}, {}
    protocol = None
    partitions = {}
    for idx, key in enumerate(KEYS):
        path = BASE / f"{key}.zip"
        if not path.exists():
            break  # Show the contiguous development prefix only.
        require(path.resolve() == path, path)
        with ZipFile(path) as archive:
            sha, campaign, state, proof = records(archive, key, prior)
            prior[key] = sha
            if protocol is None:
                protocol = campaign["protocol"]
                seeds = protocol["dev"] + protocol["heldout"]
                require(protocol["study"] == "v057_hl" and protocol["primary"] == "score65.event"
                        and len(protocol["dev"]) == 10 and len(seeds) == len(set(seeds)) == 30
                        and all(type(s) is int for s in seeds), "开发与留出分区")
            require(campaign["protocol"] == protocol, f"{key} 方案")
            section = "heldout" if idx == 3 else "dev"
            roots = protocol[section]
            groups = partitions.setdefault(section, {})
            if idx == 3:
                dev = partitions["dev"]

                def quality(v):
                    return (sum(r["event"] for r in dev[v]), sum(r["count"] for r in dev[v]))

                variants = ("A", max(("B", "C"), key=quality))
            else:
                variants = ("ABC"[idx],)
            for v in variants:
                groups[v] = []
            rows = iter(proof["rows"])
            for job in campaign["jobs"]:
                panel, seeds = job["name"], job["seeds"]
                require(len(seeds) == len(set(seeds)) == 10 and set(seeds) <= set(roots), panel)
                cfg = json.loads(output(archive, state, "evaluate", panel + "/config.json"))["job"]
                require(cfg["name"] == panel and cfg["seeds"] == seeds and cfg["mode"] == job["mode"], panel)
                if job["mode"] == "capture":
                    require(panel not in captures and set(seeds).isdisjoint(initial), panel)
                    captures[panel] = (seeds, proof["prefixes"][panel])
                    for i, seed in enumerate(seeds):
                        initial[seed] = front(archive, state, panel, i, 4)
                    continue
                anchor, v = job["anchor"], job["variant"]
                require(job["mode"] == "sort" and cfg["variant"] == v and v in variants
                        and captures[anchor] == (seeds, proof["prefixes"][anchor]), panel)
                for field, filename in (("state_sha", "state.npz"), ("fork_sha", "fork.npz"),
                                        ("tx_sha", "tx62.npz")):
                    require(cfg[field] == captures[anchor][1][filename], panel)
                for i, seed in enumerate(seeds):
                    row = next(rows, None)
                    require(row and (row["variant"], row["panel"], row["seed"]) == (v, panel, seed)
                            and seed == roots[len(groups[v])], f"{panel} · {seed}")
                    frames = [initial[seed]] + [front(archive, state, panel, i, q) for q in TICKS[1:]]
                    groups[v].append(dict(seed=seed, frames=frames, **episode(row)))
            require(next(rows, None) is None and all(len(groups[v]) == len(roots) for v in variants), key)
    require(prior, "未找到开发 A 的完整导出包")
    return dict(parts=partitions, ticks=TICKS, plans=prior)


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>三色积木分拣 · 逐局复核</title>
<style>
:root{--ink:#172f35;--muted:#526970;--paper:#f4f6f5;--line:#d8e0de;--teal:#00695e;--fail:#a43e26;
 --pale:#e6f4ef;--peach:#fff0e8;font:15px/1.55 "Microsoft YaHei UI","PingFang SC",system-ui,sans-serif;
 color:var(--ink);background:var(--paper);font-variant-numeric:tabular-nums}
*{box-sizing:border-box}body,h1,h2,p,figure{margin:0}h1{font-size:clamp(23px,3vw,32px);letter-spacing:.03em}
h2{font-size:17px}p,small,summary{color:var(--muted)}small{font-size:13px}button,select{font:inherit;color:inherit;
 border:1px solid var(--line);background:white;border-radius:7px;cursor:pointer;min-height:35px;padding:4px 10px}
button:hover,select:hover{border-color:var(--teal)}:focus-visible{outline:3px solid #db921b;outline-offset:2px}
button:disabled{opacity:.55;cursor:default}button[aria-pressed=true]{color:white;background:var(--teal);border-color:var(--teal)}
.wrap{max-width:1460px;margin:auto;padding:0 clamp(14px,3vw,44px)}header{background:#162f35;color:white}
header .wrap{padding-block:21px;display:flex;align-items:center;justify-content:space-between;gap:18px;flex-wrap:wrap}
header p{color:#badbd4;font-size:13px;margin-bottom:3px;letter-spacing:.08em}header button{background:#23434b;
 color:white;border-color:#52727a}header button[aria-pressed=true]{background:#c0f3df;color:#103f38}
.flex{display:flex;align-items:center;gap:9px;flex-wrap:wrap}.apart{justify-content:space-between}
#overview{padding:17px 0 10px;gap:13px 24px}#overview strong{font-size:21px;margin-left:6px;letter-spacing:.02em}
#context{font-size:14px;margin-bottom:16px}.workspace{display:grid;grid-template-columns:224px minmax(0,1fr);gap:18px;align-items:start}
aside,.camera,.controls,details{background:white;border-radius:12px;border:1px solid var(--line);overflow:hidden}
aside{padding:13px 10px}aside h2{margin:0 5px}#matrix{display:grid;gap:3px;margin:9px 0}
.row{display:grid;align-items:center;grid-template-columns:1fr repeat(var(--cols),32px);font-size:13px;
 width:100%;text-align:center;padding:4px 7px;min-height:30px;border:1px solid transparent}
.row b{text-align:left;font:14px ui-monospace,Consolas,monospace}.row.head{font-weight:600;color:var(--muted)}
.row[aria-pressed=true]{background:var(--pale);border-color:var(--teal);color:var(--ink)}
.good{color:var(--teal)}.bad{color:var(--fail)}.row span{font-weight:700}aside small{display:block;padding:0 5px}
.controls{padding:13px 16px;margin-bottom:14px}.controls select{font-size:14px}
#time{display:grid;grid-template-columns:repeat(13,minmax(0,1fr));gap:5px;margin:12px 0 6px}
#time button{padding:4px 0;font-size:14px}#clock{font-size:14px;color:var(--muted)}
#cards{display:grid;gap:13px;grid-template-columns:repeat(var(--cols),minmax(0,1fr))}
.camera{padding-bottom:12px}.camera .bar{padding:10px 13px}.badge{font-size:13px;font-weight:600;
 border-radius:6px;padding:3px 8px}.badge.good{background:var(--pale)}.badge.bad{background:var(--peach)}
.camera a{display:block;background:#162f35}.camera img{display:block;width:100%;height:auto;color:white;object-fit:contain;
 max-height:410px;cursor:zoom-in}.caption{font-size:13px;padding:9px 12px 2px;line-height:1.7}
table{width:100%;border-collapse:collapse;font-size:14px;text-align:center}
td,th{padding:8px 1px;border-bottom:1px solid #edf0ee}th{font-weight:500;color:var(--muted);font-size:13px}td{font-weight:600}
td:first-child{white-space:nowrap}td small{display:block;font-size:12px;font-weight:400}
.dot{display:inline-block;height:9px;width:9px;margin-right:5px;border-radius:3px}.red{background:#c94c40}
.yellow{background:#dfa311}.green{background:#199978}.note{padding:10px 12px 0;font-size:14px}
.trigger{background:none;border:0;font-size:13px;color:var(--teal);padding:0;min-height:30px}
details{margin:16px 0 24px;padding:13px 16px;font-size:14px}summary{cursor:pointer;color:var(--ink);font-weight:600}
details p{margin-top:9px;max-width:92ch}code{font-size:13px;overflow-wrap:anywhere}
#problem{background:var(--peach);padding:12px;margin-top:10px;color:var(--fail)}
@media(max-width:1110px){.workspace{grid-template-columns:1fr}aside{order:2}#matrix{grid-template-columns:repeat(auto-fit,minmax(195px,1fr))}
 .head{display:none}.row{background:var(--paper)}}
@media(max-width:830px){#cards{grid-template-columns:1fr}#time{grid-template-columns:repeat(7,minmax(0,1fr))}
 .camera img{max-height:none}header .wrap{padding-block:16px}.controls{padding:12px}.workspace{gap:12px}}
</style>
</head>
<body>
<header><div class="wrap">
<div><p>MANIPARENA　/　ISAAC SIM　·　V0.5.7</p><h1>三色积木分拣 · 逐局复核</h1></div>
<nav class="flex" aria-label="样本分区"><button id="dev">开发集</button><button id="heldout">留出集</button></nav>
</div></header>
<main class="wrap">
<noscript>请允许本地 JavaScript，以便在本页切换原始记录。</noscript>
<div id="problem" role="alert" hidden></div>
<div id="overview" class="flex"></div><p id="context"></p>
<div class="workspace">
<aside><h2>全部布局</h2><div id="matrix"></div><small id="legend"></small></aside>
<section aria-label="同一布局的前视相机和各版本评分">
<div class="controls">
<div class="flex apart">
<div class="flex"><label for="root">布局</label><select id="root"></select>
<button id="previous" aria-label="上一布局">←</button><button id="next" aria-label="下一布局">→</button></div>
<button id="failure" class="trigger">下一例失败</button></div>
<div id="time" aria-label="相机记录点"></div>
<div class="flex apart"><strong id="clock"></strong><small>前视原图可点开查看。评分始终取自完整一局。</small></div>
</div>
<div id="cards" aria-live="polite"></div>
</section>
</div>
<details><summary>整局通过需要哪些物理证据？</summary>
<p>每局 118 个动作包，每包 5 步，每步双臂共 14 维，频率为 30 Hz。前 20 步是同一布局的共同起点，后 570 步由各版本控制。q4 是第 20 步后的共同画面，q118 是第 590 步后的末帧。图片为仿真相机抽帧，评分逐步读取物体和机械臂反馈。</p>
<p>有目标表示派工时程序同时找到积木和目标纸，不能证明定位准确。红块和绿块由右臂搬运，黄块由左臂搬运。红块对应粉色纸，另外两块对应同色纸。</p>
<p>搬运要求积木中心抬升至少 20 毫米、距夹爪工具中心小于 40 毫米，夹爪开度小于 3.2。起始连续 5 步还需距离小于 25 毫米，手与块的相对位移不超过 8 毫米。自这 5 步起连续保持至少 30 步，且在同一段内向第 20 步的目标纸水平靠近至少 20 毫米。红、绿两段有效搬运不能重叠。表中时长与进展取评分器所选的连续区间。</p>
<p>末 25 步，积木相对目标纸的三个坐标偏差须分别小于 80、120、40 毫米，速度小于 0.5 米/秒，区间最大漂移不超过 5 毫米。夹爪应张开至大于 4，工具中心与积木中心相距至少 40 毫米。放稳与松开均满足才计为放置通过。</p>
<p>三个积木均需搬运并放置通过，且最后 10 步两腕距各自初始位置均不超过 50 毫米。环境一度命中只记录原判据，命中后继续运行至整局结束。表中整局通过按 score65.event 判定。这里是扩展时长的 Isaac 仿真，未做真机验证。</p>
<p>安全修正统计后 570 步中请求与实发有任一维差异超过 10⁻⁶ 的步数，另列每包第 5 步的修正数。</p>
<div id="sources"></div>
</details>
</main>
<script type="application/json" id="source">__DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const {parts,ticks,plans} = JSON.parse($("source").textContent);
const titles = ["红块","黄块","绿块"], colors = ["red","yellow","green"];
const names = {dev:"开发集", heldout:"留出集"};
let groups, versions, count, position = 0, tick = ticks.length-1;
const result = yes => yes ? "通过" : "未通过";
const mark = yes => yes ? '<span class="good">✓</span>' : '<span class="bad">×</span>';
const at = (v,i) => groups[v][i];
const fails = i => versions.some(v=>!at(v,i).event);
const indexList = () => Array.from({length:count}, (_,i)=>i);
const pressed = (button, value) => button.setAttribute("aria-pressed", String(value));
function partition(part) {
  groups = parts[part];
  versions = Object.keys(groups);
  count = groups.A.length;
  document.documentElement.style.setProperty("--cols",versions.length);
  for(const k of Object.keys(names)){
    $(k).disabled = !parts[k];
    $(k).textContent = names[k] + (parts[k] ? " · "+parts[k].A.length+" 个布局" : " · 暂无完整记录");
    pressed($(k),k===part);
  }
  $("overview").innerHTML = "<h2>整局通过</h2>" + versions.map(v=>
    `<span>版本 ${v}<strong>${groups[v].filter(r=>r.event).length} / ${count}</strong></span>`).join("");
  if(part==="heldout"){
    const candidate = versions[1];
    const gained = indexList().filter(i=>!at("A",i).event && at(candidate,i).event).length;
    const lost = indexList().filter(i=>at("A",i).event && !at(candidate,i).event).length;
    $("context").textContent = `开发集选定版本 ${candidate}。相对 A，留出集新增通过 ${gained} 局，失去 ${lost} 局，其余 ${count-gained-lost} 局结果相同。`;
  } else {
    $("context").textContent = "开发集用于修订规则和选版。按整局通过数、放置通过的总块数依次比较 B 与 C，同分选 B。"
      + (parts.heldout ? "" : "目前仅展示连续完成并取回的开发记录。");
  }
  $("root").innerHTML = groups.A.map((r,i)=>`<option value="${i}">${i+1} / ${count}　·　${r.seed}</option>`).join("");
  $("matrix").innerHTML = '<div class="row head"><b>布局种子</b>'+versions.map(v=>"<span>"+v+"</span>").join("")+"</div>"
    + groups.A.map((r,i)=>`<button class="row" data-i="${i}" aria-label="布局 ${r.seed}，${versions.map(v=>v+result(at(v,i).event)).join("，")}">
      <b>${r.seed}</b>${versions.map(v=>mark(at(v,i).event)).join("")}</button>`).join("");
  $("legend").textContent = versions.join("、")+" 依次显示。✓ 通过，× 未通过。按冻结顺序保留全部布局。";
  $("matrix").querySelectorAll("button").forEach(b=>b.onclick=()=>choose(+b.dataset.i));
  choose(0);
}
function describe(r) {
  const missing=[];
  for(const [key,reason] of [["event","搬运未通过"],["stable","未放稳"],["released","松开未通过"]]){
    const blocks=titles.filter((_,i)=>!r.pieces[i][key]);
    if(blocks.length) missing.push(blocks.join("、")+reason);
  }
  if(!r.home) missing.push("双臂回位未通过");
  if(r.overlap) missing.push("红绿搬运重叠 "+r.overlap+" 步");
  return missing.join("。") || "三个积木均完成搬运、放置与松开，双臂回位。";
}
function card(v) {
  const r=at(v,position);
  const body=r.pieces.map((p,i)=>`<tr><td><i class="dot ${colors[i]}"></i>${titles[i]}</td>
    <td>${mark(p.target)}</td><td>${mark(p.event)}<small>${p.event_steps} 步 · ${p.progress_mm.toFixed(1)} mm</small></td>
    <td>${mark(p.stable)}</td><td>${mark(p.released)}</td></tr>`).join("");
  return `<article class="camera">
    <div class="bar flex apart"><h2>版本 ${v}</h2><span class="badge ${r.event?"good":"bad"}">整局${result(r.event)}</span></div>
    <a target="_blank" rel="noopener"><img alt=""></a>
    <p class="caption">放置通过 ${r.count}/3　·　双臂回位 ${mark(r.home)}　·　环境曾命中 ${mark(r.native)}</p>
    <table aria-label="版本 ${v} 物理评分"><thead><tr><th>积木</th><th>有目标</th><th>搬运</th><th>放稳</th><th>松开</th></tr></thead>
    <tbody>${body}</tbody></table>
    <div class="note"><div class="${r.event?"good":"bad"}">${describe(r)}</div>
    <small>安全修正 ${r.edits}/570 步，包内第 5 步 ${r.fifth}/114</small></div></article>`;
}
function choose(i) {
  position=(i+count)%count;
  $("root").value=position;
  $("matrix").querySelectorAll("button").forEach(b=>pressed(b,+b.dataset.i===position));
  const others=indexList().map(d=>(position+d+1)%count).filter(fails);
  $("failure").disabled=!others.length;
  $("failure").textContent=others.length ? "查看有失败的布局 · "+others.length+" 个 →" : "本分区无失败";
  $("failure").onclick=()=>choose(others[0]);
  $("cards").innerHTML=versions.map(card).join("");
  show(tick);
}
function show(index) {
  tick=index;
  const q=ticks[index], step=5*q;
  $("clock").textContent=`q${q}　·　第 ${step} 步　·　${(step/30).toFixed(2)} 秒`+(q===4?"　共同起点":q===118?"　末帧":"");
  $("time").querySelectorAll("button").forEach((b,i)=>pressed(b,index===i));
  $("cards").querySelectorAll("img").forEach((img,i)=>{
    const v=versions[i], r=at(v,position), src=r.frames[index];
    img.alt=`版本 ${v}，布局 ${r.seed}，第 ${step} 步后前视相机原图`;
    img.onerror=()=>{ $("problem").hidden=false; $("problem").textContent="相机原图缺失或无法打开，请核对 "+src; };
    img.parentNode.href=src;
    img.src=src;
  });
}
$("time").innerHTML=ticks.map(q=>`<button title="第 ${q*5} 步后">${q===4?"起点":q===118?"末帧":"q"+q}</button>`).join("");
$("time").querySelectorAll("button").forEach((b,i)=>b.onclick=()=>show(i));
$("previous").onclick=()=>choose(position-1);
$("next").onclick=()=>choose(position+1);
$("root").onchange=e=>choose(+e.target.value);
for(const k of Object.keys(names)) $(k).onclick=()=>partition(k);
$("sources").innerHTML=Object.entries(plans).map(([id,hash])=>`<p>${id}.zip　冻结方案 SHA-256<br><code>${hash}</code></p>`).join("");
partition(parts.heldout?"heldout":"dev");
</script>
</body>
</html>
"""


def main():
    require(BASE.is_dir() and BASE.resolve() == BASE, BASE)
    frames = BASE / "frames"
    require(frames.resolve() == frames, frames)
    frames.mkdir(exist_ok=True)
    data = collect()
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    html = PAGE.replace("__DATA__", payload.replace("<", r"\u003c"))
    dest = BASE / "index.html"
    require(dest.resolve() == dest, dest)
    with NamedTemporaryFile("w", dir=BASE, encoding="utf-8", delete=False, suffix=".part") as tmp:
        tmp.write(html)
    Path(tmp.name).replace(dest)
    print(dest, {k: {v: len(rows) for v, rows in part.items()} for k, part in data["parts"].items()})


if __name__ == "__main__":
    main()
