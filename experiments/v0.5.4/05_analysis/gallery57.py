"""Offline paired sort_blocks review. Run python -B src/gallery57.py at the A10 project root."""
import base64
import io
import json
import math
from pathlib import Path

from PIL import Image
from measure57 import analyze


RUNS = Path("runs")
OUT = RUNS / "v054_report" / "sort.html"
NAMES = ("红", "黄", "绿")
ANCHORS = (0, 28, 56)
TICKS = (4, *range(10, 118, 10), 118)
EVIDENCE = ("held", "carry", "stable", "released", "strict")
STAGES = {
    "settle":"预热", "approach":"接近", "descend":"下降", "align":"对准", "close":"闭爪",
    "squeeze":"夹紧", "lift":"抬升", "check":"保持", "carry":"搬运", "lower":"放低",
    "pause":"停留", "open":"张爪", "free":"松开", "clear":"移开", "retreat":"撤回",
    "wait":"等待", "no_target":"未定位", "idle":"停留",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def traces(d, count):
    rows = [[] for _ in range(count)]
    with (d / "trace.jsonl").open(encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            i = r["i"]
            require(0 <= i < count and r["q"] == len(rows[i]), f"trace mismatch in {d}")
            rows[i].append(r["meta"]["active"])
    require(all(len(r) == 118 for r in rows), f"incomplete trace in {d}")
    return rows


def light(frame):
    """Describes the packet that just finished, not the next one requested."""
    tags = [NAMES[p["c"]] + "块" + STAGES[p["stage"]] for p in frame
            if p["stage"] not in ("settle", "idle", "wait")]
    return " · ".join(tags) if tags else "保持"


def evidence(r, trace):
    stop = r["reset_at"]
    limit = (int(stop)-1)//5 if stop is not None else 118
    pieces = []
    source = {p["c"]:p for p in r["pieces"]}
    require(set(source) == {0,1,2}, "expected one audit per colour")
    for c, anchor in enumerate(ANCHORS):
        raw = source[c]
        sent = [v for frame in trace[anchor+4:min(limit,anchor+58)] for v in frame if v["c"] == c]
        stages = {v["stage"] for v in sent}
        ran = bool(stages-{"no_target","settle","idle","wait"})
        skip = False if ran else True if "no_target" in stages else None
        # Post-step observations at reset are already unsafe. Preserve only
        # independently completed, pre-reset evidence windows.
        lift_end = (anchor+4)*5+115
        windows = (lift_end, lift_end+45, 590, 590, 590)
        flags = [bool(raw[k]) if (stop is None or end < stop) and raw[k] is not None else None
                 for k,end in zip(EVIDENCE,windows)]
        drift = raw.get("drift_mm")
        pieces.append(dict(flags=flags, skipped=skip,
                           drift=round(float(drift),2) if stop is None and drift is not None else None))
    frames = []
    for q in TICKS:
        tag = "预热结束" if q == 4 else "末帧" if q == 118 else light(trace[q-1])
        frames.append(dict(stage=tag if q <= limit else "已复位", valid=q <= limit))
    return dict(run=r["run"], slot=int(r["slot"]), frames=frames, pieces=pieces, stop=stop,
                native=r["native_at"], passed=r["pass_all"] if stop is None else None,
                retreat=r["retract"] if stop is None else None,
                calls=sum(int(v.get("use_intact",False)) for frame in trace[:limit] for v in frame))


def compare(a,b):
    """Rank distinct outcomes first, then native, then phase-evidence differences."""
    both = (a["passed"], b["passed"])
    outcome = ("未知" if None in both else
               "均通过" if all(both) else "仅几何通过" if both[0] else
               "仅混合通过" if both[1] else "均未通过")
    native_diff = (a["native"] is None) != (b["native"] is None)
    changes, focus = [], 118
    for c,(x,y) in enumerate(zip(a["pieces"],b["pieces"])):
        diff = [j for j,(u,v) in enumerate(zip(x["flags"],y["flags"])) if u != v]
        if x["skipped"] != y["skipped"]:
            diff.insert(0, -1)
        if diff and not changes and min(diff) < 2:
            target = ANCHORS[c]+(32 if min(diff) == 1 else 20)
            focus = min(TICKS,key=lambda q:abs(q-target))
        if diff:
            changes.append(NAMES[c]+"块")
    if a["retreat"] != b["retreat"]:
        changes.append("撤回")
    if native_diff:
        changes.append("原生条件")
    if a["stop"] != b["stop"]:
        changes.append("复位")
    priority = 0 if outcome.startswith("仅") else 1 if native_diff else 2 if changes else 3
    return dict(outcome=outcome, differences=changes, priority=priority, focus=focus)


def panel():
    groups = {}
    for b in (8,9):
        for g in (0,1):
            name = f"v054s_g{g}_{b:02}_sort"
            d = RUNS/name
            cfg = json.loads((d/"config.json").read_text(encoding="utf8"))
            j = cfg["job"]
            seeds, policy = j["seeds"], j["policy"]
            require(cfg["task"] == "sort_blocks" and j["mode"] == "sort" and j["extend"]
                    and j["packets"] == 118 and len(set(seeds)) == len(seeds) == 10
                    and tuple(policy["start"]) == ANCHORS and policy["memory"], f"unexpected design in {name}")
            trace = traces(d,len(seeds))
            method = "mixed" if policy["net"] else "geo"
            count = 0
            for r in analyze(name):
                count += 1
                slot, seed = r["slot"], int(r["seed"])
                require(r["run"] == name and r["continued"] and r["network"] == policy["net"]
                        and seeds[slot] == seed, f"score mismatch in {name}")
                group = groups.setdefault(seed,dict(seed=seed, batch=b, slot=slot, xyz={}))
                require(group["batch"] == b and group["slot"] == slot and method not in group,
                        f"duplicate or unmatched layout {seed}")
                group[method] = evidence(r,trace[slot])
                if r["reset_at"] is None or r["reset_at"] > 20:
                    group["xyz"][method] = [r["settled"][c+"_brick"] for c in ("red","yellow","green")]
            require(count == 10, f"missing trials in {name}")
    rows = list(groups.values())
    require(len(rows) == 20, "expected exactly 20 paired layouts")
    for p in rows:
        xyz = p.pop("xyz")
        p["mm"] = (round(1000*max(math.dist(a,b) for a,b in zip(xyz["geo"],xyz["mixed"])),2)
                   if len(xyz) == 2 else None)
        p.update(compare(p["geo"],p["mixed"]))
    return sorted(rows,key=lambda p:(p["priority"],-len(p["differences"]),p["seed"]))


def thumb(path, width, quality):
    raw = path.read_bytes()
    if not raw.startswith(b"\xff\xd8") or not raw.rstrip().endswith(b"\xff\xd9"):
        raise ValueError("incomplete JPEG")
    with Image.open(io.BytesIO(raw)) as im:
        im.thumbnail((width, width), Image.Resampling.LANCZOS)
        im = im.convert("RGB")
    if min(im.size) < 48 or all(hi-lo < 5 for lo,hi in im.getextrema()):
        raise ValueError("blank camera image")
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(b.getvalue()).decode("ascii")


def attach(rows, width, quality):
    count, missing = 0, []
    for p in rows:
        for item in (p["geo"],p["mixed"]):
            for q,f in zip(TICKS,item["frames"]):
                if not f["valid"]:
                    continue
                path = RUNS/item["run"]/f"{item['slot']}_{q:03}_0.jpg"
                try:
                    f["jpg"] = thumb(path,width,quality)
                    count += 1
                except (OSError,ValueError) as exc:
                    f.pop("jpg",None)
                    missing.append(f"{path} {exc}")
    require(count > 0, "no usable front-camera frames")
    return count,missing



PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>三色积木分拣 · 20 个布局的配对复核</title>
<style>
*{box-sizing:border-box}
:root{--ink:#15334b;--sub:#486174;--line:#d5e1e6;--good:#066a55;--bad:#a43c21;--sea:#096a74;--pale:#edf3f5}
body{margin:0;background:var(--pale);color:var(--ink);font:15px/1.5 "Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1340px;margin:0 auto;padding:18px 22px 38px}
header{border-radius:14px 14px 0 0;padding:20px 26px;background:var(--ink);color:white;display:flex;align-items:center;justify-content:space-between;gap:18px;flex-wrap:wrap}
.kicker{font-size:13px;letter-spacing:1.2px;color:#90e9d4}
h1{font-size:28px;line-height:1.3;margin:3px 0 4px}
header p{font-size:14px;color:#d4e7f0;margin:0}
#stats{display:flex;gap:24px}
#stats div{border-left:1px solid #557286;padding-left:20px;color:#d4e7f0;font-size:14px}
#stats b{display:block;color:white;font-size:25px}
#stats small{display:block}
.summary{padding:12px 24px;background:#fff;border-bottom:1px solid var(--line);display:flex;gap:12px 25px;flex-wrap:wrap}
.summary strong{color:var(--sea);padding-left:5px}
section,article,details{background:#fff;border:1px solid var(--line);border-radius:12px}
section{border-top:0;border-radius:0 0 12px 12px;padding:13px 22px}
button,select{border:1px solid #b2c6d1;border-radius:7px;background:white;color:var(--ink);cursor:pointer;font:inherit;padding:6px 11px}
button:hover,select:hover{background:#e4f1f3}
button:focus-visible,select:focus-visible{outline:3px solid #e2a02a;outline-offset:2px}
button:disabled{opacity:.45;cursor:default}
button[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:white}
.bar,.scoreline,.heading{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.bar>label{font-weight:600;margin-right:4px}
#layout{max-width:100%;font-weight:600}
#comparison{font-weight:600;color:var(--sea);margin-left:auto}
#intro,#packetNote{color:var(--sub);font-size:14px}
#intro{margin:8px 0 9px}
.time{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
#ticks{display:flex;flex-wrap:wrap;gap:5px}
#ticks button{font-size:14px;padding:4px 9px;min-width:39px}
#focus{font-size:14px;padding:4px 10px;color:var(--sea);border-color:#77a9ac}
#pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px;margin:14px 0}
article{overflow:hidden;border-top:4px solid var(--accent)}
.heading{padding:10px 15px 3px}
h2{font-size:20px;color:var(--accent);margin:0}
.badge{font-size:14px;padding:3px 9px;border-radius:6px;font-weight:600}
.badge:first-of-type{margin-left:auto}
.ok{color:var(--good)}.no{color:var(--bad)}.unknown{color:#685781}
.badge.ok{background:#e1f4ed}.badge.no{background:#ffede6}.badge.unknown{background:#eeebf8}
.method{padding:0 15px 9px;color:var(--sub);font-size:13px}
figure{margin:0;background:#183044}
.frame{display:grid;place-items:center;color:white;aspect-ratio:16/9;width:100%}
img{display:block;width:100%;height:100%;object-fit:contain;min-height:0}
figcaption{padding:7px 14px;color:white;display:flex;gap:12px;justify-content:space-between;font-size:14px}
figcaption span:last-child{white-space:nowrap;color:#c5dce7}
.scoreline{justify-content:space-between;padding:10px 14px;font-size:14px;color:var(--sub)}
.scoreline b{font-weight:600}
table{border-collapse:collapse;width:100%;text-align:center;font-size:14px}
th{background:#f0f5f7;color:var(--sub);font-weight:500}
td,th{padding:8px 4px;border-block:1px solid #e3eaee}
td:first-child,td:last-child{font-weight:600}
.changed{background:#fff6de;box-shadow:inset 0 -2px #edc56c}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.skip{display:block;font-size:12px;color:var(--bad)}
.source{padding:8px 14px;font-size:12px;color:var(--sub);word-break:break-word}
.note{margin:8px 0;color:var(--sub);font-size:14px}
details{padding:12px 18px}
summary{cursor:pointer;font-weight:600}
details p{margin:9px 0 2px;color:var(--sub)}
details b{color:var(--ink)}
@media(max-width:930px){main{padding:8px}header{padding:16px}#pair{gap:8px}td,th{padding:7px 2px;font-size:13px}.heading{padding:9px}#comparison{margin-left:0}}
@media(max-width:740px){#pair{grid-template-columns:minmax(0,1fr)}h1{font-size:23px}#stats{gap:14px}#stats div{padding-left:9px}section,.summary{padding:12px}#layout{max-width:68%}#ticks button{min-width:34px}.heading{gap:5px}h2{font-size:18px}}
</style></head>
<body><main>
<header><div><div class="kicker">V0.5.4　/　ISAAC SIM　/　延长回合</div>
<h1>三色积木分拣的配对复核</h1>
<p>20 个布局，每个布局两种控制方案。整局通过要求三块分别达标且双臂撤回。</p></div>
<div id="stats"></div></header>
<div class="summary" id="summary"></div>
<section>
<div class="bar"><label for="layout">布局</label><button id="prev" aria-label="上一布局">‹</button>
<select id="layout"></select><button id="next" aria-label="下一布局">›</button>
<button id="filter" aria-pressed="false">只看有差异的布局</button>
<span id="comparison" aria-live="polite"></span></div>
<div id="intro"></div>
<div class="time"><b>观测包</b><div id="ticks" role="group" aria-label="两组同步选帧"></div>
<button id="focus">查看差异时段</button><span id="packetNote"></span></div>
</section>
<div id="pair"></div>
<p class="note">淡黄色标出两组判定不同的项目。切换包号只改变前视画面与动作阶段，表格始终汇总本局完整证据。跳过表示控制器未取得有效目标，未知表示证据不完整。</p>
<details open><summary>如何解读这两组结果</summary>
<p><b>控制范围</b>　两组都按红、黄、绿的顺序启动，技能时间可重叠。混合组只在红、绿两块的右臂拾取中调用 INTACT，同时包含重新定位和边缘修正。黄块用左臂几何拾取，搬运、放置和撤回都由几何控制。差异不能单独归因于 Actor。</p>
<p><b>延长回合</b>　原生条件首次满足后仍继续动作。三块相对各自色纸的 XYZ 绝对偏差分别小于 80、120、40 毫米，速度小于 0.5 米/秒时触发。表中显示首次触发的物理步。原生条件与整局扩展判据分别记录，未包含原版早停复跑。</p>
<p><b>拾取与搬运</b>　目标中心比第 20 步高至少 20 毫米，距指定夹持点小于 40 毫米。在拾取的 115 步和搬运的 45 步内各自连续满足至少 15 步。该证据不能保证全程夹稳，偏心夹持也可能越过距离阈值。</p>
<p><b>放稳、释放、撤回</b>　末 25 步目标均满足对应位置和速度条件，根位置最大两点距离不超过 5 毫米。同期执行臂开度大于 4，夹持点不再靠近目标。单块要求四项都通过。双臂末端最后 10 步均在各自初始位置 50 毫米内才记撤回。</p>
<p><b>记录边界</b>　仅包含 08、09 两批的 20 对指定布局。两组同种子同槽，落稳位置可能不同。每包 5 个物理步，图注取刚执行的包。提前复位后不显示后续画面，未完整观测的窗口和整局判据记为未知。缺图不以邻帧代替。差异按整局、原生是否触发、逐项证据、跳过与复位判断，触发时间或位移的细微差别不单独计入。</p>
</details>
<noscript>请用支持 JavaScript 的浏览器打开此离线文件。</noscript>
</main><script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const $ = id => document.getElementById(id);
const {rows,ticks}=JSON.parse($('data').textContent);
const names=['红','黄','绿'], colors=['#c44431','#d39b16','#178262'];
const sc=v=>v==null?'unknown':v?'ok':'no';
const word=v=>v==null?'未知':v?'通过':'未过';
const change=(a,b)=>a===b?'':' changed';
let index=0, q=118, onlyDiff=false;
function setup(){
  $('stats').innerHTML=['geo','mixed'].map((m,i)=>{
    let n=rows.filter(p=>p[m].passed===true).length,u=rows.filter(p=>p[m].passed==null).length;
    return `<div>${i?'混合':'几何'}通过<b>${n} / ${rows.length}</b><small>未知 ${u} 局</small></div>`;
  }).join('');
  $('summary').innerHTML=['仅几何通过','仅混合通过','均通过','均未通过','未知'].map(s=>
    `<span>${s}<strong>${rows.filter(p=>p.outcome===s).length}</strong></span>`).join('');
  $('ticks').innerHTML=ticks.map(v=>`<button data-q="${v}" title="第 ${v} 包">${v===118?'118 末帧':v}</button>`).join('');
  $('ticks').onclick=e=>{if(e.target.dataset.q)showTime(Number(e.target.dataset.q))};
  $('prev').onclick=()=>turn(-1);
  $('next').onclick=()=>turn(1);
  $('focus').onclick=()=>showTime(rows[index].focus);
  $('layout').onchange=()=>{index=Number($('layout').value);showPair()};
  $('filter').disabled=!rows.some(r=>r.differences.length);
  $('filter').onclick=()=>{onlyDiff=!onlyDiff; options()};
  options();
}
function options(){
  let ids=rows.map((r,i)=>i).filter(i=>!onlyDiff||rows[i].differences.length);
  if(!ids.includes(index))index=ids[0];
  $('filter').setAttribute('aria-pressed',String(onlyDiff));
  $('layout').innerHTML=ids.map((i,k)=>`<option value="${i}">${k+1}/${ids.length}　${rows[i].seed} · ${rows[i].outcome}</option>`).join('');
  $('layout').value=String(index);
  $('prev').disabled=$('next').disabled=ids.length<2;
  showPair();
}
function turn(offset){
  const menu=$('layout');
  menu.selectedIndex=(menu.selectedIndex+offset+menu.length)%menu.length;
  index=Number(menu.value);showPair();
}
function card(p,key){
  const mix=key==='mixed', a=p[key], b=p[mix?'geo':'mixed'];
  const native=a.native==null?(a.stop?'复位前未触发':'未触发'):`第 ${a.native} 步`;
  const stamp=a.stop?`第 ${a.stop} 步复位`:'未复位';
  const cells=a.pieces.map((r,c)=>{
    const other=b.pieces[c];
    const skip=r.skipped==null?'<small class="skip">启动未知</small>':r.skipped?'<small class="skip">跳过</small>':'';
    const flags=r.flags.map((v,k)=>`<td class="${sc(v)}${change(v,other.flags[k])}">${word(v)}</td>`);
    return `<tr><td class="${change(r.skipped,other.skipped)}"><span class="dot" style="background:${colors[c]}"></span>${names[c]}块${skip}</td>
      ${flags.slice(0,4).join('')}<td>${r.drift==null?'未知':r.drift.toFixed(2)}</td>${flags[4]}</tr>`;
  }).join('');
  return `<article style="--accent:${mix?'#076e62':'#2c5984'}">
    <div class="heading"><h2>${mix?'混合控制':'几何控制'}</h2>
    <span class="badge ${sc(a.passed)}">整局${word(a.passed)}</span>
    <span class="badge ${sc(a.retreat)}">撤回${word(a.retreat)}</span></div>
    <div class="method">${mix?'右臂红绿拾取使用 INTACT 与修正器 · 本局调用 '+a.calls+' 包':'双臂均按几何目标执行拾取、搬运与放置'}</div>
    <figure><div id="${key}image" class="frame"></div><figcaption><span id="${key}phase"></span><span>前视 · <span id="${key}q"></span></span></figcaption></figure>
    <div class="scoreline"><span class="${change(a.native!=null,b.native!=null)}">原生条件　<b>${native}</b></span><span class="${change(a.stop,b.stop)}">${stamp}</span></div>
    <table><thead><tr><th>目标</th><th>拾取</th><th>搬运</th><th>放稳</th><th>释放</th><th>漂移 mm</th><th>单块</th></tr></thead><tbody>${cells}</tbody></table>
    <div class="source">来源　${a.run}　/　槽 ${a.slot}</div></article>`;
}
function showPair(){
  const p=rows[index];
  $('comparison').textContent=p.outcome+'　·　'+(p.differences.length?'差异在'+p.differences.join('、'):'各项判定一致');
  $('intro').textContent='第 4 包三块积木的最大初始位置差为'+(p.mm==null?'未知':p.mm.toFixed(2)+' 毫米')+'。可用左右方向键同步切换画面。';
  $('pair').innerHTML=card(p,'geo')+card(p,'mixed');
  $('focus').disabled=!p.differences.length;
  showTime(q);
}
function showTime(value){
  q=value;
  for(const button of $('ticks').children)button.setAttribute('aria-pressed',String(Number(button.dataset.q)===q));
  $('packetNote').textContent=`第 ${5*q} 步`;
  for(const m of ['geo','mixed']){
    const f=rows[index][m].frames[ticks.indexOf(q)], host=$(m+'image');
    host.textContent='';
    if(f.jpg){
      const photo=new Image();
      photo.alt=`布局 ${rows[index].seed} · ${m==='geo'?'几何':'混合'} · 第 ${q} 包前视画面`;
      photo.src='data:image/jpeg;base64,'+f.jpg;
      host.appendChild(photo);
    }else host.textContent=f.valid?'原图缺失或无法解码':'本局已结束，不展示复位后的画面';
    $(m+'phase').textContent=f.stage;
    $(m+'q').textContent=`第 ${q} 包`;
  }
}
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='SELECT'||e.ctrlKey||e.altKey||e.metaKey)return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
    e.preventDefault();
    showTime(ticks[Math.min(ticks.length-1,Math.max(0,ticks.indexOf(q)+(e.key==='ArrowLeft'?-1:1)))]);
  }
});
setup();
</script></body></html>"""


def build(rows):
    for width,quality in ((600,76),(530,70),(480,64),(420,60),(350,52)):
        count, missing = attach(rows,width,quality)
        data = json.dumps(dict(rows=rows,ticks=TICKS),ensure_ascii=False,allow_nan=False,
                          separators=(",",":")).replace("<","\\u003c")
        html = PAGE.replace("__DATA__",data).encode("utf8")
        if len(html) < 12_000_000:
            break
    print(f"{count} images, width {width}, quality {quality}, {len(html)/1e6:.2f} MB")
    for warning in missing:
        print("missing",warning)
    return html


def main():
    rows = panel()
    html = build(rows)
    OUT.parent.mkdir(exist_ok=True,parents=True)
    OUT.write_bytes(html)
    print(OUT, "first",rows[0]["seed"],rows[0]["outcome"],
          "different",sum(bool(p["differences"]) for p in rows))


if __name__ == "__main__":
    main()
