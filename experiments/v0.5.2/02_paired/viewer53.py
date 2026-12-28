"""V0.5.2 paired pickup report. Run after audit53.py and film53.py.

Inputs are read only after simulation. The generated HTML carries the entire
audited JSON and H.264 recording so it can be opened without a server.
"""
import base64
import json
from PIL import Image, ImageDraw
from film53 import OUT, font, read

ORDER = {
    "Full": ("联合微调", "在原有技能头与 INTACT Actor 上联合微调，动作位置相对视觉估计的目标中心。"),
    "Head": ("只调条件头", "更新技能条件头及任务特征投影，保持 Actor 冻结。"),
    "BC": ("行为克隆", "直接用行为克隆预测动作，作为同任务低层对照。"),
    "Random": ("随机初始化 Actor", "只将 Actor 换成同结构随机初始化，再与技能头联合训练。"),
    "Abs": ("绝对坐标", "使用固定原点表达夹持点坐标。Full 采用相对视觉目标中心的坐标。两组都能看到目标。"),
    "One": ("每布局一种颜色", "各训练布局交替只用红或绿的一种示范，优化步数相同。"),
    "Guard": ("闭合与保持保护", "使用 Full 权重，另加基于观测的闭合门控与保持保护。"),
    "Swap": ("对调目标", "给 Full 的指令中把红绿对调，仍按原要求评分。"),
    "Old": ("原 T3 双臂输出", "使用上轮 T3 权重，双臂都可运动。任务指定右臂，仍只按右臂评分。"),
    "Geo": ("几何控制", "由几何控制器生成抓取动作，作为工程参照。"),
}
PAIRS = ["Full-Head", "Full-BC", "Full-Random", "Full-Abs", "Full-One",
         "Guard-Full", "Full-Swap", "Full-Old"]


def data():
    scores = json.loads(read(OUT/"scores.json"))
    seeds = json.loads(read("logs/v052p_plan.json"))["split"]["test"]
    if (scores["layouts"] != 20 or len(set(seeds)) != len(seeds) or len(seeds) != 20
            or scores["n"] != 400 or len(scores["rows"]) != 400
            or set(scores["summary"]) != set(ORDER) or set(scores["effects"]) != set(PAIRS)):
        raise ValueError("Incomplete paired pickup audit")
    by_key = {(r["label"],r["seed"],r["color"]):r for r in scores["rows"]}
    for k, s in scores["summary"].items():
        trials = [by_key[k,z,c] for z in seeds for c in (0,2)]
        both = sum(by_key[k,z,0]["success"] and by_key[k,z,2]["success"] for z in seeds)
        if (s["n"] != 40 or s["layouts"] != 20 or s["red"]+s["green"] != s["wins"]
                or s["both"] != both or not 0 <= s["final"] <= s["wins"] <= 40
                or any(s[f] != sum(r[a] for r in trials)
                       for f,a in [("wins","success"),("wrong","wrong"),("final","final")])):
            raise ValueError("Counts do not match audited trials: "+k)
    return scores, seeds


def figure(report):
    """Synchronized scales; denominators appear in both headers and cell labels."""
    w,h = 1860,1230
    canvas = Image.new("RGB",(w*2,h*2),"#f1f5f8")
    d = ImageDraw.Draw(canvas)
    ink, grey, teal, navy = "#123048","#4b6277","#007565","#15324c"
    def txt(x,y,label,n=25,c=ink,a="lm"):
        d.text((x*2,y*2),label,font=font(2*n),fill=c,anchor=a)
    def rect(x,y,X,Y,color):
        d.rectangle((x*2,y*2,X*2,Y*2),fill=color)
    def bar(x,y,n,cap,col):
        rect(x,y-8,x+169,y+8,"#dbe5eb")
        if n:
            rect(x,y-8,x+169*n/cap,y+8,col)
        txt(x+255,y,str(n)+"/"+str(cap),25,ink,"rm")
    rect(0,0,w,145,navy)
    txt(48,46,"指定红块或绿块，哪种方案能稳定抓对？",42,"white")
    txt(49,104,"A10   /   官方 sort_blocks 仿真     ·     20 个预筛新布局，每个布局两次独立复位     ·     每组 40 次指定抓取",25,"#d2e2ec")
    txt(1808,51,"V0.5.2   /   补充消融",29,"#8de4d4","rm")
    for x,t,b in [(49,"方案","各组使用相同的测试布局"),(477,"稳定抓对","目标独占稳定 15 步"),
                  (774,"末次仍持有","抓对且第 135 步仍持有"),(1082,"红绿都抓对","同一布局两次都成功")]:
        txt(x,187,t,27)
        txt(x,224,b,21,grey)
    for x,t,b in [(1441,"红块","20 次"),(1582,"绿块","20 次"),(1730,"错色","40 次")]:
        txt(x,187,t,26,ink,"mm")
        txt(x,224,b,21,grey,"mm")
    for i,(k,(name,_)) in enumerate(ORDER.items()):
        y = 282+i*74
        s = report["summary"][k]
        rect(30,y-34,w-30,y+34,"#dbf1ec" if k=="Full" else "#e5edf2" if k in ("Geo","Old") else "#ffffff")
        txt(49,y,k,26,teal if k=="Full" else ink)
        txt(184,y,name,24)
        bar(477,y,s["wins"],40,teal)
        bar(774,y,s["final"],40,"#3c6b9c")
        bar(1082,y,s["both"],20,"#625890")
        txt(1441,y,str(s["red"])+"/20",25,ink,"mm")
        txt(1582,y,str(s["green"])+"/20",25,ink,"mm")
        txt(1730,y,str(s["wrong"])+"/40",25,"#99421b" if s["wrong"] else grey,"mm")
    effect=report["effects"]["Full-Head"]
    rect(30,1002,w-30,1078,navy)
    txt(51,1040,"Full 相对 Head",27,"#9beed8")
    txt(325,1040,f"新增抓对 {effect['gain']} 次      转为失败 {effect['loss']} 次      成功率差 {effect['pp']:+.1f} 个百分点      Holm 校正 p = {effect['p_holm']:.4g}",26,"white")
    txt(48,1113,"稳定抓对要求目标抬升至少 20 毫米，距实测夹持点不超过 40 毫米，连续满足 15 步，且无稳定错色或多抓。",23,grey)
    txt(48,1155,"各组都指定右臂。新学习组固定左臂，Old 仍输出双臂动作。Swap 调换输入的红绿目标，按原要求计分。",23,grey)
    txt(48,1197,"错色包括稳定夹到任一非目标色。配对检验以布局为单位。这里仅考查单块抓取，未评估整局分拣或真机控制。",23,grey)
    return canvas.resize((w,h), Image.Resampling.LANCZOS)


def embedded(path, kind):
    return "data:"+kind+";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main():
    scores, seeds = data()
    figure(scores).save(OUT/"ablation.png")
    payload = json.dumps(dict(report=scores, order=ORDER, pairs=PAIRS, seeds=seeds),
                         ensure_ascii=False, separators=(",",":"), allow_nan=False).replace("<",r"\u003c")
    page = HTML.replace("__DATA__", payload).replace(
        "__POSTER__",embedded(OUT/"comparison.png","image/png")).replace(
        "__VIDEO__",embedded(OUT/"comparison.mp4","video/mp4"))
    output=OUT/"viewer.html"
    output.write_text(page,encoding="utf8")
    print("VIEWER53", output, output.stat().st_size, OUT/"ablation.png", flush=True)


HTML = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>V0.5.2 补充消融｜指定抓取</title>
<style>
:root{--ink:#123048;--grey:#476173;--teal:#046f65;--line:#d7e3eb;--light:#eff5f8}
*{box-sizing:border-box}body{margin:0;padding:26px;color:var(--ink);font:16px/1.65 "Microsoft YaHei",system-ui,sans-serif;background:#eaf0f4}main{max-width:1390px;margin:auto}
header{background:#122f46;color:white;border-radius:14px 14px 0 0;padding:28px 34px}
h1,h2,h3,p{margin:0 0 .7em}h1{font-size:2rem;line-height:1.3;margin:.24em 0 .38em}h2{font-size:1.38rem;line-height:1.4}h3{font-size:1.1rem;margin:1.35em 0 .6em}
header p{color:#d9e8ee;max-width:960px;margin:0}.over{font-weight:600;letter-spacing:1px;font-size:.83rem;color:#89e3cf}
nav{display:flex;gap:7px;padding:10px 18px;overflow-x:auto;background:#d6e3eb;white-space:nowrap}
button,select{cursor:pointer;font:inherit;padding:7px 13px;line-height:1.4;border-radius:6px;background:white;border:1px solid #acc0cf;color:var(--ink)}
button:hover,select:hover{border-color:#076f65}button[aria-pressed=true]{color:white;background:var(--teal);border-color:var(--teal)}
nav button{background:transparent;border-color:transparent;font-weight:600}button:focus-visible,select:focus-visible{outline:3px solid #cc872f}
section{background:white;padding:28px 34px;border-radius:0 0 12px 12px}.note,footer{color:var(--grey);font-size:.92rem}
.strip{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:14px 0}
.strip div{background:#edf4f7;border-radius:8px;padding:12px 18px}.strip div:first-child{background:#e1f3ed;color:#035b52}.strip strong{display:block;font-size:1.9rem;line-height:1.38}
.banner{background:#e7f5f1;color:#0b534c;border-left:4px solid var(--teal);padding:12px 17px;margin:16px 0}
.scroll{overflow:auto;max-width:100%;margin:12px 0 16px}
table{width:100%;border-collapse:separate;border-spacing:0;white-space:nowrap;font-size:.94rem;font-variant-numeric:tabular-nums}
td,th{text-align:right;padding:10px 13px;border-bottom:1px solid var(--line);background:white}
th{background:#183a54;color:white;font-weight:500}td:first-child,th:first-child{text-align:left;position:sticky;left:0}
td:first-child{font-weight:600}tr:nth-child(even) td{background:#f2f6f9}tr.active td{background:#dff5ed;color:#07564e}tr.dim td{color:#4b6277}
.controls{display:flex;gap:10px 18px;align-items:center;flex-wrap:wrap;margin:10px 0}.controls label{display:flex;gap:9px;align-items:center}
td .meter{width:118px;display:inline-block;height:10px;vertical-align:middle;background:#d8e5ed;border-radius:3px;margin-right:10px}
.meter i{display:block;height:100%;border-radius:3px;background:#00796a}
small{color:var(--grey);font-size:.85em;font-weight:400}td .flag{display:inline-block;font-size:.9rem;padding:2px 7px;border-radius:4px;color:#3c586d;background:#e4ebf1}
.flag.ok{background:#d0eee2;color:#05594c}.flag.lost{background:#fff0ca;color:#7c510e}.flag.bad{background:#fbe7df;color:#863824}
.delta{position:relative;display:inline-block;height:13px;width:150px;vertical-align:middle;background:linear-gradient(90deg,#e9eff3 49.5%,#899faa 49.5% 50.5%,#e9eff3 50.5%);margin-right:12px}
.delta i{position:absolute;height:13px}.plus{background:#08796c}.minus{background:#c06132}
video{width:100%;max-height:75vh;border-radius:9px;display:block;background:#10283c;margin:15px 0}
footer{padding:17px 2px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}footer button{font-size:.88rem}
.guide{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 24px}.guide p{font-size:.91rem;color:var(--grey)}.guide b{color:var(--ink);display:block}
@media(max-width:780px){body{padding:8px;font-size:14px}header,section{padding:18px 14px}h1{font-size:1.52rem}.strip{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.strip div{padding:9px}.strip strong{font-size:1.44rem}.guide{display:block}td,th{padding:8px}table{font-size:.85rem}nav{padding:8px}.controls select{max-width:66vw}td:first-child,th:first-child{position:static}}
</style></head><body><main>
<header><div class="over">MANIPARENA　/　SORT BLOCKS　　V0.5.2 补充消融</div>
<h1>换一条颜色指令，机械臂能抓对目标吗？</h1>
<p>官方 Isaac Sim 仿真。每个布局独立复位两次，分别指定红块和绿块。十组方案各测 40 次，配对分析以 20 个布局为单位。</p></header>
<nav aria-label="报告章节"><button>01　抓取结果</button><button>02　配对消融</button><button>03　逐局核查</button><button>04　运动诊断</button><button>05　六路回放</button></nav>
<section>
<h2>从稳定抓对到末次保持</h2>
<div class="controls"><label>当前方案<select id="group"></select></label></div>
<div id="focus" class="note"></div><div id="headline" class="strip"></div>
<div id="overview"></div>
<p class="note">第 20 步为落稳基准。第 21–135 步内，目标中心抬高至少 20 毫米且距实测右臂夹持点不超过 40 毫米，连续满足 15 步，无稳定错色或多抓，计为稳定抓对。末次保持另要求第 135 步仍满足高度与距离条件。</p>
<p class="note">错色包含稳定夹住任一非目标色，多抓与错色可能重叠。红、绿列各有 20 次机会。同一布局下两次都成功才计入“两色都对”。</p>
<div id="matched" class="banner"></div>
<p class="note">先按初始位置筛选布局，要求积木两两间距至少 65 毫米，红绿目标均处于预设右臂范围内。120 个布局分为训练 80、验证 20、测试 20。本页只展示仿真测试部分，结果不外推至任意布局。新学习组使用固定技能时钟和由相机估计的目标中心，闭环采用预先选定的训练种子 601。</p>
<h3>每个方案改变了什么</h3><div id="guide" class="guide"></div>
</section>
<section hidden><h2>同一布局、相同指令，哪些结果发生了变化？</h2>
<p class="note">表中数值为前一组减去后一组。新增与转败按 40 次指令逐一配对，区间与检验按 20 个完整布局计算。正值表示前一组抓对更多。</p>
<div id="primary"></div><h3>补充比较</h3><div id="secondary"></div>
<p class="note">区间为按布局联合重采样的逐项 95% 区间。若布局差值全相同则标为“无变异”。双侧检验同时交换同一布局两种颜色的组名。前五项主要比较做 Holm 校正，后三项为探索性结果。</p>
<div class="controls"><label>核对差异<select id="contrast"></select></label></div><div id="contrastText" class="banner"></div>
<div id="contrastRows"></div></section>
<section hidden><h2>回到一条具体指令</h2>
<div class="controls"><label>布局<select id="seed"></select></label><label>要求抓取<select id="color"><option value="0">红块</option><option value="2">绿块</option></select></label>
<button id="prev">上一个布局</button><button id="next">下一个布局</button></div>
<div class="banner" id="settled"></div><div id="episode"></div>
<p class="note">三维偏差取第 80 步右臂夹持点到目标落稳中心的距离。最近距离针对实时目标中心，在第 21–140 步逐步计算。抬升为目标最大高度变化。持有步数为目标连续达标的最长记录。红绿调换组仍按原指令核算。</p>
</section>
<section hidden><h2>接近、闭合、抬升三个阶段分别表现如何？</h2>
<p class="note">预热 20 步后，第 21–80 步接近，第 81–95 步闭爪，第 96–140 步抬升与保持。数值取 40 次指令的中位数，计数与比例单列。</p>
<div id="motion"></div>
<p class="note">闭合前到位要求第 80 步距第 20 步目标中心不超过 40 毫米。提前闭合指第 21–80 步间实测夹爪值曾小于 2.3。安全修正按有保护标记的控制步占比计算，未记录时显示横线。</p>
<h3>改变指令后，手臂是否朝相应方向移动？</h3><div id="direction"></div>
<p class="note">将同一布局下两次实际接近的水平位移差投影到绿块指向红块的轴上。投影为正只说明移动方向随目标变化，仍须验证抓取。每个布局只计算一次。</p>
</section>
<section hidden><h2 id="replayTitle"></h2>
<p class="note">第一排要求抓红，第二排要求抓绿。每列来自一次独立复位，按仿真步同步播放。Full 与 BC 固定左臂，Old 允许双臂动作，统一按指定右臂计分。</p>
<video id="movie" controls muted playsinline preload="none" src="__VIDEO__" poster="__POSTER__"></video>
<div id="six"></div>
<p class="note">每路包含 28 帧前视图，每秒 6 帧。最后两秒定格展示结果。距离和抬升来自仿真物体中心与机械臂实测记录，仅供事后核对。首个布局的表现不能代表全部结果。</p>
</section>
<footer><span>仅评估指定抓取技能　·　未测整局分拣或真机控制</span><button id="save">导出完整审计数据 JSON</button></footer>
</main>
<script>
const {report:R,order:O,seeds:S,pairs:P}=__DATA__;
const $=id=>document.getElementById(id),keys=Object.keys(O),Q=R.summary;
const N=k=>k+' · '+O[k][0], F=(v,n=1)=>v==null?'—':v.toFixed(n);
const pct=v=>v==null?'—':F(v*100)+'%', diff=v=>(v>0?'+':'')+F(v);
const prob=v=>v==null?'—':(v<.001?v.toExponential(2):F(v,4));
const row=(k,s,c)=>R.rows.find(r=>r.label===k&&r.seed===s&&r.color===c);
function table(id,cols,rows,active=-1){
 $(id).innerHTML='<div class="scroll"><table><thead><tr>'+cols.map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+
 rows.map((r,i)=>'<tr class="'+(i===active?'active':'')+'">'+r.map(t=>'<td>'+t+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
function select(id,opts,fn){
 $(id).innerHTML=opts.map(([v,t])=>'<option value="'+v+'">'+t+'</option>').join('');$(id).onchange=fn;
}
const bar=(n,d)=>'<span class="meter"><i style="width:'+100*n/d+'%"></i></span>'+n+'/'+d;
const badge=(label,cls='')=>'<span class="flag '+cls+'">'+label+'</span>';
const status=r=>r.multi?badge('多抓','bad'):r.wrong?badge('错色','bad'):r.final?badge('抓对并保持','ok'):r.success?badge('抓对后失去','lost'):badge('未抓对');
const signed=v=>'<span class="delta"><i class="'+(v<0?'minus':'plus')+'" style="left:'+Math.min(50,50+v/2)+'%;width:'+Math.abs(v/2)+'%"></i></span>'+diff(v);
function overall(){
 const key=$('group').value,s=Q[key];$('focus').textContent=O[key][1];
 $('headline').innerHTML=[['稳定抓对',s.wins+'/40'],['末次保持',s.final+'/40'],['两色都对',s.both+'/20'],['稳定错色',s.wrong+'/40']].map(([t,v])=>'<div>'+t+'<strong>'+v+'</strong></div>').join('');
 table('overview',['方案','稳定抓对','末次保持','红块','绿块','两色都对','错色','多抓'],keys.map(k=>{
  const v=Q[k];return [N(k),bar(v.wins,40),v.final+'/40',v.red+'/20',v.green+'/20',v.both+'/20',v.wrong+'/40',v.multi+'/40'];
 }),keys.indexOf(key));
 $('matched').textContent='预定的 20 个布局全部保留。第 20 步落稳位姿一致的布局有 '+R.n_matched+' 个。'+(s.matched_n?key+' 在该子集抓对 '+s.matched_wins+'/'+s.matched_n+'。':'')+'所有方案指定右臂，Old 允许双臂动作，其他学习组保持左臂不动。';
}
select('group',keys.map(k=>[k,N(k)]),overall);overall();
$('guide').innerHTML=keys.map(k=>'<p><b>'+N(k)+'</b>'+O[k][1]+'</p>').join('');
for(const [id,main] of [['primary',true],['secondary',false]]){
 table(id,['配对','新增','转败','差值 / 百分点','95% 区间','双侧 p','Holm p'],P.filter(k=>R.effects[k].primary===main).map(k=>{
  let v=R.effects[k];return [k,v.gain,v.loss,signed(v.pp),v.ci95_pp?v.ci95_pp.map(x=>F(x)).join(' 至 '):'无变异',prob(v.p_flip),prob(v.p_holm)];
 }));
}
function contrast(){
 let k=$('contrast').value,d=R.effects[k],[a,b]=k.split('-');
 $('contrastText').textContent=a+' 与 '+b+' 共同成功 '+d.joint_win+' 次，共同失败 '+d.joint_loss+' 次。按两种颜色都成功统计，新增 '+d.both_gain+' 个布局，失去 '+d.both_loss+' 个。';
 const outcome=(s,c)=>{const u=row(a,s,c).success,v=row(b,s,c).success;return u===v?badge(u?'均成功':'均失败'):u?badge('新增','ok'):badge('转败','bad')};
 table('contrastRows',['布局',a+' 红',b+' 红','红块变化',a+' 绿',b+' 绿','绿块变化'],S.map(s=>[s,...[0,2].flatMap(c=>[status(row(a,s,c)),status(row(b,s,c)),outcome(s,c)])]));
}
select('contrast',P.map(k=>[k,k]),contrast);contrast();
function episode(){
 const s=Number($('seed').value),c=Number($('color').value),q=R.settled.find(v=>v.seed===s);
 $('settled').textContent='第 20 步三块积木的最大组间位置差为 '+F(q.mm,4)+' 毫米，最大角度差为 '+F(q.deg,5)+' 度。'+(q.matched?'两者均在预定容差内。':'至少一项超出预定容差，仍保留该布局。');
 table('episode',['方案','结果','第 80 步偏差 mm','最近距离 mm','抬升 mm','持有步数','首次稳定步','首次闭合步'],keys.map(k=>{
  const v=row(k,s,c);return [k,status(v),F(v.end_mm),F(v.min_actual_mm),F(v.lift_mm),v.held_steps,v.stable_step??'—',v.first_measured??'—'];
 }));
}
select('seed',S.map((s,i)=>[s,(i+1)+' / '+S.length+'　'+s]),episode);$('color').onchange=episode;
for(const [id,n] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('seed').selectedIndex=($('seed').selectedIndex+S.length+n)%S.length;episode()};
episode();
table('motion',['方案','闭合前到位','第 80 步偏差 mm','提前闭合','闭合时距离 mm','目标最大抬升 mm','安全修正'],keys.map(k=>{
 const v=Q[k];return [k,v.at80+'/40',F(v.end_mm),v.early+'/40',F(v.gap_at_close_mm),F(v.lift_mm),pct(v.clamp)];
}));
table('direction',['方案','水平位移差中位数 mm','方向投影中位数 mm','方向正确','两色都对'],keys.map(k=>{
 const v=Q[k];return [k,F(v.median_response_mm),F(v.median_along_mm),v.direction_correct+'/'+v.direction_n,v.both+'/20'];
}));
$('replayTitle').textContent='首个预定布局 '+S[0]+' 的六路同步回放';
table('six',['原指令','Full','BC','Old'],[0,2].map(c=>[c===0?'红块':'绿块',...['Full','BC','Old'].map(k=>status(row(k,S[0],c)))]));
$('save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(R,null,1)],{type:'application/json'}));a.download='scores.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)};
const buttons=[...document.querySelectorAll('nav button')],panels=[...document.querySelectorAll('section')];
function tab(index){buttons.forEach((b,i)=>{b.setAttribute('aria-pressed',i===index);panels[i].hidden=i!==index});if(index!==4)$('movie').pause()}
buttons.forEach((b,i)=>b.onclick=()=>tab(i));tab(0);
</script></body></html>'''


if __name__ == "__main__":
    main()
