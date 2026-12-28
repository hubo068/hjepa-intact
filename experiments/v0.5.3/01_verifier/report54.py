"""V0.5.3 post-run paired figures and offline test explorer.

Run after audit54.py. No network access, simulator or training data required.
"""
import json
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path("runs/v053_report")
LABELS=("Full","Head","BC","Mean")
NAMES={"Full":"联合微调","Head":"冻结 Actor","BC":"行为克隆","Mean":"均值模板"}
CASES={"clean":"未注入","early":"早期移动","late":"晚期移动","release":"强制张爪"}
CLASSES={"held":"末步持有","miss":"未持有过","descent":"随手下降","slip":"曾持有后远离"}
NAVY="#132f45"
INK="#173650"
MUTED="#4d6779"
TEAL="#007468"
BLUE="#356aa0"
RUST="#a0471c"
PURPLE="#645492"
MINT="#8debd7"


@lru_cache(None)
def font(n):
    for path in ("/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
                 "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc","C:/Windows/Fonts/msyh.ttc"):
        if Path(path).is_file():
            return ImageFont.truetype(path,2*n)
    raise FileNotFoundError("Chinese font unavailable")


class Canvas:
    def __init__(self,title,subtitle,h):
        self.w,self.h=1780,h
        self.im=Image.new("RGB",(self.w*2,self.h*2),"#f1f5f7")
        self.d=ImageDraw.Draw(self.im)
        self.rect(0,0,self.w,136,NAVY)
        self.text(46,43,title,40,"white")
        self.text(47,100,subtitle,24,"#d8e7ef")
        self.text(1736,45,"V0.5.3  /  官方仿真",26,MINT,"rm")

    def text(self,x,y,s,n=24,c=INK,a="lm"):
        self.d.text((2*x,2*y),str(s),font=font(n),fill=c,anchor=a)

    def rect(self,x,y,X,Y,c):
        self.d.rectangle((2*x,2*y,2*X,2*Y),fill=c)

    def bar(self,x,y,k,n,color,width=150):
        self.rect(x,y-8,x+width,y+8,"#dae5eb")
        if k:
            self.rect(x,y-8,x+width*k/n,y+8,color)
        self.text(x+width+92,y,f"{k}/{n}",25,INK,"rm")

    def output(self):
        return self.im.resize((self.w,self.h),Image.Resampling.LANCZOS)


def pp(v):
    return f"{v:+.1f}" if v else "0.0"


def ablation(data):
    t=Canvas("首抓、持续持有和重抓后的最终结果",
             "40 个独立测试布局    /    每个布局只指定一种颜色    /    四种控制方法各 40 次    /    只看右臂抓取",1090)
    for x,txt in [(46,"方案"),(359,"首抓稳定"),(653,"首抓严格保持"),(945,"重抓次数"),
                  (1140,"最终末步持有"),(1445,"最终严格保持")]:
        t.text(x,181,txt,26)
    for i,g in enumerate(LABELS):
        s=data["summary"][g]
        y=246+i*80
        t.rect(26,y-37,1754,y+37,"#dff3ee" if i==0 else "white")
        t.text(47,y,g,28,TEAL if i==0 else INK)
        t.text(163,y,NAMES[g],24)
        for x,key,col in [(359,"first",BLUE),(653,"first_strict",PURPLE),
                          (1140,"final_last",BLUE),(1445,"final",TEAL)]:
            t.bar(x,y,s[key],s["n"],col)
        t.text(999,y,f"{s['retry']}/{s['n']}",26,INK,"mm")
    t.text(46,579,"最终严格保持的配对差异",30)
    t.text(1733,579,"同一布局内逐一比较，正值表示 Full 通过更多布局",22,MUTED,"rm")
    for x,txt in [(46,"比较"),(367,"新增"),(542,"转败"),(712,"成功率差 / 百分点"),
                  (1160,"95% 区间"),(1511,"Holm 校正 p")]:
        t.text(x,638,txt,24,MUTED)
    for i,g in enumerate(("Mean","BC","Head")):
        key="Full-"+g
        r=data["effects"][key]["final"]
        y=694+i*68
        t.rect(26,y-31,1754,y+31,"white")
        t.text(46,y,"Full  对  "+g,25)
        t.text(386,y,r["gain"],25)
        t.text(561,y,r["loss"],25)
        t.rect(713,y-7,967,y+7,"#e6edf2")
        dx=1.27*r["pp"]
        if dx:
            t.rect(840+min(0,dx),y-8,840+max(0,dx),y+8,TEAL if dx>0 else RUST)
        t.rect(839,y-13,841,y+13,MUTED)
        t.text(1094,y,pp(r["pp"]),25,INK,"rm")
        ci=r["ci95_pp"]
        t.text(1160,y,f"[{pp(ci[0])},  {pp(ci[1])}]" if ci else "布局差无变异",24)
        t.text(1511,y,f"{r['p_holm']:.4g}",25)
    t.text(46,909,"稳定抓对要求目标抬升至少 20 毫米、距夹持点最多 40 毫米，连续满足 15 步，且未稳定抓错色或多抓。",23,MUTED)
    t.text(46,956,"严格保持还要求本次抓取的最后 25 步全部达标。重抓时取第二次终点，未重抓时取首次终点。末步持有只加查最后一步。",23,MUTED)
    t.text(46,1003,"区间按布局配对重采样，三项双侧精确检验做 Holm 校正。总结果包含 10 个无注入布局和 30 个人为干扰布局。",23,MUTED)
    t.text(46,1050,"A10    /    ManipArena   sort_blocks    /    独立指定抓取测试    /    未评估整局分拣或真机任务",21,MUTED)
    return t.output()


def recovery(data):
    t=Canvas("重抓挽回了几次，又损失了几次？",
             "挽回与损失按首抓及最后一次抓取的严格保持结果计算。每个布局最多重抓一次。",1170)
    for x,txt in [(45,"方案"),(238,"触发重抓"),(487,"失败后重抓"),(750,"误重抓"),
                  (947,"未触发重抓"),(1221,"挽回"),(1413,"损失"),(1610,"净挽回")]:
        t.text(x,178,txt,25)
    for i,g in enumerate(LABELS):
        v=data["summary"][g]
        n=v["n"]
        failed=n-v["first_strict"]
        y=237+i*70
        t.rect(26,y-32,1754,y+32,"#dff3ee" if i==0 else "white")
        t.text(46,y,g,26)
        for x,k,total in [(238,"retry",n),(487,"needed_retry",failed),
                          (750,"false_retry",v["first_strict"]),(947,"missed_retry",failed)]:
            t.text(x,y,str(v[k])+"/"+str(total) if total else "—",25)
        t.text(1221,y,v["rescued"],26,TEAL)
        t.text(1413,y,v["lost"],26,RUST)
        t.text(1610,y,f"{v['net']:+d}" if v["net"] else 0,26,INK)
    t.text(46,514,"失败后重抓与未触发重抓以首抓未严格保持为分母。误重抓以首抓已严格保持为分母。横线表示没有对应样本。",22,MUTED)
    t.text(46,568,"挽回是首抓未通过、重抓通过。损失是首抓通过、重抓未通过。净挽回为两者之差，同一策略内的变化只作描述。",22,MUTED)
    t.text(46,643,"不同干扰下的最终严格保持",30)
    t.text(1729,644,"同一列使用相同的布局和干扰安排",22,MUTED,"rm")
    for i,case in enumerate(CASES):
        t.text(251+i*380,701,CASES[case],25,TEAL if i==0 else INK)
    for i,g in enumerate(LABELS):
        y=758+i*70
        t.rect(26,y-32,1754,y+32,"#dff3ee" if i==0 else "white")
        t.text(46,y,g,27)
        for j,case in enumerate(CASES):
            v=data["by_case"][case][g]
            t.bar(251+j*380,y,v["final"],v["n"],TEAL if j==0 else BLUE,217)
    t.text(46,1055,"只有第一列不干预。早期或晚期移动均将目标水平移动 47 毫米。强制张爪是人为扰动，不能当作自然滑落。",23,MUTED)
    t.text(46,1110,"各组都使用同一个独立验证器。重抓由验证器触发，能否满足连续持有条件由独立物理记录事后判定。",23,MUTED)
    return t.output()


HTML=r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>V0.5.3 ｜ 持有验证与重抓</title>
<style>
*{box-sizing:border-box}body{font:16px/1.65 "Microsoft YaHei",system-ui,sans-serif;color:#14344a;background:#edf3f6;margin:0;padding:20px}main{max-width:1320px;margin:auto}
header{border-radius:14px 14px 0 0;background:#15334b;color:white;padding:28px 34px}header b{color:#99edd6;letter-spacing:1.2px;font-size:.85rem}
h1,h2,h3,p{margin:0 0 .65em}h1{font-size:2rem;line-height:1.4;margin:.3em 0}h2{font-size:1.38rem}h3{font-size:1.04rem;margin:1.2em 0 .45em}
header p{margin:0;color:#d7e7ee}section{background:white;padding:27px 34px;border-radius:0 0 12px 12px}
nav{display:flex;padding:9px 20px;gap:6px;background:#dbe7ee;overflow:auto;white-space:nowrap}
button,select{background:white;border:1px solid #a6bdcd;padding:7px 12px;font:inherit;line-height:1.5;border-radius:6px;cursor:pointer;color:#163b51}
nav button{background:transparent;border-color:transparent;font-weight:600}button[aria-pressed=true]{background:#006f64;color:white}
button:hover,select:hover{border-color:#006f64}button:focus-visible,select:focus-visible{outline:3px solid #c88828}
section p,footer{color:#50697a;font-size:.93rem}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:10px 0 14px}
label{display:flex;align-items:center;gap:7px}.banner{margin:15px 0 18px;padding:11px 17px;border-left:4px solid #027a6c;color:#124e47;background:#e6f6f0}
.scroll{overflow:auto;margin:.85em 0}.scroll table{width:100%;font-size:.93rem;font-variant-numeric:tabular-nums;border-spacing:0;white-space:nowrap}
td,th{text-align:right;padding:10px 12px;border-bottom:1px solid #d7e3e9}th{background:#17384f;color:white;font-weight:500}
tr:nth-child(even){background:#f1f5f8}td:first-child,th:first-child{text-align:left}td:first-child{font-weight:600}
.meter{display:inline-block;height:10px;width:112px;border-radius:3px;vertical-align:middle;background:#dae6ee;margin-right:9px}
.meter i{height:100%;display:block;background:#017765;border-radius:3px}
.pass,.fail{padding:3px 8px;border-radius:5px}.pass{color:#03594d;background:#cff1e6}.fail{color:#90441b;background:#fce9db}
footer{padding:16px 0;display:flex;align-items:center;gap:12px;flex-wrap:wrap;justify-content:space-between}
@media(max-width:780px){body{padding:8px;font-size:14px}header,section{padding:18px 14px}nav{padding:7px}h1{font-size:1.5rem}td,th{padding:8px}.scroll table{font-size:.86rem}select{max-width:68vw}}
</style></head><body><main>
<header><b>MANIPARENA　 /　 SORT BLOCKS　　 V0.5.3</b>
<h1>首次抓取没有保持住，重抓能补回多少？</h1><p id="lead"></p></header>
<nav><button>01　闭环结果</button><button>02　重抓收益</button><button>03　验证器</button><button>04　逐个布局</button></nav>
<section>
<h2>每组 40 个布局，按最后一次抓取计分</h2>
<p>每个布局预先指定一个目标颜色、一种接近时长和一个条件。四组复位到相同布局并执行相同安排。允许一次重抓，未触发重抓时以首抓为准，不计后续等待。</p>
<div id="all"></div>
<div class="banner">稳定抓对要求目标中心较第 20 步抬高至少 20 毫米，距右手实测夹持点不超过 40 毫米，连续满足 15 步，且未稳定抓错或多抓。末步持有另要求结束时仍达标。主要指标“严格保持”要求最后 25 步每一步都达标。</div>
<h3>最终严格保持率的配对比较</h3><div id="effects"></div>
<p>前一组减去后一组。按完整布局配对重采样，区间为未校正的逐项 95% 区间。无变异表示逐布局差值完全相同。三项双侧精确检验共同做 Holm 校正。闭环固定训练种子 601。</p>
<h3>训练与测试各自独立</h3>
<p id="split"></p>
<p>Full 联合微调任务条件头与 Actor。Head 冻结 Actor。BC 直接学习行为克隆。Mean 按训练示范的接近时长、尝试轮次与包号取平均动作。四组都使用同一验证器和重抓流程。</p>
</section>
<section hidden>
<h2>按扰动、速度或颜色核对挽回与损失</h2>
<div class="controls"><label>查看<select id="splitBy"></select></label></div>
<div id="recovery"></div><p>触发次数以本行全部布局为分母。误重抓表示首抓已严格保持却再次抓取，漏重抓表示首抓没有严格保持却停止。挽回与损失分别是首抓失败转为最终通过、首抓通过转为最终失败的布局数。</p>
<p>同一策略内的变化反映本次决策记录。不同组触发重抓的场景并不相同，不能直接用条件恢复率比较两组的能力。</p>
<h3>接近与恢复的执行代价</h3><div id="duration"></div>
<p>步数截至本次计分终点，包含预热和实际执行的退回，不含未重抓时的额外等待。重抓通过率只统计首抓未通过且实际重抓的布局。每次重抓前统一退回 14 个动作包。</p>
<h3>人工干扰与自然场景分列</h3><div id="cases"></div>
<p>早期和晚期移动均水平挪动目标 47 毫米。强制张爪发生在首抓检查期，不能作为自然滑落。每个条件的样本量较小，只作分层描述。</p>
</section>
<section hidden>
<h2>独立持有验证器辨别了哪些情况？</h2>
<div class="controls"><label>控制器<select id="model"></select></label>
<label>时点<select id="attempt"><option value="1">首抓后</option><option value="2">重抓后</option></select></label></div>
<div id="accuracy" class="banner"></div><div id="matrix"></div>
<p>行表示根据仿真物理记录事后判定的类别，列表示验证器的预测。末步持有只要求最后一步目标抬高且靠近。未持有过表示整段都未同时满足这两项。若此前满足、末次仍靠近但高度不足，归为随手下降，末次距离超限则归为曾持有后远离。</p>
<p>这些类别是运动证据的近似标签。验证器只判断当前状态。严格保持还检查连续性与错色，所以一次正确的分类也可能没有触发所需的重抓。</p>
</section>
<section hidden>
<h2>相同任务安排下的四种结果</h2>
<div class="controls"><label>布局<select id="seed"></select></label><button id="prev">前一个</button><button id="next">后一个</button></div>
<div id="context" class="banner"></div><div id="single"></div>
<h3>查看每次尝试的物理证据</h3><div id="evidence"></div>
<p>各次尝试只使用自身动作期间的记录。第一次抓取和第二次抓取均以第 20 步为高度基准。末段最低抬升和最远距离取最后 25 个控制步。夹持点位置根据实测机器人状态计算，仿真物体位置只用于事后核对。</p>
</section>
<footer><span>A10 官方仿真　·　只评估指定抓取和重抓　·　未测试整局分拣或真机控制</span><button id="download">导出审计数据 JSON</button></footer>
</main><script>
const {d,names,cases,classes}=__DATA__;
const $=id=>document.getElementById(id),keys=Object.keys(names),tags=Object.keys(classes),name=k=>k+' · '+names[k];
const F=(x,n=1)=>x==null?'—':x.toFixed(n),sign=x=>(x>0?'+':'')+F(x),p=x=>x<.001?x.toExponential(2):x.toFixed(4);
const frac=(n,d)=>d?n+'/'+d:'—',bar=(n,d)=>d?'<span class="meter"><i style="width:'+100*n/d+'%"></i></span>'+frac(n,d):'—';
const badge=ok=>ok?'<span class="pass">通过</span>':'<span class="fail">未通过</span>';
function select(id,opts,fn){$(id).innerHTML=opts.map(([k,t])=>'<option value="'+k+'">'+t+'</option>').join('');$(id).onchange=fn}
function table(id,cols,rows){$(id).innerHTML='<div class="scroll"><table><thead><tr>'+cols.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'}
const full=d.summary.Full;
$('lead').textContent='Full 首抓严格保持 '+full.first_strict+'/'+full.n+'，触发 '+full.retry+' 次重抓，挽回 '+full.rescued+' 次，损失 '+full.lost+' 次。最终严格保持 '+full.final+'/'+full.n+'。';
$('split').textContent='只计 40 个预先安排的测试布局，四组共执行 160 局。按第 20 步三块位姿核对，落稳一致的有 '+d.n_matched+' 个布局。全部 40 个都保留。每组含 10 次无注入和 30 次人工干扰。';
table('all',['方案','首抓稳定','首抓严格保持','重抓','最终末步持有','最终严格保持','曾错色'],keys.map(k=>{
 const r=d.summary[k];return [name(k),frac(r.first,r.n),bar(r.first_strict,r.n),r.retry,frac(r.final_last,r.n),bar(r.final,r.n),r.wrong]}));
table('effects',['比较','新增','转败','共同通过','共同失败','差值 / 百分点','95% 区间','双侧 p','Holm p'],['Mean','BC','Head'].map(k=>{
 const s=d.effects['Full-'+k].final;return ['Full 对 '+k,s.gain,s.loss,s.joint_win,s.joint_loss,sign(s.pp),s.ci95_pp?s.ci95_pp.map(x=>F(x)).join(' 至 '):'无变异',p(s.p_exact),p(s.p_holm)]}));
const splits=[['全部布局',d.summary],...Object.keys(cases).map(k=>[cases[k],d.by_case[k]]),['接近 7 包',d.by_speed['7']],['接近 10 包',d.by_speed['10']],['红块',d.by_color['0']],['绿块',d.by_color['2']]];
function view(){
 const src=splits[Number($('splitBy').value)][1];
 table('recovery',['方案','首抓严格保持','触发重抓','误重抓','漏重抓','挽回','损失','净挽回','最终严格保持'],keys.map(k=>{
   const r=src[k];return [k,frac(r.first_strict,r.n),frac(r.retry,r.n),r.false_retry,r.missed_retry,r.rescued,r.lost,sign(r.net),frac(r.final,r.n)]}));
 table('duration',['方案','平均步数','平均秒数','重抓稳定','失败后重抓','重抓通过率'],keys.map(k=>{
   const r=src[k];return [k,F(r.mean_steps),F(r.mean_steps/30,2),frac(r.retry_stable,r.retry),frac(r.needed_retry,r.n-r.first_strict),frac(r.rescued,r.needed_retry)]}));
}
select('splitBy',splits.map(([s],i)=>[i,s]),view);view();
table('cases',['最终严格保持',...Object.values(cases)],keys.map(k=>[k,...Object.keys(cases).map(g=>{let r=d.by_case[g][k];return bar(r.final,r.n)})]));
function verifier(){
 const r=d.verifier[$('model').value][$('attempt').value];
 $('accuracy').textContent=r.n?'正确分类 '+r.correct+'/'+r.n+' 次，准确率 '+F(100*r.accuracy)+'%。':'这一组未触发重抓。';
 table('matrix',['物理标签 / 预测',...Object.values(classes),'合计'],tags.map(t=>{
  const cells=tags.map(k=>r.matrix[t][k]);return [classes[t],...cells,cells.reduce((a,b)=>a+b,0)]}));
}
select('model',keys.map(k=>[k,name(k)]),verifier);$('attempt').onchange=verifier;verifier();
function one(){
 const seed=Number($('seed').value),group=keys.map(k=>d.rows.find(r=>r.label===k&&r.seed===seed)),v=group[0],s=d.settled.find(r=>r.seed===seed);
 $('context').textContent='指定'+(v.color===0?'红块':'绿块')+'，'+cases[v.case]+'，接近 '+v.A+' 包。落稳位姿最大位置差 '+F(s.mm,4)+' 毫米，最大角度差 '+F(s.deg,5)+' 度。';
 table('single',['方案','首抓稳定','首抓严格保持','首抓后预测','重抓','最终严格保持','计分步数'],group.map(r=>[r.label,badge(r.first),badge(r.first_strict),classes[r.first_pred],r.retry?'是':'否',badge(r.final),r.steps]));
 table('evidence',['方案','尝试','起止步','连续持有步数','末段达标步数','最低抬升 mm','最远距离 mm','曾错色','物理标签'],
 keys.flatMap(k=>d.attempts.filter(r=>r.seed===seed&&r.label===k).map(r=>[k,r.attempt,r.start_step+'–'+r.end_step,r.longest_steps,r.tail_held_steps+'/25',F(r.tail_min_lift_mm),F(r.tail_max_dist_mm),r.wrong?'是':'否',classes[r.truth]])));
}
select('seed',d.ids.map((s,i)=>[s,(i+1)+' / '+d.ids.length+'　'+s]),one);one();
for(const [id,n] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('seed').selectedIndex=($('seed').selectedIndex+n+d.ids.length)%d.ids.length;one()};
const btn=[...document.querySelectorAll('nav button')],panels=[...document.querySelectorAll('section')];
function tab(i){btn.forEach((b,k)=>{b.setAttribute('aria-pressed',i===k);panels[k].hidden=i!==k})}
btn.forEach((b,i)=>b.onclick=()=>tab(i));tab(0);
$('download').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(d,null,1)],{type:'application/json'}));a.download='scores.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)};
</script></body></html>'''


def main():
    data=json.loads((ROOT/"scores.json").read_text(encoding="utf8"))
    if (data["layouts"]!=40 or data["n"]!=160 or set(data["summary"])!=set(LABELS)
        or any(data["by_case"][c][g]["n"]!=10 for c in CASES for g in LABELS)):
        raise ValueError("Expected four complete paired methods, ten layouts per test case")
    for k,fn in (("ablation",ablation),("recovery",recovery)):
        fn(data).save(ROOT/(k+".png"))
    payload=json.dumps(dict(d=data,names=NAMES,cases=CASES,classes=CLASSES),
                       ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    (ROOT/"viewer.html").write_text(HTML.replace("__DATA__",payload),encoding="utf8")
    print("REPORT54",ROOT,"ablation.png","recovery.png","viewer.html")


if __name__=="__main__":
    main()
