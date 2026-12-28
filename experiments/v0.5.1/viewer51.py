"""Offline HTML evidence browser. All numbers come from the audited first episodes."""
from pathlib import Path
import json
root=Path('runs/v051_report')
template=r'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>积木颜色匹配实验复核 · V0.5.1 – V0.5.2</title>
<style>
*{box-sizing:border-box}html{background:#f1f5f7;color:#152e41;font-family:"Microsoft YaHei",sans-serif;font-size:15px}
body{margin:auto;max-width:1320px;padding:0 2.6% 3em}header{background:#12344b;color:white;border-radius:0 0 16px 16px;padding:2.2em 3em 2em}
h1{font-size:2em;margin:.4em 0 .65em}.meta{letter-spacing:1px;color:#83e1ce;font-weight:bold}
p{line-height:1.8;margin:.65em 0}header p{color:#e0edf3}h2{font-size:1.38rem;margin:.3em 0 .5em}
nav{display:flex;flex-wrap:wrap;gap:10px;margin:21px auto}button,select{font:inherit;border:1px solid #b5cbd3;color:#184663;background:white;cursor:pointer;padding:9px 17px;border-radius:7px}
button[aria-pressed=true]{color:white;background:#05756a;border-color:#05756a}label{margin:.4em 1em .4em 0;display:inline-flex;align-items:center;gap:9px}
section{border-radius:12px;padding:1.4em 1.65em 1.8em;background:white;margin:1em 0;box-shadow:0 2px 9px #1b354108}section[hidden]{display:none}
table{border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums;font-size:.94rem}
.scroller{overflow-x:auto;padding-bottom:5px;margin-top:16px}th{background:#eaf1f6;font-weight:600}td,th{padding:10px 13px;border-bottom:1px solid #e4edf0;text-align:right}th:first-child,td:first-child{text-align:left;position:sticky;left:0;background:white;font-weight:600;z-index:1}
th:first-child{background:#eaf1f6}tr.strong td{background:#e2f5ef;color:#06594d}td.good{background:#d9f2e9;color:#065e53;border:2px solid white}td.bad{background:#f9e9df;color:#953f1b;border:2px solid white}
.note{color:#546f82;font-size:.94rem}.callout{background:#eaf5f6;border-left:4px solid #098276;padding:13px 16px;margin:18px 0}
.mini{font-size:.88rem;color:#516d80}a{color:#20588b}video{max-width:100%;background:#12344b;display:block;margin:1em auto;border-radius:8px}
.bar{display:flex;align-items:center;gap:4px;min-width:110px}i{width:108px;height:8px;background:#edf3f6;display:block;border-radius:12px}b.line{background:#3974a7;display:block;height:100%;border-radius:12px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:16px;margin:20px 0}.charts svg{width:100%;display:block}.charts strong{display:block;font-size:1rem;margin:4px 0 10px}.legend span{margin:6px 24px 6px 0;display:inline-block;font-weight:600}
@media(max-width:780px){header{padding:1.4em}h1{font-size:1.5em}body{font-size:14px}section{padding:1em}button,select{padding:7px 9px}td,th{padding:8px 10px}}
</style></head><body>
<header><div class="meta">MANIPARENA　 /　 SORT BLOCKS　　 V0.5.1 → V0.5.2</div>
<h1>模型能按指定颜色把积木抓起来吗？</h1>
<p id="intro"></p></header>
<nav><button>01　指定抓取</button><button>02　逐局查看</button><button>03　整局分拣</button><button>04　微调消融</button><button>05　同步回放</button><button>06　运动诊断</button></nav>
<section><h2>固定右臂与阶段时钟，逐步开放控制权限</h2>
<label>下发动作来自 <select id="mode"></select></label><p class="note" id="hint"></p>
<div id="pick"></div><p class="callout" id="pair"></p>
<p class="note">同一起点各抓红、绿一次。成功要求目标积木中心抬高至少 20 毫米，且距实测夹持点不超过 40 毫米，连续保持 15 步，并排除稳定错色和多抓。最近距离取逐包实测的三维距离，每组显示中位数。方向正确率只反映同帧改颜色时输出的变化方向。</p>
<a href="picks.csv">逐局数据</a>　<a href="picks.json">完整分项</a></section>
<section><h2>同一布局下的闭环行为</h2><label>布局<select id="layout"></select></label><label>颜色<select id="color"><option value="0">红色</option><option value="2">绿色</option></select></label>
<p class="note">本页对照完整双臂动作与几何参考。水平偏差和高度偏差均相对第 20 步的目标中心，时刻为开始闭爪前。抬升为目标全段最大高度变化。安全修正比例按下发控制步计算。</p><div id="case"></div></section>
<section><h2>保留几何末点时，八组各自通过了哪些布局？</h2>
<p class="note">每格为官方首回合结果和结束步数。12 个新布局采用相同派工、验证和恢复，动作模型只能改变活动臂前四步位置。这里使用整局达标口径。</p><div id="whole"></div><p class="note" id="settled"></p><a href="bounded.csv">下载整局逐项结果</a></section>
<section><h2>解冻 Actor 对离线误差和闭环结果分别有什么影响？</h2><p class="note">下表离线指标采用与部署相同的解码精度，各验证布局或示教轨迹等权。更新组先按三个训练种子取均值，闭环固定训练种子 601。真机栏仅表示示教回放误差。</p><div id="tune"></div>
<div class="callout" id="contrast"></div><p class="note">T3 与 T1 使用同一批次顺序、同一训练步数。两者的区别是 T3 允许更新 Actor。T4 额外解冻动作编码器。所有组均使用相同的冻结视觉状态融合及动力学参数。</p>
<a href="training.csv">分种子结果</a>　<a href="effects.json">配对统计</a></section>
<section><h2>预选布局中的第一例</h2><p class="note">同步播放六条实际仿真记录。前视图采样频率为每秒六帧，最后两秒定格展示成绩。画面右上角为仿真时间。</p><video controls muted preload="none" poster="comparison.png" src="comparison.mp4"></video></section>
<section><h2>接近、闭合和提起分别做到了哪一步？</h2>
<label>对照一<select id="a"></select></label><label>对照二<select id="b"></select></label>
<p class="note">下方曲线是每一控制步的 40 次试验中位数。横轴为仿真步，20 步后开始接近，80 步后开始闭爪，95 步后开始抬升。灰蓝色区域为闭合与夹紧期。</p>
<div class="legend" id="legend"></div><div id="charts" class="charts"></div><div id="track"></div>
<p class="note">表内为 40 次试验中位数。先按每次试验求最近三维距离。预测和指令均以第 20 步的积木中心为参考，实测使用每步的物体中心。跟踪误差为同一步夹持点与下发指令的距离均值，含正常执行滞后。图表使用逐步数据，第一页最近距离只在每包末采样。</p>
<a href="motion.csv">逐步轨迹的统计量</a>　<a href="profiles.json">曲线数据</a>　<a href="replay30.csv">历史仿真示范单包回放</a>
</section>
<p class="mini">A10　·　官方仿真环境　·　指定抓取为独立技能测试　·　未进行真机控制</p>
<script>const D=__REPORT__;
const $=id=>document.getElementById(id),pick=D.pick,whole=D.whole,stats=D.stats;
const names={line:'末点插值',old:'旧 SceneGoal',history_intact:'历史 INTACT',task_intact:'任务 INTACT',skill_intact:'技能 INTACT · T0',history_bc:'历史 BC',task_bc:'任务 BC',skill_bc:'技能 BC · BC0',geometry:'几何参考',T1:'T1 条件头',T2:'T2 Actor',T3:'T3 条件头 + Actor',T4:'T4 加动作编码器',BC:'BC 续训',T0:'T0 冻结',BC0:'原 BC'};
const modes={free:['完整双臂','20 个布局，双臂位置、姿态、夹爪均由模型输出。另列固定时钟下的几何参考。'],xyz:['仅活动臂位置','前 10 个布局，模型决定右臂五步位置，姿态与夹爪保留几何参考。'],pose:['位置与姿态','前 10 个布局，模型生成右臂五步位置和姿态。'],active:['右臂全部动作','前 10 个布局，左臂保持，右臂由模型控制。'],jaw:['仅右侧夹爪','前 10 个布局，几何参考完成接近、下降和抬升，模型决定夹爪开合。']};
const F=(v,d=1)=>v==null?'—':v.toFixed(d),P=v=>v==null?'—':F(100*v)+'%';
const options=(id,x)=>$(id).innerHTML=x.map(([v,t])=>'<option value="'+v+'">'+t+'</option>').join('');
const table=(id,t,r)=>$(id).innerHTML='<div class="scroller"><table><thead><tr>'+t.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+r.map(v=>'<tr class="'+(v[0].startsWith('T3 ')?'strong':'')+'">'+v.map(x=>String(x).startsWith('<td')?x:'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const order=['geometry','history_bc','history_intact','task_bc','task_intact','skill_bc','skill_intact','T1','T2','T3','T4','BC'];
const key=(m,mode='free')=>(m==='geometry'?'geometry':mode)+'_'+m;
const score=q=>q.wins+'/'+q.n;
$('intro').textContent='完整双臂指令下，冻结的技能 INTACT 抓对 '+score(pick.free_skill_intact)+'，联合微调后抓对 '+score(pick.free_T3)+'。同一批布局的几何参考为 '+score(pick.geometry_geometry)+'。';
options('mode',Object.entries(modes).map(([k,v])=>[k,v[0]]));
options('layout',[...new Set(D.detail.map(r=>r.seed))].map(k=>[k,k]));
function show(){
 const m=$('mode').value;
 $('hint').textContent=modes[m][1];
 const rows=[];
 for(const g of order){
  if(g==='geometry'&&m!=='free')continue;
  const r=pick[key(g,m)];if(!r)continue;
  rows.push([names[g],score(r),r.red+'/'+r.n*0.5,r.green+'/'+r.n*0.5,r.both+'/'+r.n*0.5,r.wrong,F(r.near_mm),P(r.direction)])
 }
 table('pick',['控制器','抓对','红块','绿块','两色都成功的布局','错色','最近距离 mm','换色方向正确率'],rows);
 $('pair').textContent='每个布局分两次复位后分别指定红块和绿块。两次都成功，才计入“两色都成功的布局”。';
}
function caseview(){
 const rows=D.detail.filter(r=>r.seed===$('layout').value*1&&r.color===$('color').value*1);
 rows.sort((a,b)=>order.indexOf(a.label)-order.indexOf(b.label));
 table('case',['控制器','稳定抓对','闭爪前水平偏差 mm','高度偏差 mm','最近距离 mm','最大抬升 mm','最长持有步数','安全修正'],rows.map(r=>[names[r.label],r.success?'是':r.wrong?'错色':'否',F(r.horizontal_closure_mm),F(r.vertical_closure_mm),F(r.min_mm),F(r.lift_mm),r.held_steps,P(r.clamp)]));
}
$('mode').onchange=show;$('layout').onchange=caseview;$('color').onchange=caseview;show();caseview();
const seeds=whole.settled.map(v=>v.seed);
table('whole',['控制器','达标',...seeds],['line','old',...order.slice(1,7)].map(m=>[names[m],whole.summary[m].wins+'/12',...seeds.map(s=>{const q=whole.rows.find(v=>v.method===m&&v.seed===s);return '<td class="'+(q.success?'good':'bad')+'">'+(q.success?'✓ ':'× ')+q.steps+'</td>'})]));
$('settled').textContent='第 20 步三块位姿一致的布局共有 '+whole.settled.filter(r=>r.matched).length+' 个。表内保留了所有预定布局。';
table('tune',['训练方案','仿真离线误差','真机示教误差','仿真第五步位置误差 mm','完整指令抓对'],['T0','T1','T2','T3','T4','BC0','BC'].map(k=>{let r=stats.offline[k],p=pick[key(({T0:'skill_intact',BC0:'skill_bc'})[k]||k)];return [names[k],F(r.sim,5),F(r.real,5),F(r.sim_xyz,2),score(p)]}));
const delta=stats.designated['T3 vs T1'];$('contrast').textContent='允许 Actor 更新后，同一目标下新增成功 '+delta.gain+' 次，转为失败 '+delta.loss+' 次。闭环成功率变化为 '+F(delta.pp)+' 个百分点。';
function curves(){
 const tags=['geometry',$('a').value,$('b').value],colors=['#07806e','#5064ad','#d16225'];
 $('legend').innerHTML=tags.map((t,i)=>'<span style="color:'+colors[i]+'">━━　'+names[t]+'</span>').join('');
 $('charts').innerHTML=['夹持点到目标中心 / 毫米','夹爪开度 / 仿真单位','目标块抬升 / 毫米'].map((title,k)=>{
 const vs=tags.map(t=>D.profiles[t][k]),floor=[0,0,-2][k],cap=[400,6,100][k],tick=k===1?1:20,
   top=Math.max(cap,Math.ceil(Math.max(...vs.flat())/tick)*tick),X=i=>42+i*2.5,Y=v=>190-(v-floor)/(top-floor)*167;
  let s='<svg viewBox="0 0 360 220" font-size="12" fill="#496174" role="img" aria-label="'+title+'">';
  s+='<rect x="'+X(60)+'" y="21" width="37.5" height="169" fill="#e9eff4"/>';
  for(let i=0;i<5;i++){
   const v=top*i/4,y=Y(v);
   s+='<path d="M42 '+y+'h300" stroke="#cfdee6"/><text x="35" y="'+(y+4)+'" text-anchor="end">'+Number(v.toFixed(2))+'</text>';
   s+='<text x="'+X(i*30)+'" y="211" text-anchor="middle">'+(20+i*30)+'</text>';
  }
  vs.forEach((v,i)=>s+='<polyline fill="none" stroke-width="2.6" stroke="'+colors[i]+'" points="'+v.map((h,t)=>X(t)+','+Y(h)).join(' ')+'"/>');
  return '<div><strong>'+title+'</strong>'+s+'</svg></div>';
 }).join('');
 table('track',['控制器','预测最近 mm','指令最近 mm','实测最近 mm','跟踪误差 mm','闭爪前已靠近','全程曾靠近'],tags.map(t=>{
  const v=D.motion.groups[t],m=v.medians;
  return [names[t],t==='geometry'?'—':F(m.min_nominal_mm),F(m.min_cmd_mm),F(m.min_actual_mm),F(m.avg_tracking_mm),v.n_close+'/40',v.n_actual+'/40'];
 }));
}
for(const id of ['a','b']){options(id,order.slice(1).map(k=>[k,names[k]]));$(id).onchange=curves}
$('a').value='skill_intact';$('b').value='T3';curves();
const buttons=[...document.querySelectorAll('nav button')],sections=[...document.querySelectorAll('section')];
function tab(k){buttons.forEach((b,j)=>{b.setAttribute('aria-pressed',j===k);sections[j].hidden=j!==k});if(k!==4)document.querySelector('video').pause()}
buttons.forEach((b,i)=>b.onclick=()=>tab(i));tab(0);
</script></body></html>'''
def main():
    from fig52 import main as render_summary
    render_summary()
    load=lambda key:json.loads((root/(key+'.json')).read_text())
    pick=load('picks')
    keys='label seed color success wrong horizontal_closure_mm vertical_closure_mm min_mm lift_mm held_steps clamp'.split()
    data=dict(pick=pick['summary'],whole=load('bounded'),stats=load('effects'),motion=load('motion'),profiles=load('profiles'),
        detail=[{k:r[k] for k in keys} for r in pick['rows'] if r['mode'] in ('free','geometry')])
    (root/'viewer.html').write_text(template.replace('__REPORT__',json.dumps(data,ensure_ascii=False,allow_nan=False)),encoding='utf8')
if __name__=='__main__':main()
