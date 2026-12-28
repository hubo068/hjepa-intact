"""Post-trial visuals. No simulator, model updates or external requests."""
import json, numpy as np
from pathlib import Path
from report54 import Canvas,NAVY,BLUE,TEAL,MUTED,INK,RUST,PURPLE
from events55 import append_curves
from audit54 import save_rows
from study51 import save

TEST=Path('runs/v53b_report')
PILOT=Path('runs/v53b_pilot_report')
DEV=Path('runs/v53b_dev_report')
GROUP={'Joint':'联合微调＋学习恢复','Obs':'移除内部特征','Fixed':'固定回位重抓','Head':'冻结 Actor','BC':'行为克隆','Mean':'均值模板'}
SKILLS={'accept':'结束','lift':'复抬','relocate':'回位重抓','search':'扩大搜索'}
CLS={'held':'仍持有','miss':'抓空','descent':'手部下降','slip':'手物分离'}
CASE={'clean':'无偏差','late':'目标晚移','offset':'水平偏差','high':'偏高抓取','edge':'边缘抓取','low':'受控下降'}
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))

def viewer(data):
    append_curves(data['rows'],TEST)
    curves={(x['run'],x['slot']):x for x in load(TEST/'curves.json')}
    rows=[]
    for x in data['rows']:
        t=curves[(x['run'],x['slot'])]
        assert t['steps']==x['steps']==len(t['curves'])
        q={k:x[k] for k in 'seed label A sd case color x_mm y_mm z_mm first_strict first_truth first_pred action final carry steps first_end first_preclose_mm first_path_mm first_unforced first_drop first_rechecked'.split()}
        rows.append(dict(**q,c=t['curves']))
    payload=json.dumps(dict(items=rows,ids=data['ids']),separators=(',',':'),allow_nan=False)
    text=Path('src/viewer55.html').read_text(encoding='utf-8')
    assert text.count('__PAYLOAD__')==1 and '<' not in payload
    (TEST/'viewer.html').write_text(text.replace('__PAYLOAD__',payload),encoding='utf-8')

def head(title,subtitle,h):
    t=Canvas(title,subtitle,h)
    t.rect(1440,0,1780,83,NAVY)
    t.text(1730,42,'V0.5.3 补充   /   A10',25,'#9be7d9','rm')
    return t

def ablation(data):
    t=head("哪一组能在搬运后持续夹稳？","20 个独立布局，每个布局都跑两档速度和三个训练种子。每组 120 局，右臂单块。",1150)
    cols=[(42,'方案'),(354,'首抓严格'),(655,'恢复次数'),(859,'挽回 / 首抓未过'),(1132,'最终严格'),(1443,'另需移动 ≥ 60 mm')]
    for x,s in cols:t.text(x,185,s,24,MUTED)
    for i,(g,name) in enumerate(GROUP.items()):
        v=data['summary'][g];y=253+i*74
        t.rect(24,y-31,1756,y+31,'#dcefea' if i==0 else '#ffffff')
        t.text(42,y,name,26)
        for x,k,color in [(354,'first_strict',BLUE),(1132,'final',TEAL),(1443,'carry',PURPLE)]:
            t.bar(x,y,v[k],v['n'],color,164)
        t.text(743,y,v['retry'],25,INK,'mm')
        t.text(943,y,f"{v['rescued']} / {v['n']-v['first_strict']}",25,INK,'mm')
    t.text(42,722,'完整组减去各对照组的最终成功率，按布局配对',30,NAVY)
    bound=max(10,int(np.ceil(max(abs(q) for k in list(GROUP)[1:] for q in data['effects']['Joint-'+k]['final']['ci95_pp'])/5)*5))
    def sx(v):return 935+v/bound*495
    for val in (-bound,0,bound):
        x=sx(val)
        t.rect(x-1,795,x+1,1060,'#95abb8' if val==0 else '#dbe4eb')
        t.text(x,772,f'{val:+d}' if val else '0',22,MUTED,'mm')
    t.text(1719,772,'差值（百分点）',22,MUTED,'rm')
    for i,g in enumerate(list(GROUP)[1:]):
        m=data['effects']['Joint-'+g]['final']
        y=826+52*i
        t.text(44,y,GROUP[g],24)
        a,b=map(sx,m['ci95_pp'])
        x=sx(m['pp'])
        t.rect(a,y-3,b,y+3,BLUE)
        t.rect(x-7,y-7,x+7,y+7,NAVY)
        t.text(1720,y,f"{m['pp']:+.1f}  [{m['ci95_pp'][0]:.1f}, {m['ci95_pp'][1]:.1f}]",24,INK,'rm')
    t.text(43,1106,'区间按 20 个布局整组重采样。每次检查最后 25 步的目标高度与手物距离。完整组包括 INTACT 隐藏特征。',23,MUTED)
    t.output().save(TEST/'ablation.png')

def decision(data):
    joint=[x for x in data['rows'] if x['label']=='Joint']
    t=head('失败类型、恢复选择与实际挽回','仅看完整组。行依据物理记录，列为模型在首抓后实际执行的策略。终点按最后 25 步计分。',1040)
    for x,s in zip((48,399,668,940,1218,1545),['首抓末步状态',*SKILLS.values(),'合计']):
        t.text(x,187,s,25,MUTED,'lm' if x==48 else 'mm')
    for i,(truth,name) in enumerate(CLS.items()):
        sub=[x for x in joint if x['first_truth']==truth]
        y=260+i*86
        t.rect(30,y-38,1750,y+38,'#ffffff')
        t.text(48,y,name,26)
        for j,(k,x) in enumerate(zip(SKILLS,[399,668,940,1218])):
            n=sum(a['action']==k for a in sub)
            match=k=={'held':'accept','miss':'relocate','descent':'lift','slip':'search'}[truth]
            t.rect(x-118,y-30,x+118,y+30,'#d8eee7' if match else '#f3f6f9')
            t.text(x,y,n,28,TEAL if match else RUST if n else MUTED,'mm')
        t.text(1545,y,len(sub),28,INK,'mm')
    t.text(48,601,'按首抓条件复核  /  条件之间使用不同布局',29,NAVY)
    for x,s in zip((48,352,680,995,1310,1596),('条件','首抓严格通过','需恢复却结束','挽回 / 需恢复','最终严格通过','非主动分离')):
        t.text(x,662,s,23,MUTED,'lm' if x==48 else 'mm')
    for i,(case,name) in enumerate(CASE.items()):
        sub=[x for x in joint if x['case']==case];n=len(sub)
        count=lambda key:sum(q[key] for q in sub)
        y=715+i*48
        t.rect(31,y-21,1750,y+21,'#fff')
        t.text(48,y,name,24)
        values=(f"{count('first_strict')}/{n}",count('missed_retry'),f"{count('rescued')}/{n-count('first_strict')}" if n-count('first_strict') else '—',f"{count('final')}/{n}",'排除' if case=='low' else count('first_unforced'))
        for x,v in zip((352,680,995,1310,1596),values):t.text(x,y,v,24,INK,'mm')
    t.text(48,1006,'绿色为监督策略对应项。末步持有与全程保持分别判断。下表的非主动分离只计首抓，单列低手位干预。',22,MUTED)
    t.output().save(TEST/'decisions.png')

def contacts(data):
    rows=data['attempts']
    out=[]
    for p in ('dev','test'):
        rr=load(DEV/'scores.json')['attempts'] if p=='dev' else rows
        for v in rr:
            if not v['unforced_loss']:continue
            out.append(dict(part=p,**{k:v[k] for k in ('seed','label','sd','A','case','slot','run','attempt','source','truth','pred','held_before','transfer_loss','strict_drop','separation_step','peak_to_end_mm','max_jaw_after_evidence')}))
    save_rows(TEST/'loss_events.csv',out)
    print('Noncommanded',len(out))
def main():
    d=load(TEST/'scores.json')
    assert len(d['rows'])==720 and len(d['ids'])==20
    ablation(d);decision(d);contacts(d);viewer(d)
    print('FIGURES_READY')
if __name__=='__main__':main()
