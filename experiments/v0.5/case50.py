"""One matched-layout counterexample to the 2-D verifier, using first-episode evidence."""
from pathlib import Path
import json,numpy as np
from PIL import Image
from plot50 import Chart,S,INK,MUTED,TEAL,CLAY,BLUE,SKY,ROSE,OUT

def main():
    seed=2530625
    q=json.loads((OUT/'factorial.json').read_text())['quality'][str(seed)]
    assert q['settled_mm']<=.01
    seq=json.loads((OUT/'plan100.json').read_text())['jobs']
    job=next(j for j in seq if seed in j['seeds'] and j['method']=='full')
    i=job['seeds'].index(seed)
    d=Path('runs',job['name'])
    result=json.loads((d/'results.json').read_text())[i]
    assert not result['success'] and result['steps']==600
    x={r['q']*5:r for r in map(json.loads,(d/'trace.jsonl').open()) if r['i']==i}
    def find(t,k):
        return next(e for e in x[t]['events'] if e['kind']==k)
    assert find(370,'grasp')['verdict']=='empty' and find(485,'grasp')['verdict']=='loaded'
    e=find(570,'verification')
    assert e['item']==1 and e['status']=='confirmed' and x[570]['verified']==[0,1,2]
    def delta(t):
        o=x[t]['objects']
        return (np.array(o['yellow_brick'][:3])-np.array(o['yellow_paper'][:3]))*1000
    c=Chart(1320,892)
    t,l,box=c.text,c.line,c.rect
    t(40,43,'布局 2530625    /    黄块看起来在黄纸上，为什么仍未达标？',31)
    t(40,93,'完整组    ·    未注入扰动    ·    四组第 20 步的积木位置和朝向一致    ·    画面取自实际前视相机',18,MUTED)
    for col,(step,title) in enumerate([(370,'首次抓取判空'),(485,'重新抓起黄块'),(570,'视觉确认，任务表记为完成')]):
        a=40+420*col
        frame=Image.open(d/f'{i}_{step//5:03}_0.jpg').convert('RGB')
        c.image.paste(frame.resize((400*S,225*S),Image.Resampling.LANCZOS),(a*S,130*S))
        t(a,384,f'第 {step} 步',19,BLUE)
        t(a+101,384,title,19,INK,limit=298)
    l(40,419,1280,419)
    t(40,458,'黄块与黄纸的高度差',23)
    t(820,458,'仿真根坐标，单位为毫米',16,MUTED,'rm')
    px=lambda n:93+(n-300)*710/300
    py=lambda z:710-z*1.65
    for z in (0,40,80,120):
        l(93,py(z),810,py(z),CLAY if z==40 else '#d8e3ea')
        t(77,py(z),z,15,MUTED,'rm')
    for n in range(300,601,50):t(px(n),734,n,16,MUTED,'mm')
    t(690,py(40)+16,'官方上限 40 毫米',15,CLAY,'rm')
    for k in range(300,595,5):l(px(k),py(delta(k)[2]),px(k+5),py(delta(k+5)[2]),BLUE,2)
    for k in (370,485,570):
        c.point(px(k),py(delta(k)[2]),TEAL if k!=570 else CLAY,5)
        t(px(k),py(delta(k)[2])-21,f'{delta(k)[2]:.1f}',17,INK,'mm')
    t(450,766,'控制步',16,MUTED,'mm')
    box(857,445,423,315,SKY,10)
    t(878,476,'第 570 步的两套判据',21)
    t(878,522,'前视图估计的平面偏移',17,MUTED)
    t(878,554,'X  %+.1f     Y  %+.1f  毫米'%tuple(e['delta_mm']),20,TEAL)
    t(878,601,'事后核查三维位置',17,MUTED)
    dx,dy,dz=delta(570)
    assert abs(dx)<80 and abs(dy)<120 and abs(dz)>40
    t(878,633,f'X  {dx:+.1f}      Y  {dy:+.1f}  毫米',19)
    t(878,670,f'Z  {dz:+.1f}  毫米，超过 40 毫米上限',19,CLAY)
    t(878,721,'第 600 步    官方首回合超时',20,CLAY)
    l(40,790,1280,790)
    t(40,821,'平面验证器没有测量高度。黄块翻转后，即使图像位置正确，物体根坐标的高度仍可能超限。',19)
    t(40,860,'同一布局的另外三组均达标。图中坐标仅作事后分析，不参与在线控制。高度曲线按每五步一次的观测绘制。',16,MUTED)
    c.save(OUT/'height.png')

if __name__=='__main__':main()
