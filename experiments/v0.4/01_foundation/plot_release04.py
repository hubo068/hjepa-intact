"""Plot measured trajectories of the extended dynamics replay as standalone SVG."""
from pathlib import Path
import json
import sys

def plot(folder):
    rows=json.loads((folder/'extended.json').read_text())['rows']
    audit=json.loads((folder/'release_check.json').read_text())
    assert audit['passed'] and len(rows)==595 and audit['first_match']==495
    items=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 620" width="1120" height="620">',
        '<title>分拣后撤臂的物理回放</title><desc>三块积木分别离桌，495 步首次达标，595 步时双臂已撤回。</desc>',
        '<rect width="1120" height="620" fill="#fafbf9"/>',
        '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#183442">']
    def text(x,y,what,size=16,color='#193646',weight=400,anchor='start'):
        items.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{what}</text>')
    def line(x,y,z,w,color='#dce5e4',width=1,dash='none'):
        items.append(f'<line x1="{x}" y1="{y}" x2="{z}" y2="{w}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    X=lambda i: 153+920*(i-20)/575
    text(42,47,'三块积木落位后，双臂撤回',28,weight=700)
    text(42,79,'种子 42  ·  物理回放  /  官方在第 495 步结束，阴影内为单独补做的 100 步',17,'#486473')
    items.append(f'<rect x="{X(495)}" y="130" width="{X(595)-X(495)}" height="385" fill="#ddf1ea"/>')
    text(X(495)-10,116,'首次达标',15,'#18585a',600,'end')
    text(X(545),116,'继续观察',15,'#18585a',600,'middle')
    for i in [20,100,200,300,400,495,595]:
        line(X(i),130,X(i),515,'#227f74' if i==495 else '#e3e9e9',1.6 if i==495 else 1,'5 5')
        text(X(i),541,str(i),15,'#496371',anchor='middle')
    def series(values,y,scale,color,dash='none'):
        path=' '.join(f'{X(i):.1f},{y-values[i-1]*scale:.2f}' for i in range(20,596))
        items.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" stroke-dasharray="{dash}"/>')
    for j,(key,name,color) in enumerate([('yellow_brick','黄块','#ab7310'),('red_brick','红块','#c74756'),('green_brick','绿块','#168267')]):
        y=207+j*94
        text(43,y-41,name,19,color,700)
        text(43,y-14,f'峰值 {audit["max_height_mm"][key]:.1f}',15)
        line(X(20),y,X(595),y)
        series([(r['object'][key][2]-rows[19]['object'][key][2])*1000 for r in rows],y,1.,color)
    line(X(20),515,X(595),515)
    text(43,449,'距起点',18,weight=600)
    text(43,478,'左臂',15,'#64789d')
    text(43,503,'右臂',15,'#164971')
    for j,c in enumerate(('#64789d','#164971')):
        series([r['home_mm'][j] for r in rows],515,.22,c,'6 3' if not j else 'none')
    text(553,570,'仿真步数（30 步 / 秒）',15,anchor='middle')
    text(42,599,'上三行是相对第 20 步的积木高度，末行是夹爪基座距各自初始位置的距离，单位均为毫米。',15,'#4b6876')
    items.append('</g></svg>')
    (folder/'release.svg').write_text('\n'.join(items),encoding='utf8')

if __name__=='__main__': plot(Path(sys.argv[1]))
