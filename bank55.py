"""Compact observer and physics archive. No test samples or control outputs for future steps in observations."""
from pathlib import Path
import json,hashlib,zipfile,io
from collections import Counter
from study51 import save,digest
from audit54 import save_rows
import verifier55 as V
from score51 import _tcp
import numpy as np
D=Path('runs/v53b_dev_report')
def read(p):return json.loads(Path(p).read_text())
def main():
    plan=read('logs/v53b_plan.json')
    episodes=read(D/'scores.json')
    weak=read(D/'weak.json')
    index=[]
    summary={}
    for part in ('train','val'):
        bank=D/('events_'+part+'.zip')
        samples=[a for a in episodes['attempts']+weak if a['unforced_loss'] and a['subset']==part]
        with zipfile.ZipFile(bank,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as f:
            sub=[]
            for a in samples:
                s=a['seed'];i=a['slot'];c=a['color'];name=a['run'];idx=a.get('attempt',1)
                assert s in plan['split'][part] and s not in plan['split']['test']
                mode='weak' if 'grip' in a else a['source']
                root=Path('runs',name)
                seq=read(root/'results.json')[i]
                x=seq['attempts'][idx-1]
                assert seq['seed']==s and seq['color']==c and x['truth']=='slip'
                b,e=x['start'],x['end']
                t=a['separation_step']
                packet=(t-1)//5
                assert b<=packet<e
                z=np.load(root/'centers.npy')[:,i]
                m=np.load(root/'measured.npy')[:,i]
                pose=m[5*b:5*e];target=z[5*b:5*e,c]
                xyz=_tcp(pose[:,7:])
                with (root/'trace.jsonl').open() as stream:
                    raw=[r for r in map(json.loads,stream) if r['i']==i and b<=r['q']<e]
                sent=np.asarray([p['sent'] for p in raw]).reshape(-1,14)
                assert len(x['frames'])==e-b+1 and len(sent)==len(pose)
                prefix=f'{name}_slot{i}_try{idx}'
                def arrays(key,**kwargs):
                    buf=io.BytesIO();np.savez_compressed(buf,**kwargs)
                    f.writestr(prefix+'/'+key+'.npz',buf.getvalue())
                arrays('observer',packet_steps=np.arange(b,e+1)*5,features=np.asarray(x['frames'],np.float32),
                   measured_before=m[5*b-1:5*e:5],packet=np.arange(b,e+1))
                arrays('posthoc',steps=np.arange(5*b+1,5*e+1),target_xyz=target,settled=z[19,c],tcp_xyz=xyz,
                   all_bricks=z[5*b:5*e],measured_after=pose,command=sent)
                # Frames come directly from the simulator. Include all four verifier observations
                # and the frames bracketing the loss. Only use available past frames for decisions.
                frames=sorted(set([e,e-3,e-6,e-9,packet,packet+1]))
                for q in frames:
                    for cam,col in enumerate(['front','left','right']):
                        p=root/f'{i}_{q:03}_{cam}.jpg'
                        f.write(p,prefix+f'/{q:03}_{col}.jpg')
                row=dict(split=part,run=name,slot=i,seed=s,color=c,A=a['A'],condition=a.get('case','weak'),source=mode,
                    grip_floor=a.get('grip'),attempt=idx,strict=a['strict_drop'],lost_step=t,
                    rise_to_end_mm=a['peak_to_end_mm'],jaw_max=a['max_jaw_after_evidence'],after_transport=a['transfer_loss'],
                    verdict_at_collection=a['pred'],start_packet=b,end_packet=e,folder=prefix,images=frames)
                sub.append(row);index.append(row)
            f.writestr("index.json", json.dumps(dict(version="v53b",split=part,frame_features=V.BASE,events=sub),indent=1))
            f.writestr("README.md", """# 手物分离事件
仅含本轮开发阶段失去近手证据的尝试，按完整布局划分。归档只含正例，不能据此估计发生率，也不能单独用于训练四类分类器。完整开发分母、成功样本及实际恢复在 A10 runs/ 中，按 run、slot、attempt 定位。

每条均先有目标较落稳处升高至少 20 毫米且距夹持点不超过 40 毫米的证据，此后未请求张爪（最大开度不超过 2.45），最后手物距离超过 40 毫米。strict 还要求有连续至少 15 步达标、从达标峰值下降至少 10 毫米且最后手仍抬高至少 20 毫米。属于运动学标注，无法证明力学成因。weak 表示从闭合时即限制夹紧程度。biased 含偏差，regrasp 为二次抓取。受控手部下降和测试轨迹均不收入。

observer.npz 仅含当前和历史传感器序列。features 的列见 index.json，measured_before 为各次观测的双臂实测位置姿态及开度。packet q 对应已执行 5q 步的画面，控制频率 30 Hz。三个相机的 JPG 含判断所用四帧和离手附近帧。posthoc.npz 包含命令、执行后状态、各积木中心和夹持点物理坐标，供计分和监督，禁止当作在线观测。距离坐标为米。数据不含真机盲测。

A 为五步接近包数，color 0 红、2 绿。lost_step 是最后一次近手后第一步，可能晚于实际开始松动的时间。使用历史窗口预测时必须按时间截断。弱夹持组只采首抓，不把结束记录解释为自主决策。
""")
        summary[part]=dict(n=len(sub),strict=sum(v['strict'] for v in sub),layouts=len(set(v['seed'] for v in sub)),
            by_source=dict(Counter(v['source'] for v in sub)),sha=digest(bank),bytes=bank.stat().st_size)
    save_rows(D/'bank.csv',index)
    save(D/'bank.json',summary)
    print('BANKS',summary)
if __name__=='__main__':main()
