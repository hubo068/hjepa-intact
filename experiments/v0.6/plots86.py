"""Post hoc diagnostics, based solely on exported chooser ledgers."""
import numpy as np
from panel66 import Figure, INK, LIGHT, ACCENT


def slate86(s,ledger,out):
    m=s["retrospective"]["methods"]
    data=ledger["outputs"]
    y=np.asarray(ledger["labels"])
    assert y.shape==(10,5,8,3)
    f=Figure(1070,489,"第一块选对了，整局也会成功吗？",
             "回顾留出 10 个根布局，每个布局 5 组选项。每次从 8 条已执行轨迹中选 1 条。")
    f.data=[x.replace("V0.5.5    /    SORT_BLOCKS","V0.6    /    CANDIDATE REPLAY") for x in f.data]
    for x,k in ((34,"选择方法"),(185,"红块成功 · 次数 / 50"),(495,"整局通过 · 次数 / 50"),(803,"红块概率误差 ↓")):
        f.text(x,165,k,17,LIGHT,700)
    for i,name in enumerate(("HJ","H0","NoAction","Copy","Permute")):
        color=ACCENT if i==0 else "#496689"
        a=m[name]
        brier=np.mean((np.asarray(data[name]["probabilities"])[...,0]-y[...,0])**2)
        assert abs(brier-a["brier"]["red"])<1e-6
        v=204+i*48
        if i==0:
            f.box(18,v-26,1035,40,"#edf8f5",6)
        f.text(34,v,name,18,color,700)
        for x,key in ((185,"red"),(495,"whole_bridge")):
            n=a[key]
            f.box(x,v-15,198,14,"#e1e9f0",3)
            f.box(x,v-15,n/50*198,14,color,3)
            f.text(x+210,v,str(n),19,INK,700)
        f.text(804,v,f"{brier:.4f}",18,INK,700)
    f.text(34,452,"前两列为入选轨迹的实际结果。最右列为全部 400 条候选的 Brier 分数，越低越好。",16,LIGHT)
    f.save(out/"V06_pilot_rank.svg")
    def pick(k):
        i=np.asarray(data[k]["index"])
        return i,y[np.arange(10)[:,None],np.arange(5),i]
    a,u=pick("HJ")
    b,v=pick("H0")
    assert int((a!=b).sum())==18
    assert np.argwhere(u[...,0]!=v[...,0]).tolist()==[[4,4]]
    assert ledger["roots"][4]==89522511 and ledger["repeats"][4]==725
    assert ((u-v)[...,1]>0).sum()==1 and ((u-v)[...,1]<0).sum()==2
    for i,g,truth in ((a,"BC",[1,0,0]),(b,"I00",[0,0,1])):
        assert ledger["methods"][i[4,4]]==g and list(y[4,4,i[4,4]])==truth
    assert s["retrospective"]["exact_repeat_pairs"]==50 and s["retrospective"]["repeat_disagreement"]==5
    return "两者在 50 组中有 18 组换了候选。红块结果只改变一次，整局新增 1 次成功、损失 2 次成功。"
