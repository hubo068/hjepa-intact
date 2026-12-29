"""Freeze three-colour, apple and contact panels on the layouts in design57."""
import time,json,sys
from design57 import L,save,put,digest
def build(phase):
    p=json.loads((L/'v054_study.json').read_text())
    js=[]
    if phase=='sort':
        for g in range(2):
            for b in range(4):
                seeds=(list(range(31000000,31000010)) if b==0 else p['blocks'][10:20] if b==2 else p['blocks'][:10])
                net=bool(g^(b==2))
                js.append(dict(g=g,num=7+b,job=dict(mode='sort',packets=118,every=10,seeds=seeds,extend=(b!=3),
                       policy=dict(net=net,start=[0,28,56],memory=True))))
    if phase=='fruit':
        for b in range(2):
            for q in range(2):
                js.append(dict(g=2,num=4+2*b+q,job=dict(mode='fruit',packets=64,seeds=p['fruit'][b*6:b*6+6],
                     extend=True,policy=dict(transfer=bool((b+q)%2),close=float(sys.argv[2])))))
    if phase=='button':
        for b in range(2):
            for q in range(2):
                order=[[0,1,2],[2,1,0]][(b+q)%2]
                js.append(dict(g=3,num=5+2*b+q,job=dict(mode='button',packets=76,seeds=p['button'][b*6:b*6+6],
                     extend=True,policy=dict(orders=[order]*6,z=float(sys.argv[2])))))
    assert len(js)==(8 if phase=='sort' else 4)
    save(L/f'v054_matrix_{phase}.json',dict(time=time.ctime(),code={k:digest('src/'+k) for k in ('matrix57.py','block57.py','sort57.py','measure57.py','bench57.py','fruit57.py','button57.py','scene57.py')},jobs=js))
    for j in js:put(**j)
if __name__=='__main__':build(sys.argv[1])
