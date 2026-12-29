"""V0.5.4 feasibility design. No rejection using initial or post-rollout poses."""
import time,random,sys
from pathlib import Path
from study51 import save,digest
from collections import Counter
import json
L=Path('logs')
def put(g,num,job):
    lane=['s','s','x','b'][g]
    save(L/f'v054{lane}_g{g}_{num:02}.json',job)
def plan():
    rng=random.Random(540001)
    blocks=rng.sample(range(32000000,34000000),20)
    fruits=rng.sample(range(34000000,35000000),12)
    buttons=rng.sample(range(35000000,36000000),12)
    jobs=[]
    for b in range(2):
        roots=blocks[b*10:b*10+10]
        for t in range(2):
            colors=[2*((i+b+t)%2) for i in range(10)]
            for g in (0,1):
                jobs.append(dict(g=g,num=3+2*b+t,job=dict(mode='block',seeds=roots,packets=58,
                    policy=dict(colors=colors,arms=[1]*10,net=bool((g+b+t)%2)))))
    save(L/'v054_study.json',dict(time=time.ctime(),blocks=blocks,fruit=fruits,button=buttons,single=jobs,
        checks='All 20 block layouts paired red vs green, arm=right, geometric vs Full601 with edge feedback. End on correct paper continuously 25 steps at native speed threshold, <=5mm root excursion during tail, verified lift and transport, released, both wrist frames within 50mm of home last 10 steps. Track 0.05m/s instantaneous alternative separately. Full three-colour transfer on same 20 roots in both methods. Other tasks 12 each. Intermediate engineering screen. No filtering. No claims about real success.'))
    for x in jobs:put(**x)
if __name__=='__main__':plan()
