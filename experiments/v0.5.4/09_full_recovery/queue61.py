"""Publish continuation panels without altering the original preassigned layouts."""
from study61 import *

# A controller clock check detected missing simultaneous observation updates.
# Replace every batch started before that correction, regardless of outcome.
REPLACE={(0,5):(0,10),(1,5):(1,10),(3,5):(3,10),(0,6):(2,10),(3,6):(3,11)}
def nextk(g):return 12 if g==2 else 13

def extra():
    # Domain-specific angle sweep: indices 3–5 are diagnostic grasp
    # alternatives, not the live choices used by the policy.
    publish("pilot12",[(g,nextk(g)-1,dict(read(L/f"{lane(g)}_04.json"),refine=True,tight=True))
                       for g in range(4)])

def fix():
    jobs=[(g,k,read(L/f"{lane(a)}_{b:02d}.json")) for (a,b),(g,k) in REPLACE.items()]
    publish("repeat",jobs)
    publish("pilot9",[(g,9,dict(read(L/f"{lane(g)}_04.json"),refine=True)) for g in range(4)])

def sources(split):
    for i in range(16):
        g,k=i%4,i//4+5
        a,b=REPLACE.get((g,k),(g,k))
        j=read(L/f"{lane(a)}_{b:02d}.json")
        assert j["seeds"]==(DEV+FRESH)[10*i:10*i+10]
        if j["split"] in split:yield name(a,b),j


def events(src):
    cases=[]
    for i in range(10):
        p=D/src/f"event_{i}.json"
        if not p.is_file():
            cases.append(None)
        else:
            event=read(p)
            assert event['slot']==i
            cases.append(dict(parent=src,**event))
    return cases


def pack(split):
    pools=[[] for _ in range(10)]
    if split=='legacy':
        srcs=[f"v054e_legacy{g}" for g in range(4)]
    else:
        srcs=[]
        for src,j in sources(('train','val') if split=='dev' else ('fresh',)):
            assert (L/(src+'.exit')).read_text().strip()=='0',src
            d=D/src
            assert read(d/'config.json')['job']==j
            assert not read(d/'result.json')['resets']
            code=read(d/'code61.json')
            for p in ['live61.py','guard61.py','retry61.py']:
                assert code[p]==digest(Path('src')/p)
            srcs.append(src)
    for src in srcs:
        for i,r in enumerate(events(src)):
            if r:
                assert split!='fresh' or (r['alarm'] and r['challenge']==[-1,'none'])
                pools[i].append(r)
    # Keep world origins unchanged. Sort by causal clock only, never outcome.
    for pool in pools:pool.sort(key=lambda x:x['q'])
    rows=[[pool[t] if t<len(pool) else None for pool in pools] for t in range(max(map(len,pools)))]
    assert len({r['seed'] for row in rows for r in row if r})==sum(map(len,pools))
    return rows


def release(split,begin):
    rows=pack(split)
    order=[dict(name=a,action=i) for i,a in enumerate(ACTIONS)]
    if split in ('legacy','fresh'):
        order.append(dict(name='oldguard',action=2,old_guard=True))
    # Spread each layout over all cards. Keep group order rotated across batches.
    loads=[0]*4
    ks=begin.copy()
    jobs=[]
    for ix,row in enumerate(rows):
        seeds=[r['seed'] if r else 61000+i for i,r in enumerate(row)]
        shift=(ix*5+1)%len(order)
        tasks=order[shift:]+order[:shift]
        for start in range(0,len(tasks),2):
            subset=tasks[start:start+2]
            g=min(range(4),key=lambda g:(loads[g],(g-ix)%4))
            j=dict(mode="sort",op="finish",split=split,cases=row,seeds=seeds,variants=subset)
            jobs.append((g,ks[g],j))
            ks[g]+=1
            loads[g]+=max(118-r['q'] for r in row if r)*len(subset)+5
    publish(split,jobs)
    print(split,'panels',len(rows),'scheduled packets',loads,'next',ks)
    save(L/f'{TAG}_after_{split}.json',ks)

if __name__=='__main__':
    op=sys.argv[1]
    if op=='fix':fix()
    elif op=='extra':extra()
    else:
        begin=([nextk(g) for g in range(4)] if len(sys.argv)==2
               else read(L/f'{TAG}_after_{sys.argv[2]}.json'))
        release(op,begin)
