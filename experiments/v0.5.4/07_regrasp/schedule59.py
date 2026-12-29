"""Freeze the larger comparison and assign panels cyclically across devices."""
from study59 import *
FIRST=[2,2,6,5]
def assignments():
    rows=[]
    # Every round uses the same four panels, exactly once. Rotate both
    # device and model across panels; every model visits all 40 layouts.
    for turn in range(len(CONDITIONS)):
        for g in range(4):
            b=(g+turn)%4
            source,sd=CONDITIONS[(turn+3*b)%len(CONDITIONS)]
            rows.append((g,FIRST[g]+turn,b,source,sd))
    assert len(rows)==len(set((b,s,sd) for _,_,b,s,sd in rows))==52
    assert all(len({b for _,_,b,s,sd in rows if (s,sd)==pair})==4 for pair in CONDITIONS)
    return rows

def main():
    plan=json.loads((L/'v054c_plan.json').read_text())
    assert FRESH==plan['fresh'] and [list(z) for z in CONDITIONS]==plan['methods']
    for b in range(4):
        assert json.loads((D/capture(b)/'config.json').read_text())['job']['seeds']==FRESH[10*b:10*b+10]
    items=[(g,k,job(capture(b),s,sd,'fresh',assist='steady',recover=True,fault=False,plus=True))
           for g,k,b,s,sd in assignments()]
    freeze('main',items)

def stop():
    for g,k in enumerate(FIRST):publish(g,k+len(CONDITIONS),dict(mode='stop'))

if __name__=='__main__':
    {'main':main,'stop':stop}[sys.argv[1]]()
