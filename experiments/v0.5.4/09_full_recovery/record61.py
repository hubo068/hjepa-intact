"""Collect once, freeze first alerts before new-layout scoring."""
from study61 import *
def release(g):
    items=[]
    for k in range(4):
        i=g+4*k
        anchor=name(g,k,'capture')
        split='train' if i<4 else 'val' if i<6 else 'fresh'
        ch=[]
        for slot in range(10):
            # All challenges stop at the first record. No object state is used.
            c=(i+slot)%3
            case=('miss','open','edge','weak','low','miss','edge','open','weak','none')[(slot+i*3)%10]
            ch.append([c,case] if split!='fresh' else [-1,'none'])
        job=spec(anchor,"record",split=split,challenge=ch)
        assert job["seeds"]==(DEV+FRESH)[10*i:10*i+10]
        items.append((g,5+k,job))
    publish(f"record{g}",items)
if __name__=="__main__":
    for g in map(int,sys.argv[1:]):release(g)
