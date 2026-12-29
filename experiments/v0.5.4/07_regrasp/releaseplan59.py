"""Repeat two release variants using the same historical post-loss state."""
from study59 import L,D,name,freeze,publish
from control59 import NEXT
import json

def prepare():
    post=json.loads((L/'v054c_post.json').read_text())['study'][0]['job']
    assert post['origin']==400 and post['branches']==['free'] and post['plus']
    freeze('placement',[(g,NEXT[g]+1+i,dict(post,placement=mode))
           for g,methods in [(2,['seat','dwell']),(3,['dwell','seat'])] for i,mode in enumerate(methods)])

def stop():
    for g,k in enumerate(NEXT):
        publish(g,k+(3 if g>=2 else 1),dict(mode='stop'))

if __name__=='__main__':
    import sys
    {'prepare':prepare,'stop':stop}[sys.argv[1]]()
