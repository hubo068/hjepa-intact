"""Secondary recovery ablation. The verifier still observes, but cannot intervene."""
from schedule59 import FIRST,CONDITIONS,assignments
from study59 import job,capture,publish,freeze

NEXT=[p+len(CONDITIONS) for p in FIRST]

def add():
    # Use the same initial snapshots as the precommitted Full_601 panel.
    freeze('observe',[(g,k,job(capture(g),'Full',601,'observe',assist='steady',
                                     recover=False,plus=True,fault=False)) for g,k in enumerate(NEXT)])

def stop():
    for g,k in enumerate(NEXT):publish(g,k+1,dict(mode='stop'))

if __name__=='__main__':
    import sys
    {'add':add,'stop':stop}[sys.argv[1]]()
