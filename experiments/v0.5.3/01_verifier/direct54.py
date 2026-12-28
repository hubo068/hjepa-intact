"""Same raw five-step outputs as worker54. Only change the decoding origin."""
import sys,json,contextlib,os
import numpy as np
import worker54 as worker

def main():
    if os.environ['MODEL54']!='Direct':raise ValueError()
    decode=worker.world
    def passthrough(d,pred,delta):
        y,origin,x=decode(d,pred,None)
        free=d['base']+np.asarray(delta,float)*.05
        return y,origin,free
    worker.world=passthrough
    os.environ['MODEL54']='Full'
    out=sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        for y in worker.serve():print(json.dumps(y,allow_nan=False),file=out,flush=True)
if __name__=='__main__':main()
