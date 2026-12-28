"""Simulation-only WebSocket service for the bimanual client."""
import argparse
import sys
import numpy as np
from audit import ROOT
from fit04 import Live04
from bridge04 import serve

FIT=ROOT/"runs/fit04_20261226_215243"
class IsaacConvention:
    """Provisional affine conversion based on the named H-jaw bounds, not physical calibration."""
    def __init__(self,actor):
        self.actor=actor

    def reset(self):
        self.actor.reset()

    def step(self,images,state):
        x=state.copy()
        x[[6,13]]=np.clip((1-x[[6,13]]/5.717175)*4.5,0,4.5)
        out=self.actor.step(images,x).copy()
        out[:,[6,13]]=np.clip((1-out[:,[6,13]]/4.5)*5.717175,0,5.717175)
        return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--fit",default=FIT,type=type(FIT))
    p.add_argument("--gripper",choices=("raw","isaac-h"),required=True)
    args=p.parse_args()
    def factory():
        live=Live04(args.fit)
        return IsaacConvention(live) if args.gripper=="isaac-h" else live
    serve(factory,port=args.port)
