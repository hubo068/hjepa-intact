"""Keep the original Isaac runner, DINO tap and native policy interface."""
import os
from unittest.mock import patch
import probe68
import schedule68 as s
from design65 import PROJECT,read
from baseline62 import digest


def jobs(stage,rank):
    return read(PROJECT/"runs"/stage/"schedule.json")[rank::4]


def main():
    real=probe68.AppLauncher

    class Launcher(real):
        def __init__(self,*a,**k):
            super().__init__(*a,**k)
            import deploy68,torch
            from policy72 import Feedback
            class Actor(deploy68.Tap):
                def __init__(self,j,device):
                    p=s.checkpt(j)
                    assert digest(p)==j["weights"]
                    m=Feedback(j["variant"],j["method"])
                    m.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
                    self.net=m.to(device).eval()
                    self.traces=[]
                    self.switch=None
                    if "switch" in j:
                        from switch74 import Switch74
                        path=PROJECT/j["switch"]
                        assert digest(path)==j["switch_sha"]
                        self.switch=Switch74(path,device)

                def __call__(self,**x):
                    if self.switch is not None:
                        ids,skills=self.switch.update(x["robot"],x["prev"],x["ids"],x["goals"])
                        x=dict(x,ids=ids,skills=skills)
                    return super().__call__(**x)
            deploy68.Tap=Actor
    with patch.object(s,"panel",jobs),patch.object(probe68,"AppLauncher",Launcher):
        probe68.main()


if __name__=="__main__":main()
