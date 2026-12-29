"""Per-process scratch paths for Isaac Lab's default HDF5 recorder."""
import os
from pathlib import Path


def isolate():
    from isaaclab.managers.recorder_manager import RecorderManager
    old = RecorderManager.__init__
    scratch = Path(os.environ["TMPDIR"])/("recorder_"+str(os.getpid()))
    scratch.mkdir(parents=True,exist_ok=False)
    def init(self,cfg,*args,**kwargs):
        if cfg is not None and hasattr(cfg,"dataset_export_dir_path"):
            cfg.dataset_export_dir_path = str(scratch)
        return old(self,cfg,*args,**kwargs)
    RecorderManager.__init__ = init
    print("Recorder scratch", scratch,flush=True)


if __name__ == "__main__":
    import probe65
    original = probe65.AppLauncher
    class Launcher(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            isolate()
    probe65.AppLauncher = Launcher
    probe65.main()
