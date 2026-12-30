"""Use the standard original Isaac policy path. Bind only the requested actor."""
from unittest.mock import patch
import probe68
import schedule68
from probe72 import jobs


def main():
    launch=probe68.AppLauncher

    class Launcher(launch):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            import deploy68,closed65
            from live85 import Actor,Tracking
            execute=deploy68.execute
            def run(env,policy,folder,job,task,dino):
                with patch.object(deploy68,"Tap",Actor):
                    if job["policy"]=="Refresh":
                        with patch.object(closed65,"Vision",Tracking):
                            return execute(env,policy,folder,job,task,dino)
                    return execute(env,policy,folder,job,task,dino)
            deploy68.execute=run

    with patch.object(probe68,"AppLauncher",Launcher),patch.object(schedule68,"panel",jobs):
        probe68.main()


if __name__=="__main__":
    main()
