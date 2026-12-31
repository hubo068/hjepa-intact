"""Replay the same captured starts, observer, IK policy and safety as V055d."""
from unittest.mock import patch

import probe68
import schedule68
from probe72 import jobs


def main():
    class Launcher(probe68.AppLauncher):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            import deploy68
            from live108 import Actor
            deploy68.Tap = Actor
            import vision100
            execute=deploy68.execute

            def with_vision(env,policy,d,j,task,dino):
                assert j["fallback"] is True and j["use"] == "one" and not j["recovery"]
                with vision100.installed(d, True):
                    return execute(env,policy,d,j,task,dino)

            deploy68.execute=with_vision

    with patch.object(probe68, "AppLauncher", Launcher), patch.object(schedule68, "panel", jobs):
        probe68.main()


if __name__ == "__main__":
    main()
