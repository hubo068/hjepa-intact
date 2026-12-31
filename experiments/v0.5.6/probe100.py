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
            from fork100 import Actor
            deploy68.Tap = Actor

    with patch.object(probe68, "AppLauncher", Launcher), patch.object(schedule68, "panel", jobs):
        probe68.main()


if __name__ == "__main__":
    main()
