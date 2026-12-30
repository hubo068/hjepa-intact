"""Fresh-screen entry. Keep the versioned pilot intact, swap only the learned progress decoder."""
import probe68
import probe72


def main():
    real=probe68.AppLauncher

    class Launcher(real):
        def __init__(self,*a,**k):
            super().__init__(*a,**k)
            import switch74
            from switch78 import Switch78
            switch74.Switch74=Switch78

    probe68.AppLauncher=Launcher
    probe72.main()


if __name__=="__main__":main()
