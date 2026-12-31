"""Numerical evidence only. Reuse the project's two-lock digest protocol."""
import sys
import dump81

BRANCHES=("v056_fork100","v056_fit101","v056_dev102","v056_roots103","v056_repair103","v056_pair104")


def configure():
    dump81.REGISTRY.update({b:() for b in BRANCHES})


if __name__=="__main__":
    configure()
    assert sys.argv[2] in BRANCHES
    if sys.argv[1]=="export":
        dump81.export(sys.argv[2])
    else:
        assert sys.argv[1]=="unpack"
        dump81.unpack(*sys.argv[2:])
