"""Numerical evidence only. Reuse the project's two-lock digest protocol."""
import sys
import dump81

BRANCHES=("v056_core90","v056_push90","v056_fit92","v056_roots93","v056_pair93")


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
