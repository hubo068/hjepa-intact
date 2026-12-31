"""Numerical evidence only. Reuse the project's two-lock digest protocol."""
import sys
import dump81

BRANCHES=("v056_fit107","v056_dev108","v056_roots108","v056_pair109","v056_detail110")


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
