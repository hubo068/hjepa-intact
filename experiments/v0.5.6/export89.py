"""Authenticated exports for the two additional strata only."""
import sys
import dump81


def configure():
    dump81.REGISTRY.update(v056_anchor89=(),v056_expand89=())


if __name__=="__main__":
    configure()
    assert sys.argv[2] in ("v056_anchor89","v056_expand89")
    if sys.argv[1]=="export":
        dump81.export(sys.argv[2])
    else:
        assert sys.argv[1]=="unpack"
        dump81.unpack(*sys.argv[2:])
