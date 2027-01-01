"""Transfer the seventh-round numerical receipts using the existing locked exporter."""
import sys

import dump81


BRANCHES = ("v056_fit116", "v056_dev117", "v056_roots117", "v056_pair118")


def configure():
    dump81.REGISTRY.update({name: () for name in BRANCHES})


if __name__ == "__main__":
    configure()
    if not __debug__ or len(sys.argv) < 3 or sys.argv[2] not in BRANCHES:
        raise ValueError("Expected a registered V056 seventh-round run")
    if sys.argv[1] == "export" and len(sys.argv) == 3:
        dump81.export(sys.argv[2])
    elif sys.argv[1] == "unpack" and len(sys.argv) == 5:
        dump81.unpack(*sys.argv[2:])
    else:
        raise ValueError("Expected export <id> or unpack <id> <zip> <digest>")
