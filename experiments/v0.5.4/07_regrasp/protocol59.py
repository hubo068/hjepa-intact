"""Rebuild diagnostic jobs, or compare them to the original manifests read-only.

From a clean project run study59.prepare, then publish these jobs before
schedule59.main. Requires the preserved V054 supplement snapshot and trace.
Slot g2_03 was repeated at g2_04 after an initializer error. A replay with
the corrected initializer runs both but should only analyze g2_04.
"""
import argparse
import json

from study59 import D, L, digest, freeze, job, name

ANCHOR = "v054s2_g3_01_capture"
REFERENCE = "v054s2_g2_05_sort"


def replay(origin, branches, **opts):
    root = D / REFERENCE
    seeds = json.loads((root / "config.json").read_text())["job"]["seeds"]
    assert seeds[1] == 46914659 and seeds[9] == 46447648
    return dict(mode="sort", reference=REFERENCE, sha=digest(root / "state.npz"),
                seeds=seeds, origin=origin, branches=branches, **opts)


def studies():
    def full(split, **opts):
        return job(ANCHOR, "Full", 601, split, **opts)

    return {
        "pilot": [(g, 2, full("pilot", assist="free", recover=True, fault=g == 3))
                  for g in (2, 3)],
        "guard": [(g, 0, full("guard", assist="steady", recover=g == 0, fault=False))
                  for g in (0, 1)],
        "revision": [(g, 1, full("revision", assist="steady", recover=True,
                                 fault=g == 1, plus=True)) for g in (0, 1)],
        "focus": [(g, 3, replay(t, ["free", "steady"])) for g, t in ((2, 350), (3, 380))],
        "focus_retry": [(2, 4, replay(350, ["free", "steady"]))],
        "post": [(2, 5, replay(400, ["free"], plus=True)),
                 (3, 4, replay(400, ["shadow"], plus=True))],
    }


def main(publish=False):
    for tag, rows in studies().items():
        if publish:
            freeze(tag, rows)
        else:
            original = json.loads((L / f"v054c_{tag}.json").read_text())["study"]
            assert original == [dict(name=name(g, k), gpu=g, k=k, job=j) for g, k, j in rows], tag
        print("published" if publish else "verified", tag, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    main(parser.parse_args().publish)
