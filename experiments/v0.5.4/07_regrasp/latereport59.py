"""Score the historical late-loss screen. Require all 25 transfer steps separately."""
import json
from pathlib import Path

import numpy as np
from focusreport59 import audit
from measure57 import xyz, _tcp
from study59 import D, L, digest, save


def inspect(name):
    d = D / name
    cfg = json.loads((d / "config.json").read_text())
    j = cfg["job"]
    assert j["origin"] == 400 and j["branches"] == ["free"]
    assert json.loads((d / "code59.json").read_text())["settle59.py"] == digest("src/settle59.py")
    ref = D / j["reference"]
    k = cfg["objects"].index("green_brick")
    with np.load(ref / "state.npz") as prev:
        floor = xyz(prev["objects"][19, :, k], .02)[:, 2]
    rows = audit(name)
    with np.load(d / "free.npz") as z:
        for r in rows:
            if not r["focus"]:
                continue
            i = j["seeds"].index(r["seed"])
            block = z["objects"][:, i, k]
            center = xyz(block, .02)
            hand = z["arm"][:, i, 7:]
            near = (np.linalg.norm(_tcp(hand)-center, axis=1) < .04) & (center[:, 2] >= floor[i]+.02)
            q = r["decision"]
            timed = q is not None and 83 <= q <= 88 and r["found"]
            r.update(variant=j["placement"], retimed=bool(timed),
                     upward_m_s=None, transfer25=None, open25=None, stable25=None)
            if timed:
                lo = q * 5 - 400 + 20 + 60
                assert lo + 25 < len(near)
                p = z["objects"][:, i, cfg["objects"].index("green_paper")]
                placed = ((np.abs(p[:, :3]-block[:, :3]) < [.08, .12, .04]).all(1)
                          & (np.linalg.norm(block[:, 7:10], axis=1) < .5))
                r.update(transfer25=bool(near[lo:lo+25].all()),
                         upward_m_s=float(block[lo+25:, 9].max()),
                         open25=bool((hand[-25:, 6] > 4).all() and
                                     (np.linalg.norm(_tcp(hand)-center, axis=1)[-25:] >= .04).all()),
                         stable25=bool(placed[-25:].all() and r["drift"] <= 5.))
            print(name, r["variant"], r["seed"], q, r["retry_pick"], r["transfer25"],
                  r["open25"], r["stable25"], r["placed"], round(r["drift"], 3))
    return rows


def resolved(g, i):
    tag = f"v054c_late{g}_{i:02d}"
    if (g == 1 and i >= 2 and (L / "v054c_late1r_start.json").is_file()):
        assert (L / "v054c_late1.exit").read_text().strip() == "137"
        assert not (L / (tag + "_sort.exit")).exists()
        replacement = f"v054c_late1r_{i-2:02d}"
        assert json.loads((L / (replacement + ".json")).read_text()) == json.loads((L / (tag + ".json")).read_text())
        tag = replacement
    return tag + "_sort"


if __name__ == "__main__":
    out = D / "v054c_late_report"
    runs = [resolved(g, i) for g in (0, 1) for i in range(4)]
    rows = [r for run in runs for r in inspect(run) if r["focus"]]
    assert len(rows) == 16
    out.mkdir(exist_ok=False)
    save(out / "summary.json", rows)
