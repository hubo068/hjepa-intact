"""Re-evaluate the exploratory full regressions, separately from the main study."""
import json
from pathlib import Path

import numpy as np

from measure57 import xyz, _tcp
from metric59 import events, score, summary
from pick51 import project
from study59 import D, L, digest, save


def audit(name, enabled):
    d = D / name
    cfg, trace, z = events(d)
    j = cfg["job"]
    old = json.loads((L / "v054c_revision.json").read_text())["study"][0]["job"]
    assert j == dict(old, split="regression", early_green=enabled)
    assert j == json.loads((L / (name[:-5] + ".json")).read_text())
    assert digest(D / j["anchor"] / "fork.npz") == j["fork_sha"]
    assert digest(D / j["anchor"] / "state.npz") == j["state_sha"]
    assert (L / (name + ".exit")).read_text().strip() == "0"
    episodes, pieces = score(name)
    key = cfg["objects"].index("green_brick")
    for i in range(10):
        for q in range(4, 118):
            segment = slice(5*q, 5*q+5)
            predicted, _ = project(z["commands"][5*q-1, i], z["request"][segment, i])
            np.testing.assert_allclose(z["commands"][segment, i], predicted, atol=1.e-10, rtol=0.)
        p = pieces[3*i+2]
        assert p["color"] == "green"
        notes = [m for row in trace[i] for m in row["meta"]["retries"] if m["c"] == 2]
        assert bool(notes) == p["attempted"]
        for m in notes:
            assert m.get("release") == ("early" if enabled else None)
        late = p["found"] and p["carry_steps"] == 25
        p.update(early=bool(late and enabled), transfer25=None)
        if late:
            assert notes[4]["windows"][1] == (15 if enabled else 25)
            # Score all 25 horizontal steps regardless of the nominal boundary.
            start = p["action_start"]-1+p["pick_steps"]-(10 if enabled else 0)
            block = xyz(z["objects"][:, i, key], .02)
            tip = _tcp(z["arm"][:, i, 7:])
            held = (block[:, 2]-block[19, 2] >= .020) & (np.linalg.norm(block-tip, axis=1) < .04)
            p["transfer25"] = bool(held[start:start+25].all())
    totals = summary(episodes, pieces)
    print(name, enabled, totals["passed"], totals["green"]["passed"], totals["sep_steps"])
    for i in (1, 9):
        p = pieces[3*i+2]
        print(p["seed"], p["cause"], p["at_q"], p["early"], p["transfer25"],
              p["passed"], round(p["drift_mm"], 3), episodes[i]["passed"])
    return dict(name=name, enabled=enabled, totals=totals, episodes=episodes, pieces=pieces)


if __name__ == "__main__":
    rows = [audit(f"v054c_reg{g}_{k:02d}_sort", (g+k)%2 == 1)
            for g in (2, 3) for k in (0, 1)]
    out = D / "v054c_reg_report"
    out.mkdir(exist_ok=False)
    save(out / "summary.json", rows)
