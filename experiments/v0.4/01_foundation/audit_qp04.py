"""Replay qp5 and isolate the effect of the Actor's four interior waypoints."""
import argparse
import json
from pathlib import Path

import numpy as np

from trajectory04 import DIMS, G, XYZ, Project


def solve_once(block, prev, velocity):
    # A fresh solver on both branches prevents OSQP's adaptive rho history
    # from giving either branch an advantage. Physical history is identical.
    qp = Project()
    qp.prev = prev.copy()
    qp.velocity = velocity.copy()
    return qp(block)[0]


def xyz_mm(diff):
    positions = diff[:, DIMS][:, XYZ].reshape(-1, 2, 3)
    return np.linalg.norm(positions, axis=2).max(axis=1) * 1000


def replay(folder, seed):
    stem = folder / f"qp5_{seed}"
    actors = json.loads((folder / f"{stem.name}_actor.json").read_text(encoding="utf8"))
    trace = stem.with_suffix(".jsonl").read_text(encoding="utf8").splitlines()
    if not trace or len(actors) != len(trace):
        raise ValueError(f"{stem.name}: missing or unpaired blocks")
    sequential = Project()
    for k, (actor, line) in enumerate(zip(actors, trace)):
        row = json.loads(line)
        raw = np.asarray(actor["actor"], dtype=np.float64)
        logged = np.asarray(row["predicted"], dtype=np.float64)
        label = f"{stem.name} block {k}"
        if row["k"] != k or any(a.shape != (5, 14) or not np.isfinite(a).all() for a in (raw, logged)):
            raise ValueError(f"{label}: invalid action or block index")

        prev = sequential.prev.copy()
        velocity = sequential.velocity.copy()
        actual, info = sequential(raw)
        np.testing.assert_allclose(actual, logged, rtol=0., atol=2e-6, err_msg=label)
        metadata = {name: actor[name] for name in
                    ("reach_clip_xyz_mm", "reach_clip_grip", "iterations", "solve_ms")}
        if any(not np.isfinite(v) or v < 0 for v in metadata.values()):
            raise ValueError(f"{label}: invalid projection diagnostics")
        for name in ("reach_clip_xyz_mm", "reach_clip_grip"):
            np.testing.assert_allclose(info[name], metadata[name], rtol=0., atol=1e-6, err_msg=label)

        # Use the original (pre-reach-clip) endpoint. Both calls apply the same
        # constraints. Only the sequential projection contributes to later history.
        start = np.zeros(14)
        start[DIMS] = prev
        linear = raw.copy()
        linear[:4] = np.linspace(start, raw[-1], 6)[1:5]
        original = solve_once(raw, prev, velocity)
        replaced = solve_once(linear, prev, velocity)
        np.testing.assert_array_equal(original[-1], replaced[-1], err_msg=label)
        np.testing.assert_array_equal(original[-1], actual[-1], err_msg=label)
        diff = original[:4].astype(float) - replaced[:4]
        change = xyz_mm(diff)
        yield dict(**metadata, replay_abs_error=float(np.abs(actual - logged).max()),
                   replay_xyz_error_mm=float(xyz_mm(actual - logged).max()),
                   solver_restart_xyz_error_mm=float(xyz_mm(original.astype(float) - actual).max()),
                   first_four_xyz_change_mm=change.tolist(), block_max_xyz_change_mm=float(change.max()),
                   block_max_axis_change_mm=float(np.abs(diff[:, DIMS][:, XYZ]).max() * 1000),
                   block_max_grip_change=float(np.abs(diff[:, DIMS][:, G]).max()))


def summarize(rows):
    summary = dict(blocks=len(rows), commands=5 * len(rows),
                   blocks_over_0p1mm=sum(r["block_max_xyz_change_mm"] > .1 for r in rows),
                   blocks_reach_clip_xyz=sum(r["reach_clip_xyz_mm"] > 0. for r in rows),
                   blocks_reach_clip_grip=sum(r["reach_clip_grip"] > 0. for r in rows),
                   blocks_reach_clip_xyz_over_0p001mm=sum(r["reach_clip_xyz_mm"] > .001 for r in rows),
                   blocks_reach_clip_grip_over_1e_5=sum(r["reach_clip_grip"] > 1e-5 for r in rows))
    for key in rows[0]:
        v = np.asarray([r[key] for r in rows], dtype=float).ravel()
        summary[key] = dict(n=int(v.size), mean=float(v.mean()), p95=float(np.percentile(v, 95)),
                            max=float(v.max()))
    return summary


def audit(folder):
    episodes = {}
    all_rows = []
    for seed in range(500, 510):
        rows = list(replay(folder, seed))
        episodes[str(seed)] = summarize(rows)
        all_rows.extend(rows)
    return dict(**summarize(all_rows), episodes=episodes,
                notes=["Independent MuJoCo qp5 command audit. No simulated outcomes for the replacement.",
                       "Sequential replay checks all 5 x 14 predictions within absolute tolerance 2e-6.",
                       "Fresh paired solvers share the original previous command and velocity at each block.",
                       "Replacement interpolates from previous command to unmodified raw Actor endpoint.",
                       "XYZ change uses the larger arm's Euclidean difference at each interior step.",
                       "A block exceeds 0.1 mm when any of its four interior steps exceeds 0.1 mm.",
                       "Reach clips, solve times and iteration counts come from the original run."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = audit(args.folder)
    output = args.folder / "actor_influence.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("episodes", "notes")}, indent=2))
    print(output)
