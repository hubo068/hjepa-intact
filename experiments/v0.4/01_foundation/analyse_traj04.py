"""Audit paired physics04.episode logs for the independent MuJoCo tabletop.

Run from the project root with python src/analyse_traj04.py runs/trajectory04_xxx.
Only NumPy is required. The logged block ends are the only observed arm states.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


# Mirror table04.pose and Table.execute so the same audit runs without MuJoCo.
HOME = np.array([[-.397, -.164, .112], [.397, -.164, .112]])
LOW = np.array([-.435, -.218, .0185])
HIGH = np.array([.435, .213, .190])
DT = .002 * 25
METHODS = ("raw5", "endpoint", "qp5")


def pose(states):
    q = states.reshape(*states.shape[:-1], 2, 7)
    return HOME + q[..., [1, 0, 2]] * [-1, 1, 1], q[..., 6]


def replay(xyz, grip):
    """Return commands after limiting and independent flags for each command."""
    target = np.clip(xyz, LOW, HIGH)
    sent = np.empty_like(xyz)
    previous = HOME.copy()
    for i, x in enumerate(target):
        previous += np.clip(x - previous, -.022, .022)
        sent[i] = previous
    prior = np.concatenate([HOME[None], sent[:-1]])
    space = (np.abs(xyz - target) > 1e-5).any(axis=(1, 2))
    rate = (np.abs(target - sent) > 1e-5).any(axis=(1, 2))
    jaw = ((grip > 3.001) | (grip < -.001)).any(axis=1)
    any_clip = (np.abs(xyz - sent) > 1e-5).any(axis=(1, 2)) | jaw
    return sent, prior, dict(any=any_clip, workspace=space, rate=rate, grip=jaw)


def max_arm_norm(x):
    return np.linalg.norm(x, axis=-1).max(axis=-1)


def max_axis(x):
    return np.abs(x).max(axis=(-1, -2))


def motion_metrics(xyz, grip):
    # Reset is stationary. Boundary metrics exclude the first block of the episode.
    step = np.diff(xyz, axis=0, prepend=HOME[None]) * 1000
    second = np.diff(step, axis=0, prepend=np.zeros_like(step[:1]))
    jaw_step = np.abs(np.diff(grip, axis=0, prepend=np.zeros_like(grip[:1]))).max(axis=1)
    metrics = dict(step_axis_mm=max_axis(step), boundary_axis_mm=max_axis(step)[5::5],
                   speed_m_s=max_arm_norm(step) / (1000 * DT),
                   second_axis_mm=max_axis(second), second_norm_mm=max_arm_norm(second),
                   grip_step=jaw_step, grip_boundary_step=jaw_step[5::5])
    for j, axis in enumerate("xyz"):
        metrics[f"step_{axis}_mm"] = np.abs(step[..., j]).max(axis=1)
    return metrics


def trial(stem, method, seed):
    result = json.loads(stem.with_suffix(".json").read_text(encoding="utf8"))
    rows = [json.loads(line) for line in stem.with_suffix(".jsonl").read_text(encoding="utf8").splitlines()]
    n = len(rows)

    def check(ok, msg):
        if not ok:
            raise ValueError(f"{stem.name}: {msg}")

    check(result["kind"] == method and result["seed"] == seed, "method or seed mismatch")
    check(n > 0 and result["blocks"] == n, "incomplete episode")
    check(all(r["k"] == k for k, r in enumerate(rows)), "nonsequential block index")
    check(all(a["next_state"] == b["observation"] for a, b in zip(rows, rows[1:])), "state discontinuity")
    check(all(len(r["placed"]) == 3 and r["n"] == sum(r["placed"]) and
              r["pass_frame"] == (all(r["placed"]) and r["home"]) for r in rows), "score mismatch")
    check(all(result[k] == rows[-1][k] for k in ("n", "placed", "home", "stage", "clipped_commands")),
          "terminal score mismatch")
    check(result["success"] == (n >= 3 and all(r["pass_frame"] for r in rows[-3:])), "success mismatch")

    def states(name, shape):
        data = np.asarray([r[name] for r in rows], dtype=np.float64)
        check(data.shape == shape and np.isfinite(data).all(), f"invalid {name}")
        return pose(data)

    obs, _ = states("observation", (n, 14))
    end, end_grip = states("next_state", (n, 14))
    path, jaws = states("predicted", (n, 5, 14))
    xyz, grip = path.reshape(-1, 2, 3), jaws.reshape(-1, 2)
    sent, prior, flags = replay(xyz, grip)
    cumulative = np.cumsum(flags["any"])[4::5]
    check(np.array_equal(cumulative, [r["clipped_commands"] for r in rows]), "limit replay mismatch")

    # Each comparator uses its own observation and its own terminal command.
    line = np.linspace(obs, path[:, -1], 6, axis=1)[:, 1:5]
    deviation = max_arm_norm(path[:, :4] - line).ravel() * 1000
    metrics = motion_metrics(xyz, grip)
    metrics.update({"sent_" + k: v for k, v in motion_metrics(sent, np.clip(grip, 0., 3.)).items()})
    metrics.update(boundary_from_sent_axis_mm=max_axis(xyz - prior)[5::5] * 1000,
                   first_step_axis_mm=max_axis(xyz - prior)[::5] * 1000,
                   terminal_sent_error_mm=max_arm_norm(sent[4::5] - path[:, -1]) * 1000,
                   terminal_measured_error_mm=max_arm_norm(end - path[:, -1]) * 1000,
                   terminal_grip_error=np.abs(end_grip - jaws[:, -1]).max(axis=1),
                   grip_excess=np.maximum(0., np.maximum(-grip, grip - 3.)).max(axis=1),
                   first_four_linear_deviation_mm=deviation)
    counts = {k: int(v.sum()) for k, v in flags.items()}
    counts["rate_first_step"] = int(flags["rate"][::5].sum())
    # physics04 logs the stage *after* the planner advances.
    stages = ["scan"] + [r["stage"] for r in rows[:-1]]
    by_stage = Counter({s: 0 for s in stages})
    for s, count in zip(stages, flags["any"].reshape(n, 5).sum(axis=1)):
        by_stage[s] += int(count)
    score = dict(seed=seed, success=result["success"], placed=result["n"], home=result["home"],
                 reason=result.get("reason"), blocks=n, clipped_commands=counts["any"],
                 terminal_over_4mm=int((metrics["terminal_measured_error_mm"] > 4.).sum()))
    signature = (result["transport"], result["first_detections"], rows[0]["observation"])
    return signature, score, metrics, counts, by_stage


def stats(parts):
    samples = np.concatenate(parts)
    if not len(samples):
        return dict(n=0, p95=None, max=None)
    return dict(n=len(samples), p95=float(np.percentile(samples, 95)), max=float(samples.max()))


def analyse(folder, seeds=range(500, 510), methods=METHODS):
    seeds, methods = list(seeds), list(methods)
    if not seeds or len(set(seeds)) != len(seeds) or len(set(methods)) != len(methods) or len(methods) < 2:
        raise ValueError("Expected distinct seeds and at least two distinct methods")
    missing = [f"{m}_{s}.{ext}" for s in seeds for m in methods for ext in ("json", "jsonl")
               if not (folder / f"{m}_{s}.{ext}").is_file()]
    if missing:
        raise FileNotFoundError("Incomplete pairs: " + ", ".join(missing))
    signatures = {}
    reports = {}
    for method in methods:
        episodes = []
        values = defaultdict(list)
        limits, by_stage = Counter(), Counter()
        for seed in seeds:
            signature, score, metrics, counts, stages = trial(folder / f"{method}_{seed}", method, seed)
            if signatures.setdefault(seed, signature) != signature:
                raise ValueError(f"{method}_{seed}: transport, initial detections or state differ")
            episodes.append(score)
            for k, samples in metrics.items():
                values[k].append(samples)
            limits.update(counts)
            by_stage.update(stages)
        totals = {k: sum(e[k] for e in episodes) for k in
                  ("success", "placed", "home", "blocks", "clipped_commands", "terminal_over_4mm")}
        commands = totals["blocks"] * 5
        reports[method] = dict(**totals, trials=len(seeds), objects=3 * len(seeds), commands=commands,
                               clipped_fraction=limits["any"] / commands, limits=limits, clips_by_stage=by_stage,
                               failures=Counter(e["reason"] or "other" for e in episodes if not e["success"]),
                               metrics={k: stats(v) for k, v in values.items()}, episodes=episodes)
    return dict(environment="independent MuJoCo Table", dt_s=DT,
                pairing=dict(complete=True, seeds=seeds, methods=methods, paired_count=len(seeds),
                             checked=["seed", "transport", "first_detections", "initial_observation"]),
                notes=["Metrics pool all samples per method. Each sample takes the larger arm value.",
                       "XYZ axes are world coordinates. Axis means maximum absolute component.",
                       "Unprefixed motion metrics use predictions. sent_ uses replayed actuator commands.",
                       "Boundary excludes reset. first_step includes reset and uses prior sent command.",
                       "Terminal errors compare the fifth prediction with sent or measured block end.",
                       "First four deviations use same-block observation to predicted endpoint, XYZ only.",
                       "Limit categories may overlap. Each block cumulative count matches the log."],
                methods=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--first-seed", type=int, default=500)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    report = analyse(args.folder, range(args.first_seed, args.first_seed + args.count), args.methods)
    output = args.folder / "analysis.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    for name, summary in report["methods"].items():
        print(name, {k: v for k, v in summary.items() if not isinstance(v, (dict, list))})
    print(output)
