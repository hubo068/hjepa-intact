"""Audit the four independent given-point sort_blocks resets in grasp04.py.

Run with python src/audit_grasp04.py runs/$RUN. Uses only recorded observations
for motion/contact/landing evidence. Commands provide tracking references.
Distances are measured between USD root positions (brick origin at its base).
"""
import argparse
import json
import math
from itertools import groupby
from pathlib import Path


CASES = {
    "base": ("yellow_brick", 0),
    "redx": ("red_brick", 1),
    "yel": ("yellow_brick", 0),
    "greenx": ("green_brick", 1),
}
PAPERS = {"yellow_brick": "yellow_paper", "red_brick": "pink_paper", "green_brick": "green_paper"}
BASE = dict(settle=20, approach=55, descend=30, align=15, close=20, lift=30,
            hold=20, release=20, withdraw=25)
PLACE = dict(settle=20, approach=45, descend=20, align=10, close=15, grip=10,
             lift=25, carry=35, lower=10, pause=5, open=15, wait=15)

# sort_blocks_builder.py and terms/terminations.py, strict inequalities.
LIMITS = (0.08, 0.12, 0.04)
SPEED_LIMIT = 0.5


def aligned(row, key):
    obj = row["object"][key]
    paper = row["object"][PAPERS[key]]
    return (all(abs(obj[i] - paper[i]) < limit for i, limit in enumerate(LIMITS))
            and math.hypot(*obj[7:10]) < SPEED_LIMIT)


def opposing(row):
    # The two active channels are the last two in this five-link sensor log.
    # Net forces alone do not identify the contacted object. Also test co-motion.
    left, right = row["contact"][-2:]
    a, b = math.hypot(*left), math.hypot(*right)
    return min(a, b) >= 1.0 and sum(x*y for x, y in zip(left, right)) <= -0.8*a*b


def check_input(tag, data):
    key, arm = CASES[tag]
    if (data["key"], data["arm"]) != (key, arm):
        raise ValueError(f"{tag}: unexpected block or arm")
    rows = data["rows"]
    groups = [(name, list(group)) for name, group in groupby(rows, key=lambda r: r["stage"])]
    counts = [(name, len(group)) for name, group in groups]
    expected = BASE if tag == "base" else PLACE
    if counts != list(expected.items()):
        raise ValueError(f"{tag}: incomplete or reordered timeline {counts}")
    for i, row in enumerate(rows):
        for name, n, width in (("ee", 2, 7), ("cmd", 2, 7), ("contact", 5, 3)):
            if len(row[name]) != n or any(len(v) != width or not all(map(math.isfinite, v))
                                         for v in row[name]):
                raise ValueError(f"{tag} row {i}: malformed {name}")
        for name in (*PAPERS, *PAPERS.values()):
            v = row["object"][name]
            if len(v) != 10 or not all(map(math.isfinite, v)):
                raise ValueError(f"{tag} row {i}: malformed {name}")
    stages = dict(groups)
    if data["point"] != stages["settle"][-1]["object"][key]:
        raise ValueError(f"{tag}: pick reference does not match settled state")
    return stages


def trial(tag, data):
    stages = check_input(tag, data)
    key, arm = CASES[tag]
    rows = data["rows"]
    place = tag != "base"
    end = {name: group[-1] for name, group in stages.items()}
    grip, preopen, opening, tail = (("grip", "pause", "open", "wait") if place else
                                    ("close", "hold", "release", "withdraw"))
    initial = data["point"]

    def block(r):
        return r["object"][key]

    def hand(r):
        return r["ee"][arm]

    def height(r):
        return (block(r)[2] - initial[2]) * 1000

    def xy_error(r):
        return math.dist(hand(r)[:2], block(r)[:2]) * 1000

    def track(r):
        return math.dist(hand(r)[:3], r["cmd"][arm][:3]) * 1000

    def travel(r):
        return math.dist(initial[:2], block(r)[:2]) * 1000

    def summary(group):
        r = group[-1]
        return dict(steps=len(group), opposing_steps=sum(map(opposing, group)),
                    height_end_mm=height(r), height_min_mm=min(map(height, group)),
                    height_max_mm=max(map(height, group)), gripper_end_rad=hand(r)[6],
                    endpoint_error_mm=track(r), aligned_steps=sum(aligned(t, key) for t in group))

    # Reference all heights to settle, excluding the initial simulated free fall.
    idle = max(math.dist(r["ee"][1-arm][:3], rows[0]["ee"][1-arm][:3]) for r in rows) * 1000
    down = (hand(end["approach"])[2] - hand(end["align"])[2]) * 1000
    drift = max(abs(height(r) - height(end[grip]) -
                    (hand(r)[2] - hand(end[grip])[2])*1000) for r in stages["lift"])
    held = stages["carry" if place else "hold"]
    released = stages[tail]
    final = rows[-1]
    drop = height(end[preopen]) - height(final)
    span = math.hypot(*(max(axis)-min(axis) for axis in zip(*(block(r)[:3] for r in released))))*1000
    contact_end = [math.hypot(*v) for v in end[grip]["contact"][-2:]]
    checks = dict(
        inactive_hand_stationary=idle < 1,
        approach=xy_error(end["approach"]) < 15 and hand(end["approach"])[6] > 4,
        descend=down > 50 and track(end["descend"]) < 10,
        align=xy_error(end["align"]) < 5 and track(end["align"]) < 5 and hand(end["align"])[6] > 4,
        close=hand(end["align"])[6] - hand(end["close"])[6] > 1,
        grasp_contact=opposing(end[grip]) and hand(end[grip])[6] < 3,
        lift=height(end["lift"]) > 40 and drift < 5 and all(map(opposing, stages["lift"]))
             and max(map(travel, stages["lift"])) < 5,
    )
    if place:
        checks.update(
            carry=min(map(height, held)) > 40 and all(map(opposing, held)) and travel(held[-1]) > 40,
            lower=height(end["carry"]) - height(end["lower"]) > 10
                  and min(map(height, stages["lower"])) > 25 and all(map(opposing, stages["lower"])),
            pause=min(map(height, stages["pause"])) > 25 and all(map(opposing, stages["pause"])),
        )
    else:
        checks["hold"] = (min(map(height, held)) > 40 and all(map(opposing, held))
                          and max(map(height, held)) - min(map(height, held)) < 5
                          and max(map(travel, held)) < 5)
    checks.update(
        open=hand(end[opening])[6] > 4 and max(math.hypot(*v) for v in end[opening]["contact"]) < 1,
        released=drop > 20 and all(hand(r)[6] > 4 and max(math.hypot(*v) for v in r["contact"]) < 1
                                   for r in released),
        landed=span < 2 and max(abs(height(r)) for r in released) < (12 if place else 3),
    )
    if place:
        checks["paper_alignment"] = all(aligned(r, key) for r in released)
    else:
        checks["returned_to_pick_xy"] = travel(final) < 5

    paper = final["object"][PAPERS[key]]
    return dict(
        key=key, arm=("left", "right")[arm], steps=len(rows), checks=checks,
        pickup_and_release_pass=all(checks.values()), stages={s: summary(g) for s, g in stages.items()},
        inactive_hand_max_translation_mm=idle, descent_mm=down, align_xy_error_mm=xy_error(end["align"]),
        grip_end_forces_N=contact_end, lift_max_vertical_slip_mm=drift,
        height_before_open_mm=height(end[preopen]), drop_mm=drop, final_xy_travel_mm=travel(final),
        tail_position_span_mm=span, tail_max_speed_m_s=max(math.hypot(*block(r)[7:]) for r in released),
        final_speed_m_s=math.hypot(*block(final)[7:]), paper=PAPERS[key],
        final_object_minus_paper_mm=[(x-y)*1000 for x, y in zip(block(final)[:3], paper[:3])],
        final_pairs={k: aligned(final, k) for k in PAPERS},
        simultaneous_three_steps=sum(all(aligned(r, k) for k in PAPERS) for r in rows),
        # Withdraw occurs after release. Report its tracking separately.
        withdraw_endpoint_within_10mm=None if place else track(final) < 10,
    )


def audit(root):
    cases = {tag: trial(tag, json.loads((root / (tag+".json")).read_text(encoding="utf8")))
             for tag in CASES}
    return dict(
        scope="Four independent given-point resets. Recomputed block-paper tests only. No official episode score.",
        official_pair_limits=dict(abs_xyz_m=LIMITS, speed_m_s=SPEED_LIMIT, comparison="strictly below"),
        diagnostic_rules="Net-force pair >=1 N each with cosine <= -0.8 plus observed co-motion. "
                         "Lift >40 mm, vertical slip <5 mm. Landing span <2 mm over entire final stage. "
                         "Endpoint tracking after release reported separately.",
        cases=cases, passed=sum(c["pickup_and_release_pass"] for c in cases.values()),
        independent_placements_passed=sum(c["pickup_and_release_pass"] for k, c in cases.items() if k != "base"),
        simultaneous_three_steps=sum(c["simultaneous_three_steps"] for c in cases.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    result = audit(root)
    output = root / "grasp_check.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    for tag, case in result["cases"].items():
        print(tag, "failed checks", [k for k, v in case["checks"].items() if not v],
              "withdraw within 10 mm", case["withdraw_endpoint_within_10mm"])
    print(output)
