"""Replay first episodes recorded by bench44 without loading the simulator.

    python src/video44.py v044_fr
    python src/video44.py runs/v044_fr --slots 0 1 3 --out review.mp4

Each frame shows the observation BEFORE the next command packet. The logged
sent commands include any intervention. Brick poses and scores are offline
annotations only. No camera frame is repeated or taken from a later reset.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


SIZE = (1440, 810)
CASES = {
    "clean": "Unperturbed sort  /  No injected error",
    "monitor": "Unperturbed sort  /  Earlier approach timing",
    "wrong": "Wrong color  /  First red pick sent to green",
    "weak": "Weak grip  /  Reduced closure on first pick",
    "weak30": "Weak grip  /  Reduced closure on first pick",
    "blind_retry": "Miss with front camera blocked during retry",
    "cover": "Front camera blocked at startup",
}
BRICKS = ("red", "yellow", "green")
INK = ("#ff8586", "#ffda71", "#74e0ac")
WHITE, SOFT, AQUA, GOLD = "#f3f8fc", "#a7bbd1", "#6bdfd6", "#ffce86"
PANEL = "#172839"


def episodes(folder, slots=None):
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    info = {r["i"]: r for r in results if r is not None}
    if slots is None:
        slots = [i for case in CASES for i, r in sorted(info.items()) if r["case"] == case
                 and (case != 'clean' or (folder / f"{i}_001_0.jpg").is_file())]
    if not slots or len(set(slots)) != len(slots) or any(i not in info for i in slots):
        raise ValueError(f"Select distinct completed slots from {sorted(info)}")
    grouped = {i: [] for i in slots}
    with (folder / "trace.jsonl").open(encoding="utf-8") as source:
        for line in source:
            r = json.loads(line)
            i = r["i"]
            if i in grouped and 0 <= 5 * r["q"] < info[i]["steps"]:
                grouped[i].append(r)
    for i in slots:
        rows = grouped[i]
        result = info[i]
        count = (result["steps"] + 4) // 5
        if not count or [r["q"] for r in rows] != list(range(count)):
            raise ValueError(f"Slot {i} has a missing, duplicate or unordered query")
        for r in rows:
            for cam in (0, 2):
                image = folder / f"{i}_{r['q']:03}_{cam}.jpg"
                if not image.is_file():
                    raise FileNotFoundError(f"Need dense bench44 camera logs. Missing {image}")
        yield result, rows


@lru_cache(None)
def font(size, bold=False):
    for path in (
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    raise RuntimeError("Install DejaVu Sans or specify a local font in video44.py")


def label(draw, pos, text, size=20, color=WHITE, bold=False, width=None):
    face = font(size, bold)
    while width and size > 12 and draw.textlength(text, font=face) > width:
        size -= 1
        face = font(size, bold)
    draw.text(pos, text, fill=color, font=face, anchor="lt")


def update_note(row, previous):
    """Keep brief decisions readable between the controller's sparse events."""
    note = previous
    for event in row["events"]:
        k = event["kind"]
        if k == "grasp":
            note = {
                "wrong_color": "Wrist color differs from the requested block",
                "empty": "Empty grasp detected",
                "uncertain": "Grasp uncertain",
                "loaded": "Controller reports a held block",
            }.get(event["verdict"], event["verdict"])
        elif k == "redirect":
            note = f"Wrong color detected. Redirecting to {event['observed']} paper"
        elif k == "reacquired":
            note = f"{event['color'].title()} block located again. Retrying the pick"
        elif k == "released":
            note = f"{event['color'].title()} release sequence complete"
        else:
            note = {
                "hold_for_vision": "Waiting for a stable front view",
                "acquire": "Blocks and paper located",
                "lost_contact": "Possible contact loss. Stopping the transfer",
                "short_back": "Possible loss of contact. Shortening the retreat",
                "contact_conflict": "Jaw and wrist disagree. Holding to check again",
                "overlap": "Right arm retreats while left arm approaches",
                "already_on_paper": "Controller found the block on its paper",
                "out_of_reach": "Approach stopped after a tracking error",
                "workspace_reject": "Pick outside the working area",
                "failed_twice": "Two attempts exhausted",
                "missing": "Could not locate the block again",
                "end_plan": "Controller sequence complete",
            }.get(k, note)
    return note


def draw_heights(draw, samples):
    """Plot root z in the environment frame, directly from the query snapshots."""
    draw.rectangle((992, 438, 1416, 633), fill=PANEL)
    label(draw, (1010, 455), "OFFLINE TRUTH    /    BRICK BASE Z (mm)", 16, SOFT, True, 390)
    lo = min(-250, min(min(v) for v in samples) - 5)
    hi = max(-155, max(max(v) for v in samples) + 5)
    for y in (492, 527, 562):
        draw.line((1010, y, 1398, y), fill="#334a60", width=1)
    start = max(0, len(samples) - 42)
    for k, name in enumerate(BRICKS):
        points = [(1398 - (len(samples)-1-t)*9, 562 - 70*(samples[t][k]-lo)/(hi-lo))
                  for t in range(start, len(samples))]
        if len(points) > 1:
            draw.line(points, fill=INK[k], width=3)
        x, y = points[-1]
        draw.ellipse((x-4, y-4, x+4, y+4), fill=INK[k])
        x = 1010 + 132*k
        label(draw, (x, 580), name.upper(), 14, INK[k], True)
        label(draw, (x, 600), f"{samples[-1][k]:+.1f}", 21, WHITE, True)


def frames(folder, result, rows):
    note = "Waiting for the scene to settle"
    heights = []
    slot = result["i"]
    case = result["case"]
    ok = result["success"]
    for r in rows:
        q = r["q"]
        t = 5*q
        # A slot can terminate part way through a five-step packet.
        n = min(5, result["steps"] - t)
        obs = r["obs"]
        sent = r["sent"][n-1]
        image = Image.new("RGB", SIZE, "#0c1927")
        draw = ImageDraw.Draw(image)
        label(draw, (24, 17), CASES.get(case, case.replace("_", " ").title()), 29, WHITE, True, 890)
        label(draw, (24, 62), f"ManipArena   /   sort_blocks     /     Seed {result['seed']}     /     Slot {slot}     /     {result['variant']}",
              18, SOFT, width=850)
        outcome = "SUCCESS" if ok else "INCOMPLETE"
        label(draw, (992, 20), f"Offline result    {outcome}", 23, AQUA if ok else GOLD, True, 420)
        label(draw, (992, 62), f"Query {q:03}    /    Step {t} of {result['steps']}    /    {t/30:.2f} s",
              18, SOFT, width=420)
        for cam, left, dims in ((0, 24, (944, 531)), (2, 992, (424, 318))):
            with Image.open(folder / f"{slot}_{q:03}_{cam}.jpg") as src:
                image.paste(src.convert("RGB").resize(dims, Image.Resampling.LANCZOS), (left, 102))
            name = "FRONT" if cam == 0 else "RIGHT WRIST"
            draw.rectangle((left, 102, left + (100 if cam == 0 else 156), 135), fill="#142736")
            label(draw, (left+12, 112), name, 15, AQUA, True)
        if "mask" in r["stress"]:
            label(draw, (260, 350), "Front camera masked by test", 26, GOLD, True)
        heights.append([1000*r["objects"][name+"_brick"][2] for name in BRICKS])
        draw_heights(draw, heights)

        draw.rectangle((24, 650, 968, 758), fill=PANEL)
        draw.rectangle((992, 650, 1416, 758), fill=PANEL)
        note = update_note(r, note)
        leg = r["leg"].upper() if r["leg"] else "START"
        side = "RIGHT" if r["arm"] else "LEFT"
        action = r["stage"].replace("_", " ").upper()
        stage = f"{side} ARM    /    {leg}    /    TRY {r['attempt']}    /    {action}" if r["leg"] else action
        if any(v != "mask" for v in r["stress"]):
            stage += "    /    TEST COMMAND"
        label(draw, (42, 670), stage, 18, AQUA, True, 900)
        label(draw, (42, 708), note, 24, GOLD, True, 900)
        jaw = 7*r["arm"]+6
        label(draw, (1010, 668), f"{side} JAW    /    RAW UNITS", 16, SOFT, True)
        label(draw, (1010, 699), f"Measured now     {obs[jaw]:.5f}", 19, WHITE, width=385)
        label(draw, (1010, 726), f"Command for step {t+n}     {sent[jaw]:.5f}", 19, AQUA, width=385)
        draw.rectangle((24, 780, 1416, 787), fill="#334a60")
        draw.rectangle((24, 780, 24+round(1392*(q+1)/len(rows)), 787), fill=AQUA)
        yield image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Run name under runs/ or path to the recorded batch")
    parser.add_argument("--slots", type=int, nargs="+", help="Slot numbers in playback order")
    parser.add_argument("--out", type=Path, help="Default is RUN/recovery44.mp4")
    args = parser.parse_args()
    root = Path(args.run)
    if not root.is_dir():
        root = Path("runs") / root
    clips = list(episodes(root, args.slots))
    out = args.out or root / "recovery44.mp4"
    import imageio_ffmpeg
    writer = imageio_ffmpeg.write_frames(
        str(out), SIZE, fps=6, codec="libx264", pix_fmt_in="rgb24", quality=8,
        macro_block_size=2, output_params=["-threads", "2", "-movflags", "+faststart"])
    writer.send(None)
    try:
        for result, rows in clips:
            for image in frames(root, result, rows):
                writer.send(image.tobytes())
            print(f"slot {result['i']}   {result['case']}   {len(rows)} frames")
    finally:
        writer.close()
    total = sum(len(rows) for _, rows in clips)
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError("No video written")
    encoded, duration = imageio_ffmpeg.count_frames_and_secs(str(out))
    if encoded != total:
        raise RuntimeError(f"Encoded {encoded} frames but expected {total}")
    print(f"{out}   {encoded} frames   {duration:.2f} s")


if __name__ == "__main__":
    main()
