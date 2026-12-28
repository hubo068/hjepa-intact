"""Review a ManipArena training episode. Event markers are visual review aids."""

from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np


def grip_events(state):
    """Hysteresis on recorded gripper values, without assuming a successful grasp."""
    result = {}
    masks = []
    for arm, j in (("left", 0), ("right", 7)):
        grip = state[:, j + 6]
        p05, p95 = np.percentile(grip, [5, 95])
        lo, hi = p05 + np.array([0.35, 0.65]) * (p95 - p05)
        active = bool(p95 - p05 >= 0.5)  # ignore small fluctuations on the idle arm
        high = np.zeros(len(grip), dtype=bool)
        events = []
        if active:
            start = None
            for i, g in enumerate(grip):
                if g >= hi and start is None:
                    start = i
                elif g <= lo and start is not None:
                    if i - start >= 3:
                        high[start:i] = True
                        peak = start + int(np.argmax(state[start:i, j + 2]))
                        events.append(dict(high=start, peak_z=peak, low=i,
                                           dz=float(state[peak, j + 2] - state[start, j + 2])))
                    start = None
            if start is not None:
                high[start:] = True
        masks.append(high)
        result[arm] = dict(active=active, p05=float(p05), p95=float(p95),
                           low_threshold=float(lo), high_threshold=float(hi),
                           high_frames=int(high.sum()), cycles=events)
    result["both_high_frames"] = int((masks[0] & masks[1]).sum())
    result["interpretation"] = ("Candidates only. High may indicate closing. Peak Z is the "
                                "arm's highest Z during a high interval, not proof of lift.")
    return result


def _keyframes(summary, n, fps):
    cycles = [(e["high"], arm, e) for arm in ("left", "right")
              for e in summary[arm]["cycles"] if e["high"] > 0]
    if not cycles:
        return {int(i): "sample" for i in np.linspace(0, n - 1, 5)}
    _, arm, event = min(cycles, key=lambda x: x[0])
    return {0: "start", max(0, event["high"] - round(fps / 2)): "approach?",
            event["peak_z"]: f"{arm} peak Z", event["high"]: f"{arm} close?",
            event["low"]: f"{arm} release?", n - 1: "end"}


def replay(paths, state, action, time, out, fps=20):
    """Save <out>.mp4 and <out>.jpg. Match one ordered frame per row, ignoring video tails."""
    import av
    import cv2
    import imageio_ffmpeg

    n = len(state)
    if len(paths) != 3 or not n or n != len(time) or n != len(action):
        raise ValueError("Expected three views and equally long state, action, timestamp arrays")
    out = Path(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    summary = grip_events(state)
    keys = _keyframes(summary, n, fps)
    summary["review_frames"] = keys
    errors = np.zeros(3)
    w, h = 384, 288
    width, height = 3 * w, h + 208
    bg, white, mint, gold = (35, 26, 18), (245, 241, 235), (190, 232, 87), (83, 191, 255)

    def label(img, x, y, text, color=white, scale=0.54):
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    rows = []
    with ExitStack() as stack:
        streams = [stack.enter_context(av.open(str(path))) for path in paths]
        readers = [stream.decode(video=0) for stream in streams]
        writer = stack.enter_context(closing(imageio_ffmpeg.write_frames(
            str(out.with_suffix(".mp4")), (width, height), pix_fmt_in="bgr24",
            fps=fps, codec="libx264", quality=None, macro_block_size=1,
            output_params=["-crf", "19", "-preset", "veryfast", "-threads", "2",
                           "-movflags", "+faststart"])))
        writer.send(None)
        for i, t in enumerate(time):
            canvas = np.full((height, width, 3), bg, np.uint8)
            label(canvas, 16, 27, out.name, mint, 0.63)
            label(canvas, 388, 27, f"Frame {i:04d} / {n-1:04d}     {t:6.2f} s")
            label(canvas, 880, 27, keys.get(i, ""), gold)
            for k, (reader, name) in enumerate(zip(readers, ("FRONT", "LEFT WRIST", "RIGHT WRIST"))):
                frame = next(reader, None)
                if frame is None or frame.time is None or abs(frame.time - t) > 0.5 / fps:
                    raise ValueError(f"{paths[k]}: missing or mismatched video PTS at row {i}, t={t}")
                errors[k] = max(errors[k], abs(frame.time - t))
                x = k * w
                label(canvas, x + 16, 54, name, mint, 0.47)
                scale = min(w/frame.width, h/frame.height)
                vw, vh = round(frame.width*scale), round(frame.height*scale)
                xx, yy = x+(w-vw)//2, 64+(h-vh)//2
                canvas[yy:yy+vh, xx:xx+vw] = cv2.resize(frame.to_ndarray(format="bgr24"), (vw, vh),
                                                        interpolation=cv2.INTER_AREA)
            for j, arm, current in ((0, "LEFT", 28), (7, "RIGHT", 49)):
                x = 14 if j == 0 else width // 2 + 14
                y = h + 93
                amps = np.linalg.norm(state[i, current:current+7])
                label(canvas, x, y, f"{arm}      Joint current norm {amps:.3f}", mint)
                for c, name in enumerate(("X", "Y", "Z", "Roll", "Pitch", "Yaw", "Grip")):
                    xx = x + 75 + c * 67
                    label(canvas, xx + 6, y + 26, name, white, 0.45)
                    label(canvas, xx, y + 51, f"{state[i, j+c]: .3f}", white, 0.44)
                    label(canvas, xx, y + 76, f"{action[i, j+c]: .3f}", gold, 0.44)
                label(canvas, x, y + 51, "State", white, 0.48)
                label(canvas, x, y + 76, "Action", gold, 0.48)
            canvas[-5:, :round(width * (i + 1) / n)] = mint
            writer.send(canvas.tobytes())
            if i in keys:
                panel = canvas[:64+h].copy()
                panel[:37] = bg
                label(panel, 16, 26, f"{i:04d}    {t:5.2f} s     {keys[i]}", gold)
                for j, x, arm in ((0, 385, "L"), (7, 769, "R")):
                    label(panel, x + 12, 26, f"{arm}  Z {state[i,j+2]:.3f}    Grip "
                          f"{state[i,j+6]:.2f} / {action[i,j+6]:.2f}", white, 0.51)
                rows.append(panel)
    header = np.full((46, width, 3), bg, np.uint8)
    label(header, 16, 30, out.name, mint, 0.63)
    label(header, 380, 30, "Grip = state / action      |      ? = unverified event candidate")
    if not cv2.imwrite(str(out.with_suffix(".jpg")), np.vstack([header, *rows])):
        raise OSError(f"Could not save contact sheet for {out}")
    with av.open(str(out.with_suffix(".mp4"))) as video:
        if video.streams.video[0].frames != n:
            raise ValueError(f"Unexpected encoded frame count for {out}")
    summary["max_abs_pts_error_seconds"] = errors.tolist()
    summary["frames"] = n
    return summary
