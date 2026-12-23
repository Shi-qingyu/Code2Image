"""Screen-space timing proxies for the complex tabletop scenes, in seconds.

No reference time is used to search for events. Each color must identify a
single object. Camera motion, cropping or color changes can mimic an event.
"""

from contextlib import closing
from pathlib import Path

import imageio_ffmpeg
import numpy as np


def _blob(mask):
    """Median center, area-equivalent radius and robust vertical extent."""
    y, x = np.nonzero(mask)
    missing = (np.nan,) * 4
    if len(x) < 12 or len(x) > .20 * mask.size:
        return missing
    # Drop isolated colored specks, rejecting a widely dispersed color mask.
    r = np.sqrt(len(x) / np.pi)
    keep = np.hypot(x - np.median(x), y - np.median(y)) < 3 * r
    if keep.mean() < .7:
        return missing
    y, x = y[keep], x[keep]
    return np.median(x), np.median(y), np.sqrt(len(x) / np.pi), 1 + np.ptp(np.percentile(y, [3, 97]))


def _tracks(video, seconds):
    # Normalize the spatial resolution only. Never stretch the model's timeline.
    with closing(imageio_ffmpeg.read_frames(str(video), input_params=["-threads", "2"],
                                           output_params=["-vf", "scale=512:288", "-threads", "2"])) as frames:
        meta = next(frames)
        fps = meta["fps"]
        samples = []
        for i, frame in enumerate(frames):
            if i / fps >= seconds:
                break
            rgb = np.frombuffer(frame, np.uint8).reshape(288, 512, 3).astype(np.int16)
            r, g, b = np.moveaxis(rgb, -1, 0)
            # Suppress warm wood and the orange/gold panel.
            red = (r > 65) & (r - g > 32) & (r - b > 32) & (3 * (g - b) < r - b)
            blue = (b > 55) & (b - g > 24) & (b - r > 28)
            samples.append((_blob(red), _blob(blue)))
    return fps, np.asarray(samples).reshape(-1, 2, 4)


def _occlusion(red, blue, fps):
    """Bracket a sustained gap in red visibility by rightward travel."""
    n = max(2, round(.1 * fps))
    seen = np.isfinite(red[:, 0])
    edges = np.flatnonzero(np.diff(np.r_[False, ~seen, False]))
    gaps = []
    for start, end in edges.reshape(-1, 2):
        if start < n or end + n > len(red) or end - start < n:
            continue
        before, after = red[start-n:start], red[end:end+n]
        if np.median(after[:, 0]) - np.median(before[:, 0]) > np.median(red[seen, 2]) * 2:
            gaps.append((int(start), int(end)))
    # Multiple disappearances cannot be assigned confidently to a single panel.
    events = {}
    if len(gaps) == 1:
        events["hidden"], events["revealed"] = gaps[0]

    # Near contact is a local minimum bracketed by approach and separation.
    # A stalled pair or a path ending at its closest point is inconclusive.
    distance = np.linalg.norm(red[:, :2] - blue[:, :2], axis=1)
    radii = red[:, 2] + blue[:, 2]
    valid = (red[:, 0] < blue[:, 0]) & (np.arange(len(red)) >= events.get("revealed", 0))
    if valid.any():
        i = int(np.argmin(np.where(valid, distance, np.inf)))
        span = max(n + 1, round(.4 * fps))
        farther = valid & (distance > distance[i] + .1 * radii[i])
        if (distance[i] <= 1.3 * radii[i] and valid[max(0, i-1):i+2].all()
                and farther[max(0, i-span):i].sum() >= n and farther[i+1:i+span+1].sum() >= n):
            events["impact"] = i
    return events


def _cap_fall(blue, fps):
    """First sustained descent by half the cap's initial visible height."""
    n = max(2, round(.1 * fps))
    if len(blue) < 2*n or not np.isfinite(blue[:n]).all():
        return {}
    _, y, _, height = np.median(blue[:n], axis=0)
    below = blue[:, 1] >= y + height / 2
    for i in range(n, len(blue) - n + 1):
        if below[i:i+n].all():
            if not np.isfinite(blue[i-1, 1]):
                return {}  # The crossing happened during a tracking gap.
            return {"cap_fall": i}
    return {}


def measure(world: dict, video: Path) -> dict:
    """Report reference, estimate and signed delay. Missing estimates stay null.

    Domino tilt and impact on the tower base need manual inspection.
    """
    milestones = world.get("milestones", [])
    family = world.get("family", world.get("id"))
    times = {}
    if milestones and family in ("occlusion", "tower"):
        fps, tracks = _tracks(video, world["frames"] / world["fps"])
        events = (_occlusion(tracks[:, 0], tracks[:, 1], fps) if family == "occlusion"
                  else _cap_fall(tracks[:, 1], fps))
        times = {name: frame / fps for name, frame in events.items()}
    result = {}
    for item in milestones:
        name, ref = item["name"], item["time"]
        key, estimate = "event_" + name, times.get(name)
        result[key + "_ref_s"] = ref
        result[key + "_s"] = estimate
        result[key + "_delta_s"] = None if estimate is None or ref is None else estimate - ref
    return result
