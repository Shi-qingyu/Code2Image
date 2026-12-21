"""Screen the six tabletop ball edits for visual issues, without judging physics.

Assumes one saturated ball per color against a neutral wall and wood. Coordinates
use a common 1024x576 canvas. Radii describe visible colored area, so cropping,
occlusion and highlights can bias them. Frame numbers in the manifest start at 1.
"""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from ..runtime import write_json


COLORS = ("red", "blue")
NEAR_PX = 8


def _ball(mask):
    # Ignore isolated color noise on the wood and count contact with a frame edge.
    h, w = mask.shape
    y, x = np.nonzero(mask)
    area = len(x) * (1024 / w) * (576 / h)
    if area < 300:
        return np.nan, np.nan, np.nan, 0
    edge = x.min() == 0 or y.min() == 0 or x.max() == w - 1 or y.max() == h - 1
    return (x.mean() + 0.5) * 1024 / w, (y.mean() + 0.5) * 576 / h, np.sqrt(area / np.pi), int(edge)


def _read(path):
    frames = imageio_ffmpeg.read_frames(
        path, pix_fmt="yuv420p", bits_per_pixel=12,
        input_params=["-threads", "2"], output_params=["-threads", "2"])
    meta = next(frames)
    w, h = meta["size"]
    samples = []
    for frame in frames:
        # YUV420 stores half-resolution blue/red difference planes after luma.
        # Suppress orange wood by hue so the shaded side of a red ball still counts.
        uv = np.frombuffer(frame, np.uint8, offset=w * h).reshape(2, h // 2, w // 2)
        cb, cr = uv.astype(np.int16) - 128
        samples.append((_ball((cr > 17) & (5 * cb + 3 * cr > 0)), _ball(cb > 13)))
    if not samples:
        raise ValueError(f"Empty video: {path}")
    return meta["fps"], np.asarray(samples)


def _compare(a, b):
    """Compare positions and apparent scale where both balls are detectable."""
    visible = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0])
    if not visible.any():
        return {"compared": 0}
    a, b = a[visible], b[visible]
    distance = np.linalg.norm(a[:, :2] - b[:, :2], axis=1)
    return dict(compared=len(a), center_p90_px=round(float(np.percentile(distance, 90)), 2),
                radius_ratio=round(float(np.median(a[:, 2] / b[:, 2])), 3))


def _clip(path, row, side, reference):
    flags = []
    fps, count = row["simulation_fps"], row.get("video_frames", row["simulation_frames"])
    rate, samples = _read(path)
    if rate != fps or len(samples) != count:
        flags.append(f"{side}.timeline")
    # Align at physical time zero, without stretching a longer H3 clip.
    idx = np.rint(np.arange(count) * rate / fps).astype(int)
    valid = idx < len(samples)
    aligned = np.full((count, 2, 4), np.nan)
    aligned[valid] = samples[idx[valid]]
    clip = dict(fps=rate, frames=len(samples))
    removed = side == "target" and row["id"] == "05_remove_blue"
    for i, color in enumerate(COLORS):
        ball = samples[:, i]
        visible = np.isfinite(ball[:, 0])
        label = f"{side}.{color}"
        if color == "blue" and (row["scene"] != "collision" or removed):
            if visible.any():
                flags.append(label + ".unexpected")
            continue
        summary = clip[color] = dict(missing=int((~visible).sum()), edge=int(ball[:, 3].sum()))
        for issue in ("missing", "edge"):
            if summary[issue]:
                flags.append(f"{label}.{issue}")
        if reference is not None:
            delta = _compare(aligned[:, i], reference[side][:, i])
            summary["vs_simulation"] = delta
            if delta.get("center_p90_px", 0) > 20 or abs(delta.get("radius_ratio", 1) - 1) > 0.25:
                flags.append(label + ".drift")
        summary["xy_radius_edge"] = np.where(np.isfinite(ball), ball.round(2), None).tolist()
    return clip, aligned, flags


def _pair(folder, row, reference=None):
    flags, clips, tracks = [], {}, {}
    for side, key in (("source", "source_video"), ("target", "edited_video")):
        clips[side], tracks[side], issues = _clip(folder / row[key], row, side, reference)
        flags.extend(issues)

    source, target = tracks["source"], tracks["target"]
    # A mass or restitution change is in effect from frame one, but cannot
    # affect the shared balls' motion before their first relevant contact.
    before = row.get("shared_motion_frames", row["applies_from_frame"] - 1)
    result = dict(id=row["id"], flags=flags, clips=clips)
    if before:
        result["before_edit"] = {}
        for i, color in enumerate(COLORS):
            if color not in clips["target"]:
                continue
            delta = _compare(target[:before, i], source[:before, i])
            result["before_edit"][color] = delta
            if delta.get("center_p90_px", 0) > NEAR_PX or abs(delta.get("radius_ratio", 1) - 1) > 0.1:
                flags.append(f"{color}.early_drift")
    distance = np.linalg.norm(target[:, 0, :2] - source[:, 0, :2], axis=1)
    # All six interventions change the red ball's path. Deletion also edits
    # the object count, which is checked separately even on short clips.
    result["red_difference_frames"] = int((distance[before:] > NEAR_PX).sum())
    if row["id"] != "05_remove_blue" and not np.any(distance[before:] > 2 * NEAR_PX):
        flags.append("no_visible_effect")
    if row["id"] in ("01_low_bounce", "02_low_gravity"):
        # Missing detections cannot count as evidence of identical positions.
        tail = int(np.cumprod(distance[::-1] <= NEAR_PX).sum())
        result["near_tail_frames"] = tail
        if tail >= row["simulation_fps"]:
            flags.append("long_near_tail")
    return result, tracks


def audit(root, *, include_h3=True, active=False):
    report = {"canvas": [1024, 576], "near_px": NEAR_PX}
    references = {}
    for name in ("pairs", "h3_pairs"):
        folder = root / name
        manifest = folder / ("active_manifest.json" if active else "manifest.json")
        if name == "h3_pairs" and (not include_h3 or not manifest.exists()):
            continue
        report[name] = []
        for row in json.loads(manifest.read_text("utf-8")):
            reference = references.get(row["id"]) if name == "h3_pairs" else None
            result, tracks = _pair(folder, row, reference)
            report[name].append(result)
            if name == "pairs":
                references[row["id"]] = tracks
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("outputs/counterfactual_pairs"))
    parser.add_argument("--active", action="store_true", help="check active_manifest.json and its excerpts")
    parser.add_argument("--output", type=Path, help="also save per-frame measurements to JSON")
    args = parser.parse_args(argv)
    report = audit(args.root, active=args.active)
    print("Visual screening only. Edge = color touches boundary. Counts are source/target red frames.")
    for name in ("pairs", "h3_pairs"):
        for pair in report.get(name, []):
            src, dst = pair["clips"]["source"], pair["clips"]["target"]
            tail = f" near_tail={pair['near_tail_frames']}" if "near_tail_frames" in pair else ""
            print(f"{name}/{pair['id']}  frames={src['frames']}/{dst['frames']} "
                  f"missing={src['red']['missing']}/{dst['red']['missing']} "
                  f"edge={src['red']['edge']}/{dst['red']['edge']}{tail}  "
                  + " ".join(pair["flags"]))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)


if __name__ == "__main__":
    main()
