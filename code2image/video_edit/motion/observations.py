"""Source-only box tracking for the full PhyCoVE replay set."""

import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image

from ..cache import read, digest
from . import frames


def decode(source, directory, samples):
    """Decode once per source. Use half-resolution RGB for matching and previews."""
    raw = subprocess.check_output([
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-xerror", "-threads", "2",
        "-i", str(source), "-map", "0:v:0", "-filter_threads", "1", "-vf", "scale=640:360",
        "-threads", "1", "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ])
    rgb = np.frombuffer(raw, dtype=np.uint8).reshape(96, 360, 640, 3)
    paths = {}
    for i, image in enumerate(rgb):
        paths[i] = directory / f"{i:05d}.jpg"
        Image.fromarray(image).save(paths[i], quality=91)
    video = dict(num_frames=len(rgb), fps=24, width=1280, height=720)
    indices = frames.sample(paths, samples)
    frames.montage(paths, indices, video, directory / "source.jpg")
    return rgb, paths, indices, video


def _interpolate(spec):
    w, h, anchors = spec
    knots = np.array([tuple(p) if len(p) == 5 else (*p, w, h) for p in anchors], dtype=float)
    t = knots[:, 0]
    if np.any(np.diff(t) <= 0) or t[0] < 0 or t[-1] > 95 or np.min(knots[:, 3:]) <= 0:
        raise ValueError(f"Invalid source keyframes {spec}")
    values = np.stack([np.interp(np.arange(96), t, column) for column in knots[:, 1:].T], axis=1)
    return values * 4, t.astype(int)


def _refine(gray, xywh, anchors):
    """Match small patches to adjacent observations within a bounded search window."""
    import cv2

    residual = np.zeros((96, 2))
    hits = 0
    for left, right in zip(anchors, anchors[1:]):
        if right == left + 1 or np.linalg.norm(xywh[right, :2] - xywh[left, :2]) < 6:
            continue
        for j in range(left + 1, right):
            k = left if j - left <= right - j else right
            x, y, w, h = np.rint(xywh[k] / 2).astype(int)
            if min(w, h) < 7 or max(w, h) > 240:
                continue
            u, v = min(40, w // 2), min(40, h // 2)
            if x-u < 0 or y-v < 0 or x+u > 640 or y+v > 360:
                continue
            patch = gray[k, y-v:y+v, x-u:x+u]
            if patch.std() < 6:
                continue
            a, b = np.rint(xywh[j, :2] / 2).astype(int)
            radius = min(42, max(8, (w+h)//3))
            x0, x1 = max(0, a-u-radius), min(640, a+u+radius)
            y0, y1 = max(0, b-v-radius), min(360, b+v+radius)
            if x1-x0 < 2*u or y1-y0 < 2*v:
                continue
            window = gray[j, y0:y1, x0:x1]
            response = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
            _, score, _, (dx, dy) = cv2.minMaxLoc(response)
            if score > .68:
                hits += 1
                residual[j] = np.array([x0+u+dx-a, y0+v+dy-b]) * 2 * min(1., (score-.68)*5)
    correction = np.column_stack([np.convolve(col, [.25,.5,.25], mode="same") for col in residual.T])
    correction[anchors] = 0
    xywh[:, :2] += correction
    return hits


def cached(source, folder):
    """Ignore missing caches. Never combine a track with a different source clip."""
    if not (folder / "tracks.json").exists():
        return {}
    for name, path in (("prepare", source), ("track", folder / "tracks.json")):
        receipt = folder / ".stages" / (name + ".json")
        if not receipt.is_file():
            return {}
        record = read(receipt)
        expected = (record["inputs"]["source"] if name == "prepare"
                    else record["sha256"]["tracks.json"])
        if digest(path) != expected:
            raise ValueError(f"Source cache mismatch for {source}")
    result = {}
    for r in read(folder / "tracks.json")["tracks"]:
        if r["status"] == "visible":
            result.setdefault(r["id"], np.full((96, 4), np.nan))[r["frame_index"]] = r["bbox_px"]
    return result


def estimate(rgb, specs, bindings, detections):
    import cv2

    cv2.setNumThreads(1)
    gray = np.stack([cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in rgb])
    added = {s[1:] for targets in bindings.values() for s in targets.split() if s.startswith("+")}
    motion, provenance = {}, {}
    for key, spec in specs.items():
        if key in added:
            continue
        xywh, anchors = _interpolate(spec)
        hits = _refine(gray, xywh, anchors)
        xy, half = xywh[:, :2], xywh[:, 2:] / 2
        boxes = np.column_stack((xy-half, xy+half))
        used = 0
        if key in detections:
            det = detections[key]
            # Require agreement with the annotated object to reject SAM identity switches.
            error = np.linalg.norm((det[:, :2] + det[:, 2:]) / 2 - xy, axis=1)
            size = (det[:, 2:] - det[:, :2]) / xywh[:, 2:]
            match = (error < np.maximum(24, np.linalg.norm(half, axis=1))) & (
                (size > .45) & (size < 2.2)).all(axis=1)
            boxes[match] = det[match]
            used = int(match.sum())
        motion[key] = boxes.astype(np.float32)
        provenance[key] = dict(keyframes=anchors.tolist(), template_matches=hits, sam_frames=used)
    return motion, provenance


def placement(spec):
    xywh, anchors = _interpolate(spec)
    xy, half = xywh[:, :2], xywh[:, 2:] / 2
    return [[int(i), *(xy[i]-half[i]).tolist(), *(xy[i]+half[i]).tolist()] for i in anchors]
