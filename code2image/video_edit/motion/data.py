"""Object metadata and dense, zero-based pixel tracks shared by both sides of the worker."""

from collections import Counter
from copy import deepcopy
import math
from pathlib import Path
import re

import numpy as np


def load_motion(source):
    """Read an NPZ without pickle, or copy a mapping of NumPy arrays / tensors."""
    if isinstance(source, (str, Path)):
        with np.load(source, allow_pickle=False) as archive:
            return load_motion(dict(archive))
    motion = {}
    for key, value in source.items():
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        a = np.asarray(value)
        if a.dtype.kind not in "fiu":
            raise ValueError(f"{key}: expected real numeric coordinates")
        # Subpixel editing requires floating point even for integral detector outputs.
        motion[key] = a.copy() if a.dtype.kind == "f" else a.astype(np.float64)
    return motion


def object_info(info, keys=None):
    """Bind instance IDs to NPZ keys once. Never infer identities from array order."""
    info = deepcopy(info)
    video = info["video"]
    for field in ("num_frames", "width", "height"):
        if type(video[field]) is not int or video[field] <= 0:
            raise ValueError(f"Invalid video.{field}")
    fps = video["fps"]
    if type(fps) not in (float, int) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive finite video.fps")
    objects = info["objects"]
    if not objects or len(set(str(o["id"]) for o in objects)) != len(objects):
        raise ValueError("Supply objects with distinct IDs")
    counts = Counter(o["category"] for o in objects)
    used = set()
    for obj in objects:
        category, identifier = obj["category"], str(obj["id"])
        if obj["representation"] not in {"bbox", "center_radius", "skeleton", "points"}:
            raise ValueError(f"{identifier}: unsupported representation")
        if type(obj.get("editable", True)) is not bool:
            raise ValueError(f"{identifier}: editable must be boolean")
        key = obj.get("key")
        if key is None:
            candidates = [identifier]
            if counts[category] == 1:
                candidates.insert(0, category)
                if category == "basketball_hoop":
                    candidates.append("hoop")
            key = next((k for k in candidates if keys is None or k in keys), None)
        if (not isinstance(key, str) or not re.fullmatch(r"[\w-][\w.-]*", key)
                or key in {"file", "allow_pickle"} or key in used):
            raise ValueError(f"{identifier}: specify a unique, filename-safe object.key matching the NPZ")
        used.add(key)
        obj["key"] = key
    if keys is not None and set(keys) != used:
        raise ValueError(f"Object keys and motion disagree: {set(keys) ^ used}")
    return info


def check_motion(motion, info, source=None):
    """NaN encodes a missing box, circle or individual (x,y) point, never half a point."""
    n = info["video"]["num_frames"]
    if not isinstance(motion, dict) or motion.keys() != {o["key"] for o in info["objects"]}:
        raise ValueError("Motion must contain exactly the configured object keys")
    for obj in info["objects"]:
        key, kind = obj["key"], obj["representation"]
        values = motion[key]
        if not isinstance(values, np.ndarray) or values.dtype.kind != "f":
            raise ValueError(f"{key}: expected a floating point array")
        if source is not None:
            before = source[key]
            if values.shape != before.shape or values.dtype != before.dtype:
                raise ValueError(f"{key}: preserve {before.shape} and {before.dtype}")
            removal = obj.get("remove_from")
            if removal is not None:
                if type(removal) is not int or not 0 <= removal < n:
                    raise ValueError(f"{key}: invalid removal frame")
                if not np.isnan(values[removal:]).all() or not np.array_equal(
                        values[:removal], before[:removal], equal_nan=True):
                    raise ValueError(f"{key}: preserve history and remove from frame {removal}")
            elif np.any(np.isfinite(before) & np.isnan(values)):
                raise ValueError(f"{key}: edit removed observed coordinates")
            if not obj.get("editable", True) and not np.array_equal(before, values, equal_nan=True):
                raise ValueError(f"{key}: this object is locked")
        if kind in ("skeleton", "points"):
            if values.ndim != 3 or values.shape[0] != n or values.shape[1] == 0 or values.shape[2] != 2:
                raise ValueError(f"{key}: expected ({n}, K, 2)")
            for edge in obj.get("edges", ()):
                if len(edge) != 2 or any(type(i) is not int or not 0 <= i < values.shape[1] for i in edge):
                    raise ValueError(f"{key}: edge indices must reference existing points")
        else:
            shape = (n, 4 if kind == "bbox" else 3)
            if values.shape != shape:
                raise ValueError(f"{key}: expected {shape}, got {values.shape}")
            if kind == "bbox" and np.any(values[:, 2:] <= values[:, :2]):
                raise ValueError(f"{key}: expected positive-area xyxy boxes")
            if kind == "center_radius" and np.any(values[:, 2] <= 0):
                raise ValueError(f"{key}: expected positive radii")
        missing = np.isnan(values)
        if np.any(np.isinf(values)) or np.any(missing.any(-1) != missing.all(-1)):
            raise ValueError(f"{key}: infinite or partially missing coordinates")


def boxes(values):
    """Convert all supported tracks to xyxy. Ignore unobserved joints."""
    if values.ndim == 3:
        low = np.fmin.reduce(values, axis=1)
        high = np.fmax.reduce(values, axis=1)
        return np.concatenate((low, high), axis=1)
    if values.shape[1] == 3:
        xy, r = values[:, :2], values[:, 2:]
        return np.concatenate((xy - r, xy + r), axis=1)
    return values.copy()


def _peak(track, order):
    d = np.diff(track.astype(float, copy=False), n=order, axis=0)
    speed = np.linalg.norm(d, axis=-1)
    if not np.isfinite(speed).any():
        return None
    index = np.unravel_index(np.nanargmax(speed), speed.shape)
    return dict(frame=int(index[0]) + order, value=round(float(speed[index]), 3))


def _points(track):
    xy = track[:, :2] if track.ndim == 2 and track.shape[1] == 3 else track
    return xy.reshape(len(track), -1, 2)


def verify_motion(source, target, info):
    """Enforce the data contract. Report motion extrema and changes in projected contact."""
    from .causal import resolve

    check_motion(target, info, source)
    _, causal = resolve(source, target, info)
    result = dict(changed={}, overlaps=[], causal=causal)
    old_boxes, new_boxes = {}, {}
    for k, a in source.items():
        b = target[k]
        old_boxes[k], new_boxes[k] = boxes(a), boxes(b)
        diff = (a != b) & ~(np.isnan(a) & np.isnan(b))
        frames = np.flatnonzero(diff.reshape(len(a), -1).any(1))
        if not frames.size:
            continue
        # Use points and box corners individually so opposite motions cannot cancel.
        before, points = _points(a), _points(b)
        left, top, right, bottom = new_boxes[k].T
        video = info["video"]
        outside = (left >= video["width"]) | (top >= video["height"]) | (right < 0) | (bottom < 0)
        result["changed"][k] = dict(
            first=int(frames[0]), last=int(frames[-1]), count=int(frames.size),
            source_peak_step_px=_peak(before, 1), source_peak_acceleration_px=_peak(before, 2),
            peak_step_px=_peak(points, 1), peak_acceleration_px=_peak(points, 2),
            peak_velocity_change_px=_peak(points.astype(float) - before, 1),
            out_of_view_frames=int(outside.sum()),
        )

    def overlaps(tracks, a, b):
        x, y = tracks[a], tracks[b]
        return (np.maximum(x[:, :2], y[:, :2]) <= np.minimum(x[:, 2:], y[:, 2:])).all(1)

    keys = list(source)
    for i, a in enumerate(keys):
        for b in keys[i+1:]:
            if a not in result["changed"] and b not in result["changed"]:
                continue
            old = overlaps(old_boxes, a, b)
            new = overlaps(new_boxes, a, b)
            if new.any() or old.any():
                result["overlaps"].append(dict(
                    pair=[a, b], source_frames=int(old.sum()), target_frames=int(new.sum()),
                    entered=np.flatnonzero(new & ~np.r_[False, new[:-1]]).tolist()[:8],
                    exited=np.flatnonzero(~new & np.r_[False, new[:-1]]).tolist()[:8],
                ))
    return result
