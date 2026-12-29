"""Seed frame zero from registered keyframe assets and sparse source tracks.

Only a few camera rays per dynamic object are needed. The observations describe
uncertain motion to GPT, never a trajectory for the simulator to follow.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..runtime import write_json
from .cache import read
from .primitives import bounds


def _background(source, out, scene, tracks):
    """Restore clear frame-zero pixels where a later resting object leaked into the median."""
    size = (scene["width"], scene["height"])
    sx, sy = np.array(size) / scene["source_size"]
    margin = max(2, round(.015 * size[1]))
    occupied = Image.new("L", size)
    later = Image.new("L", size)
    protect, restore = ImageDraw.Draw(occupied), ImageDraw.Draw(later)
    for obj in scene["objects"]:
        if not (obj.get("asset") or obj.get("parts")):
            continue
        rows = tracks[obj["id"]]
        for i, row in rows.items():
            # When the initial mask is missing the first observation can be
            # occluded in frame zero. Keep the multi-frame estimate there.
            initial = i == 0 or 0 not in rows
            if not initial and not obj["dynamic"]:
                continue
            left, top, right, bottom = row["bbox_px"]
            # Leave room for incomplete silhouettes and cast shadows at rest.
            pad = margin if initial else margin + .20 * max((right-left)*sx, (bottom-top)*sy)
            draw = protect if initial else restore
            draw.rectangle((left*sx-pad, top*sy-pad, right*sx+pad, bottom*sy+pad), fill=255)
    later.paste(0, mask=occupied)
    with Image.open(source / "frames/00000.png") as frame, Image.open(scene["background"]) as plate:
        mask = later.filter(ImageFilter.GaussianBlur(margin / 3))
        rgb = frame.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        Image.composite(rgb, plate.convert("RGB"), mask).save(out / "background.png")
    scene["background"] = str(source / "keyframes/background.png")


def _centers(obj, rows, frames, eye, view, pixel_to_ray):
    # The registered asset origin need not project to the mask centroid.
    # Transfer the *change* in the observed image center to preserve this offset.
    anchor = np.asarray(obj["position"], float)
    depth = view[2, :3] @ anchor + view[2, 3]
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError(f"{obj['id']}: invalid registered depth")
    reference = np.asarray(rows[obj["keyframe"]]["center_px"])
    pixels = np.array([rows[i]["center_px"] for i in frames])
    rays = (anchor - eye) / depth + (pixels - reference) @ pixel_to_ray[:, :2].T
    depths = np.full(len(frames), depth)
    if obj.get("resting_on"):
        # Intersect rays with the registered center height. Near the horizon
        # or after leaving the support this estimate can become unbounded.
        hit = np.divide(anchor[2] - eye[2], rays[:, 2], out=depths.copy(),
                        where=np.abs(rays[:, 2]) > .01)
        plausible = (hit > .7 * depth) & (hit < 1.3 * depth)
        depths[plausible] = hit[plausible]
    return eye + depths[:, None] * rays


def _seed(obj, rows, eye, view, pixel_to_ray, fps):
    visible = sorted(rows)
    key = obj.get("keyframe")
    hints = dict(keyframe=key, first_visible=visible[0] if visible else None,
                 frame_zero_observed=0 in rows, initial_prior="registered", samples=[])
    position = np.array(obj["position"], float)
    if not obj["dynamic"] or "fill" in obj:
        return position, hints
    if key not in rows:
        raise ValueError(f"{obj['id']}: missing visible asset keyframe {key}")

    # Keep the first contiguous observations for a velocity cue. Never take
    # differences across an occlusion or between widely separated keyframes.
    first = visible[0]
    early = [first]
    for i in range(first + 1, first + 5):
        if i not in rows:
            break
        early.append(i)
    sample = [visible[i] for i in np.linspace(0, len(visible) - 1, 10 - len(early), dtype=int)]
    frames = sorted({key, *early, *sample})
    centers = _centers(obj, rows, frames, eye, view, pixel_to_ray)
    hints["samples"] = [[i, *p.round(5).tolist(), round(rows[i]["confidence"], 3)]
                        for i, p in zip(frames, centers)]
    position = centers[0].copy()
    hints["initial_prior"] = "first_visible" if first else "visible"
    if len(early) > 1:
        velocity = np.median(np.diff(centers[:len(early)], axis=0), axis=0) * fps
        hints.update(early_frames=[first, early[-1]], early_velocity=velocity.round(5).tolist())
        # Avoid large invented displacements for late entries. Keep the first
        # observed center as an explicitly marked prior for GPT in that case.
        if 0 < first <= len(early) - 1:
            position -= velocity * first / fps
            hints["initial_prior"] = "extrapolated"
    bottom = (-bounds(obj["parts"], obj["rotation"])[0][2]
              if obj.get("parts") else obj["size"][2] / 2)
    position[2] = max(position[2], bottom)
    return position, hints


def initialize(source, out, *, tracks_source=None):
    """Write a scene for direct GPT initialization and its compact source evidence."""
    scene = read(source / "scene_assets.json")
    objects = {obj["id"]: obj for obj in scene["objects"]}
    tracks = {name: {} for name in objects}
    for row in read((tracks_source or source) / "tracks.json")["tracks"]:
        if row["id"] not in tracks:
            raise ValueError(f"{row['id']}: track missing from scene_assets.json, rebuild assets")
        if row["status"] == "visible":
            tracks[row["id"]][row["frame_index"]] = row
    eye = np.asarray(scene["camera_position"])
    view = np.asarray(scene["view"])
    pixel_to_ray = view[:3, :3].T @ np.linalg.inv(scene["source_K"])
    positions, motion = {}, {}
    for name, obj in objects.items():
        positions[name], motion[name] = _seed(obj, tracks[name], eye, view, pixel_to_ray, scene["fps"])
    # A fill may be invisible or only become visible when spilled. Its initial
    # location follows the vessel cavity, independently of object ordering.
    for name, obj in objects.items():
        if "fill" in obj:
            vessel = obj["fill"]["container"]
            positions[name] += positions[vessel] - objects[vessel]["position"]
            motion[name].update(initial_prior="container", container=vessel)
    for name, obj in objects.items():
        # SAM 3D bakes the keyframe orientation into the asset. Parametric
        # geometry keeps its canonical local frame and a separate rotation.
        obj.update(position=positions[name].tolist(),
                   rotation=obj["rotation"] if obj.get("parts") else np.eye(3).tolist(),
                   depth=float(np.linalg.norm(positions[name] - eye)))
    if "source_size" in scene:
        _background(source, out, scene, tracks)
    write_json(out / "scene.json", scene)
    write_json(out / "keyframes.json", dict(
        samples_columns=["i", "x", "y", "z", "confidence"], motion=motion))
