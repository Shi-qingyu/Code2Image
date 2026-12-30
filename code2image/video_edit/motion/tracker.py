"""Adapt SAM 3 instance tracks and CoTracker3 queries to pixel-space motion."""

import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from PIL import Image

from ... import runtime


def _sam_ids(objects):
    # SAM writes each ID as a directory name and enforces its own ID format.
    names = {obj["key"] for obj in objects}
    for index, obj in enumerate(objects):
        key = obj["key"]
        if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,47}", key) and "__" not in key:
            yield key
        else:
            name = f"instance{index}"
            while name in names:
                name += "x"
            names.add(name)
            yield name


def _sam(frames, objects, video, out, python, model, device):
    if not model:
        raise ValueError("Provide sam_model or an existing tracks.json for box and circle tracks")
    size = [video["width"], video["height"]] * 2
    prompts = []
    for obj, name in zip(objects, _sam_ids(objects), strict=True):
        box = obj.get("bbox_2d")
        if "bbox_px" in obj:
            pixels = np.asarray(obj["bbox_px"], dtype=float)
            if pixels.shape != (4,):
                raise ValueError(f"{obj['key']}: expected bbox_px [x1, y1, x2, y2]")
            box = (pixels / size * 1000).tolist()
        if box is None:
            raise ValueError(f"{obj['key']}: SAM 3 needs an anchor bbox_px")
        prompts.append(dict(id=name, keyframe=obj.get("frame_index", obj.get("keyframe", 0)),
                            bbox_2d=box, first_seen=obj.get("first_seen", 0),
                            observations=obj.get("observations", [])))
    local = Path(model).expanduser()
    job = dict(frames=[p.resolve() for p in frames], out=out.resolve(), inventory={"objects": prompts},
               device=device, seed=0, model=local.resolve() if local.exists() else model)
    runtime.run_worker(python or sys.executable, "video_edit.tracking", job, None)
    return out / "tracks.json"


def _boxes(path, objects, count, out, *, cached, reuse_masks=False):
    groups = {}
    for row in json.loads(path.read_text(encoding="utf-8"))["tracks"]:
        groups.setdefault(str(row["id"]), []).append(row)
    result, used, masks = {}, set(), None
    root = path.resolve().parent
    # Existing video_edit caches already follow the API's mask layout. Expose the
    # directory read-only to the worker instead of copying T PNGs for every edit.
    reuse = reuse_masks and cached and all(
        str(obj.get("track_id", obj["key"])) == obj["key"] and obj["key"] in groups
        and all(not row.get("mask_path")
                or row["mask_path"] == f"masks/{obj['key']}/{row['frame_index']:05d}.png"
                for row in groups[obj["key"]])
        for obj in objects
    )
    for obj, name in zip(objects, _sam_ids(objects), strict=True):
        key = obj["key"]
        if cached:
            candidates = [key, str(obj.get("id", key)), name]
            default = next((item for item in candidates if item in groups), key)
            name = str(obj.get("track_id", default))
        if name not in groups or name in used:
            raise ValueError(f"{key}: missing or reused track {name!r}, specify track_id")
        used.add(name)
        circle = obj["representation"] == "center_radius"
        motion = np.full((count, 3 if circle else 4), np.nan, dtype=np.float32)
        seen = set()
        for row in groups[name]:
            i = row["frame_index"]
            if type(i) is not int or not 0 <= i < count or i in seen:
                raise ValueError(f"{key}: invalid or duplicate frame {i!r}")
            seen.add(i)
            if row["status"] != "visible":
                continue
            box = np.asarray(row["bbox_px"], dtype=float)
            if box.shape != (4,) or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
                raise ValueError(f"{key}: invalid visible box at frame {i}")
            if circle:
                # Use the average of horizontal and vertical radii.
                center = (box[:2] + box[2:]) / 2
                motion[i] = (*center, (box[2:] - box[:2]).mean() / 2)
            else:
                motion[i] = box
            if row.get("mask_path"):
                src = (root / row["mask_path"]).resolve()
                if not src.is_relative_to(root) or src.suffix.lower() != ".png" or not src.is_file():
                    raise ValueError(f"{key}: invalid mask path at frame {i}")
                if reuse:
                    masks = root / "masks"
                    continue
                masks = out / "masks"
                dest = masks / key / f"{i:05d}.png"
                if src != dest.resolve():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dest)
        result[key] = motion
    return result, masks


def _points(frames, objects, video, repo, checkpoint, device):
    if not checkpoint or not Path(checkpoint).is_file():
        raise ValueError("Provide a local CoTracker3 offline checkpoint for skeleton and point tracks")
    width, height = video["width"], video["height"]
    queries, spans = [], {}
    for obj in objects:
        key = obj["key"]
        frame = obj.get("frame_index", 0)
        xy = np.asarray(obj.get("keypoints_px"), dtype=np.float32)
        if type(frame) is not int or not 0 <= frame < len(frames):
            raise ValueError(f"{key}: invalid query frame {frame!r}")
        if (xy.ndim != 2 or xy.shape[1] != 2 or not len(xy)
                or not np.all((0 <= xy) & (xy < [width, height]))):
            raise ValueError(f"{key}: CoTracker needs in-frame keypoints_px [[x, y], ...]")
        spans[key] = slice(len(queries), len(queries) + len(xy))
        queries.extend((frame, x, y) for x, y in xy)

    import torch

    if repo:
        sys.path.insert(0, str(Path(repo).resolve()))
    try:
        from cotracker.predictor import CoTrackerPredictor
    finally:
        if repo:
            sys.path.pop(0)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = CoTrackerPredictor(checkpoint=str(checkpoint), offline=True, window_len=60)
    predictor.to(device).eval()
    rgb = np.empty((len(frames), height, width, 3), dtype=np.uint8)
    for i, path in enumerate(frames):
        with Image.open(path) as image:
            rgb[i] = image.convert("RGB")
    with torch.inference_mode():
        clip = torch.from_numpy(rgb).permute(0, 3, 1, 2)[None].to(device, dtype=torch.float32)
        q = torch.tensor(queries, dtype=torch.float32, device=device)[None]
        xy, visibility = predictor(clip, queries=q, backward_tracking=True)
        points = xy[0].float().cpu().numpy()
        visible = visibility[0].reshape(len(frames), len(queries)).cpu().numpy() > 0.5
        points[~visible] = np.nan
    return {key: points[:, span].copy() for key, span in spans.items()}


def track(frames: list[Path], info: dict, out: Path, *, tracks: Path | None = None,
          sam_python=None, sam_model=None, cotracker_repo=None, cotracker_checkpoint=None,
          device="cuda", reuse_masks=False) -> tuple[dict[str, np.ndarray], Path | None]:
    """Use all source frames for inference. Cached SAM tracks can also be read without RGB."""
    video = info["video"]
    boxes = [o for o in info["objects"] if o["representation"] in ("bbox", "center_radius")]
    points = [o for o in info["objects"] if o["representation"] in ("skeleton", "points")]
    if (points or (boxes and tracks is None)) and len(frames) != video["num_frames"]:
        raise ValueError("Tracking requires one RGB image per source frame")
    out.mkdir(parents=True, exist_ok=True)
    motion, masks = {}, None
    if boxes:
        path = (Path(tracks) if tracks is not None else
                _sam(frames, boxes, video, out, sam_python, sam_model, device))
        motion, masks = _boxes(path, boxes, video["num_frames"], out, cached=tracks is not None,
                               reuse_masks=reuse_masks)
    if points:
        motion.update(_points(frames, points, video, cotracker_repo, cotracker_checkpoint, device))
    return motion, masks
