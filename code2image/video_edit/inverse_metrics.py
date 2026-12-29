"""Source replay diagnostics. All distances use the source image diagonal."""

from itertools import product
import math

import numpy as np
from PIL import Image

from .cache import read

_CORNERS = np.asarray(list(product([-0.5, 0.5], repeat=3)))


def _contacts(scene, plan, events, tolerance):
    """Count distinct impacts by unordered pair. Ignore unrequested resting contacts."""
    objects = {o["id"]: o for o in scene["objects"]}
    support = {tuple(sorted((o["id"], o["resting_on"]))) for o in objects.values()
               if o.get("resting_on")}
    expected = [c for c in plan["contact_chain"] if c["confidence"] >= .5]
    pairs = {tuple(sorted(c["pair"])) for c in expected}
    uncertain = {tuple(sorted(c["pair"])) for c in plan["contact_chain"]} - pairs
    actual = []
    last = {}
    for item in events["contacts"]:
        pair = tuple(sorted(item["pair"]))
        t = item["time"] * scene["fps"]
        if not math.isfinite(t) or t < 0:
            raise ValueError("Invalid solver contact timestamp")
        if pair in uncertain:
            continue
        if item.get("method") == "particle_proximity" and pair not in pairs:
            # Nearness to a mesh bounding box alone cannot prove an extra impact.
            continue
        if pair not in pairs and (pair in support or any(objects[k]["shape"] == "plane" for k in pair)):
            continue
        # Coalesce solver chatter within one video frame.
        if t - last.get(pair, -math.inf) >= 1:
            actual.append((pair, t))
        last[pair] = t

    used, missed, matched = set(), [], []
    for contact in expected:
        pair = tuple(sorted(contact["pair"]))
        evidence = contact["evidence_frames"]
        # The planner may supply bracketing evidence from sparse source frames.
        a, b = min(evidence), max(evidence)
        candidates = [(max(a - t, t - b, 0), i, t) for i, (p, t) in enumerate(actual)
                      if p == pair and i not in used]
        if not candidates:
            missed.append(dict(pair=pair, window=[a, b]))
            continue
        error, i, t = min(candidates)
        used.add(i)
        matched.append(dict(pair=pair, window=[a, b], simulated=t, error=error))
    extra = [dict(pair=p, simulated=t) for i, (p, t) in enumerate(actual) if i not in used]
    unordered = any(a["simulated"] > b["simulated"] for a, b in zip(matched, matched[1:]))
    late = [m for m in matched if m["error"] > tolerance]
    timing = sum(m["error"] for m in matched) / scene["frames"]
    loss = (len(missed) + len(extra) + int(unordered) + timing) / max(1, len(expected))
    estimates = [e for e in events["contacts"] if e.get("method") == "particle_proximity"]
    return dict(matched=matched, missing=missed, extra=extra, wrong_order=unordered,
                particle_proximity=estimates,
                uncertain_pairs=sorted(uncertain),
                passed=not (missed or extra or late or unordered), loss=loss)


def _projection(scene, obj, position, rotation):
    """Use projected collision boxes for inexpensive candidate ranking."""
    view = np.asarray(scene["view"])
    camera = view[:3, :3] @ position + view[:3, 3]
    intrinsic = np.asarray(scene["K"])
    if camera[2] <= 1e-5:
        return None, None
    center = (intrinsic @ camera)[:2] / camera[2]
    if obj["shape"] == "sphere":
        r = intrinsic.diagonal()[:2] * obj["size"][0] / (2 * camera[2])
        return center, np.r_[center - r, center + r]
    corners = camera + (_CORNERS * obj["size"]) @ rotation.T @ view[:3, :3].T
    pixels = corners @ intrinsic.T
    uv = pixels[:, :2] / pixels[:, 2:].clip(min=1e-5)
    return center, np.r_[uv.min(axis=0), uv.max(axis=0)]


def _project_particles(scene, points):
    """Project the deformed cloud, suppressing isolated spray outliers in the box."""
    view = np.asarray(scene["view"])
    camera = points @ view[:3, :3].T + view[:3, 3]
    pixels = camera[camera[:, 2] > 1e-5] @ np.asarray(scene["K"]).T
    if not len(pixels):
        return None, None
    uv = pixels[:, :2] / pixels[:, 2:]
    return uv.mean(axis=0), np.quantile(uv, [.01, .99], axis=0).ravel()


def _iou(a, b):
    low, high = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    overlap = np.prod(np.maximum(high - low, 0))
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - overlap
    return float(overlap / max(1.e-8, union))


def _mask_iou(source, name, frame, prediction):
    with Image.open(source / "masks" / name / f"{frame:05d}.png") as image:
        mask = np.asarray(image.convert("L").resize(prediction.shape[::-1], Image.Resampling.NEAREST)) > 0
    pred = prediction > .5
    return np.count_nonzero(mask & pred) / max(1, np.count_nonzero(mask | pred))


def _support_error(obj, objects, pos, rot, initial):
    """Penalize penetration of the floor and initial gaps above known supports."""
    base = objects.get(obj.get("resting_on"))
    if not base:
        return 0.
    plane = base["shape"] == "plane"
    if not plane and not initial:
        return 0.
    top = base["position"][2] + (0. if plane else .5 * base["size"][2])
    height = obj["size"][0] if obj["shape"] == "sphere" else abs(rot[2]) @ obj["size"]
    gap = (pos[2] - top) / max(height, 1e-6) - .5
    return float(abs(gap) if initial else max(0., -gap))


def evaluate(source, scene, folder, events, *, max_contact_error=2, max_center_error=.03):
    """Compare simulated poses with independent SAM observations, never with target RGB.

    Exclude every fifth timestamp from the center and box loss. Compute real
    mask IoU only for the finalists rendered with controls. The coarse pass uses
    box IoU and the same geometry, camera and timestamps as the final pass.
    """
    tracks, info = read(source / "tracks.json"), read(source / "frames.json")
    plan = read(source / "scene_plan.json")
    rows = {(r["frame_index"], r["id"]): r for r in tracks["tracks"]
            if r["status"] == "visible" and r["confidence"] > 0}
    objects = {o["id"]: o for o in scene["objects"]}
    moving = [o for o in scene["objects"] if o["dynamic"]]
    if not moving:
        raise ValueError("Cannot invert a source with no dynamic bodies")
    dimensions = np.array([scene["width"], scene["height"]])
    scale = dimensions / [info["width"], info["height"]]
    diagonal = float(np.linalg.norm(dimensions))
    errors = {o["id"]: [] for o in moving}
    masks, residuals, supports, held_out, train = [], [], [], [], []
    controls = (folder / "controls").is_dir()
    for i in range(scene["frames"]):
        filename = f"{i:05d}.npz"
        if controls:
            with np.load(folder / "controls" / filename, allow_pickle=False) as rendered:
                mask_by_id = dict(zip(rendered["ids"].tolist(), rendered["masks"]))
        with np.load(folder / "motion" / filename, allow_pickle=False) as data:
            for obj in moving:
                name = obj["id"]
                if name + "__particles" in data:
                    points = data[name + "__particles"]
                    uv, bounds = _project_particles(scene, points)
                    support = objects.get(obj.get("resting_on"))
                    if support and support["shape"] == "plane":
                        gap = float(points[:, 2].min() - support["position"][2])
                        supports.append(max(0., -gap) / max(obj["size"][2], 1e-6))
                else:
                    pos, rot = data[name + "__pos"], data[name + "__rot"]
                    if not np.isfinite(pos).all() or not np.isfinite(rot).all():
                        raise ValueError(f"{name} at frame {i}: invalid motion")
                    supports.append(_support_error(obj, objects, pos, rot, i == 0))
                    uv, bounds = _projection(scene, obj, pos, rot)
                row = rows.get((i, name))
                if not row:
                    continue
                center = (np.asarray(row["center_px"]) + .5) * scale - .5
                error = float(np.linalg.norm(center - uv) / diagonal) if uv is not None else 1.
                iou = _iou(bounds.clip(0, np.tile(dimensions, 2)),
                           np.asarray(row["bbox_px"]) * np.tile(scale, 2)) if uv is not None else 0.
                errors[name].append(error)
                residuals.append(dict(id=name, frame=i, center_error=error))
                if controls and name in mask_by_id:
                    masks.append(_mask_iou(source, name, i, mask_by_id[name]))
                if i % 5 == 4:
                    held_out.append(error)
                else:
                    train.append((row["confidence"], error, 1 - iou))

    # A stationary vessel can be measured while all its moving contents
    # are transparent. Keep that trial diagnostic-only, with no invented
    # trajectory or perfect error score for the hidden volume.
    if not train and not all(o.get("reconstruction", {}).get("proxy") == "cavity" for o in moving):
        raise ValueError("No visible dynamic-body evidence for fitting")
    by_object = {name: dict(visible=len(values), coverage=len(values) / scene["frames"],
                            median_center_error=float(np.median(values)) if values else None)
                 for name, values in errors.items()}
    contact = _contacts(scene, plan, events, max_contact_error)
    failures = []
    for name, item in by_object.items():
        if not item["visible"]:
            failures.append(f"{name} has no visible measurements")
        elif item["median_center_error"] > max_center_error:
            failures.append(f"{name} median center error exceeds {max_center_error:g}")
    if not contact["passed"]:
        failures.append(f"contact pair, order or timing mismatch (tolerance {max_contact_error:g} frames)")
    if events.get("unfired"):
        failures.append("unfired source events")
    loss = dict(center=0., box=0., contact=contact["loss"],
                support=float(np.mean(supports)) if supports else 0.)
    if train:
        weights, centers, boxes = np.asarray(train).T
        loss.update(center=float(np.average(centers, weights=weights)),
                    box=float(np.average(boxes, weights=weights)))
    else:
        failures.append("No visible dynamic-body evidence for fitting")
    first = next((x["frame"] for x in residuals if x["center_error"] > max_center_error), None)
    return dict(passed=not failures, failures=failures, by_object=by_object, contacts=contact, terms=loss,
                median_center_error=float(np.median([x["center_error"] for x in residuals])) if residuals else None,
                mask_iou=float(np.mean(masks)) if masks else None,
                held_out_center_error=float(np.mean(held_out)) if held_out else None,
                first_center_failure=first,
                worst=sorted(residuals, key=lambda x: -x["center_error"])[:8])
