"""M3. Estimate metric object poses using M1 masks and the shared M2 camera.

These measurements initialize the inverse problem. They are never commands
to the simulator. SAM's orientation is baked into each asset at its own anchor.
"""

import json
from pathlib import Path
import sys

import numpy as np

from ..runtime import write_json
from .assets import _visible_mask
from .cache import read


def _project(points, K, view):
    camera = points @ view[:3, :3].T + view[:3, 3]
    projected = camera @ K.T
    return projected[..., :2] / projected[..., 2:].clip(min=1.e-6)


def _geometry(obj):
    if obj["shape"] == "sphere":
        # Equal-area directions. A spherical silhouette is independent of spin.
        z = np.linspace(-1., 1., 1024)
        angle = np.arange(len(z)) * np.pi * (3 - np.sqrt(5.))
        radial = np.sqrt(1 - z*z)
        return np.column_stack((radial*np.cos(angle), radial*np.sin(angle), z)) * obj["size"][0]/2
    import trimesh
    points = np.asarray(trimesh.load_mesh(obj["mesh"], process=False).vertices)
    indices = np.r_[np.arange(0, len(points), max(1, len(points)//1500)),
                    points.argmax(0), points.argmin(0)]
    return points[indices].astype(float)


def _flow(previous, current, old_mask, new_mask):
    """Track only interior features with a forward/backward consistency check."""
    import cv2
    valid = cv2.erode(old_mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    corners = cv2.goodFeaturesToTrack(previous, 64, .01, 4, mask=valid)
    if corners is None:
        return None
    after, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, None)
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(current, previous, after, None)
    xy = np.rint(after[:, 0]).astype(int)
    select = (ok[:, 0] == 1) & (ok_back[:, 0] == 1)
    select &= (np.linalg.norm(back[:, 0] - corners[:, 0], axis=1) < 1.5)
    select &= np.all((xy >= 0) & (xy < np.array(current.shape[::-1])), axis=1)
    good = np.flatnonzero(select)
    good = good[new_mask[xy[good, 1], xy[good, 0]]]
    if len(good) < 4:
        return None
    return corners[good, 0], after[good, 0]


def _correspondences(points, pos, rot, K, view, flow):
    """Associate tracked pixels with the front surface of the last known pose."""
    from scipy.spatial import cKDTree
    if flow is None:
        return None
    start, end = flow
    world = points @ rot.T + pos
    uv = _project(world, K, view)
    depth = world @ view[2, :3] + view[2, 3]
    distance, indices = cKDTree(uv).query(start, k=min(12, len(uv)))
    # Nearby back-face samples can be a better 2D match than front samples.
    keep = distance <= np.maximum(2., .035 * np.ptp(uv, axis=0).max())
    which = np.where(keep, depth[indices], np.inf).argmin(axis=1)
    good = np.flatnonzero(keep.any(axis=1))
    if len(good) < 4:
        return None
    return points[indices[good, which[good]]], end[good]


def _fit(points, mask, K, view, previous, previous_R, support, sphere, pairs):
    """Robust perspective fit to contour extents, flow and a support hypothesis."""
    import cv2
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    y, x = np.nonzero(mask)
    hull = cv2.convexHull(np.column_stack((x, y)).astype(np.float32))[:, 0]
    u, v = (hull.min(0) + hull.max(0)) / 2
    ray = view[:3, :3].T @ np.linalg.solve(K, [u, v, 1.])
    eye = -view[:3, :3].T @ view[:3, 3]
    radius = .5 * np.ptp(points, axis=0).max()
    half_z = radius if sphere else -float((points @ previous_R[2]).min())
    last_z = view[2, :3] @ previous + view[2, 3]
    span = max(2., float(np.ptp(hull, axis=0).max()))
    # Infer distance from angular diameter for free spheres; for a body on a
    # known plane a center ray supplies a second, independent depth estimate.
    depth = (2 * radius * K[0, 0] / span) if sphere else last_z
    clipped = (hull.min(0) < 1).any() or (hull.max(0) >= np.array(mask.shape[::-1])-2).any()
    if clipped:
        depth = last_z
    if support is not None and ray[2] < -.005:
        hit = (support + half_z - eye[2]) / ray[2]
        if .70 * depth < hit < 1.30 * depth:
            depth = hit
        else:
            # The body may have left the support.
            support = None
    guess = eye + depth * ray
    angles = np.arange(16) * (2 * np.pi / 16)
    directions = np.stack((np.cos(angles), np.sin(angles)))
    target = (hull @ directions).max(axis=0)
    eps = max(1.5, span * .035)
    orient = not sphere or pairs is not None

    def unpack(params):
        rot = (Rotation.from_rotvec(params[3:]).as_matrix() @ previous_R
               if orient else previous_R)
        return params[:3], rot

    def residual(params):
        center, rot = unpack(params)
        cloud = points if sphere else points @ rot.T
        uv = _project(cloud + center, K, view)
        if clipped:
            uv = uv.clip(0, np.array(mask.shape[::-1])-1)
        errors = list(((uv @ directions).max(axis=0) - target) / eps)
        if pairs is not None:
            coords, flow = pairs
            diff = _project(coords @ rot.T + center, K, view) - flow
            errors.extend((diff / eps).ravel())
        base = center[2] + cloud[:, 2].min()
        errors.append(min(0., base) / (.02 * radius))
        if support is not None:
            errors.append((base - support) / (.04 * radius))
        errors.append(((center - guess) @ view[2, :3]) / (.07 * depth))
        errors.extend(params[3:] / .35)
        return errors

    initial = np.r_[guess, np.zeros(3)] if orient else guess
    fit = least_squares(residual, initial, loss="soft_l1", max_nfev=25)
    pos, rot = unpack(fit.x)
    if not np.isfinite(pos).all() or view[2, :3] @ pos + view[2, 3] <= 0:
        raise ValueError("Non-finite or behind-camera pose")
    if support is not None:
        base = pos[2] - radius if sphere else pos[2] + (points @ rot[2]).min()
        if abs(base - support) < radius * .1:
            pos[2] += support - base
    return pos, rot


def _fill(positions, rotations, observed):
    """Interpolate short gaps. Extrapolated ends remain explicitly unobserved."""
    from scipy.spatial.transform import Rotation, Slerp
    known = np.flatnonzero(observed)
    if not len(known):
        raise ValueError("No measured pose")
    t = np.arange(len(positions))
    for axis in range(3):
        positions[:, axis] = np.interp(t, known, positions[known, axis])
    if len(known) == 1:
        rotations[:] = rotations[known[0]]
        return
    rotations[:] = Slerp(known, Rotation.from_matrix(rotations[known]))(
        t.clip(known[0], known[-1])).as_matrix()
    for indices in (known[:5], known[::-1][:5]):
        edge = indices[0]
        extra = t[t < edge] if edge == known[0] else t[t > edge]
        if len(extra):
            # Use short local velocity samples for late entry and early exit.
            v = np.median(np.diff(positions[indices], axis=0) /
                          np.diff(indices)[:, None], axis=0)
            positions[extra] += (extra - edge)[:, None] * v


def _quality(mask, uv):
    import cv2
    silhouette = np.zeros(mask.shape, np.uint8)
    hull = cv2.convexHull(np.rint(uv).astype(np.int32))
    cv2.fillConvexPoly(silhouette, hull, 1)
    overlap = np.count_nonzero(mask & silhouette) / np.count_nonzero(mask | silhouette)
    yy, xx = np.nonzero(mask)
    center = np.array([xx.mean(), yy.mean()])
    predicted = (uv.min(0) + uv.max(0)) * .5
    error = float(np.linalg.norm(center - predicted) / np.linalg.norm(mask.shape))
    return overlap, error


def _estimate_object(source, scene, obj, rows, objects):
    import cv2
    K, view = np.array(scene["source_K"]), np.array(scene["view"])
    count = scene["frames"]
    size = tuple(scene["source_size"])
    positions = np.tile(np.array(obj["position"], float), (count, 1))
    rotations = np.tile(np.eye(3), (count, 1, 1))
    observed = np.array([i in rows and rows[i]["status"] == "visible" for i in range(count)])
    confidence = np.array([rows[i]["confidence"] if observed[i] else 0. for i in range(count)], float)
    rot_conf = np.zeros(count)
    if obj["shape"] == "plane":
        return positions, rotations, observed, confidence, rot_conf, dict(proxy="plane")
    if "fill" in obj and not observed.any():
        return positions, rotations, observed, confidence, rot_conf, dict(proxy="cavity", coverage=0.)
    points = _geometry(obj)
    sphere = obj["shape"] == "sphere"
    deformable = obj.get("simulation_material") in ("elastic", "plastic", "liquid", "sand")
    base = objects.get(obj.get("resting_on"))
    support = None
    if base and not base["dynamic"]:
        support = base["position"][2] + (0 if base["shape"] == "plane" else base["size"][2]/2)
    key = obj["keyframe"]
    if not observed[key]:
        raise ValueError(f"{obj['id']}: missing anchor mask")
    ious, errors = {}, {}
    # Propagate outwards from the local asset's orientation. Each direction
    # starts at identity so the SAM keyframe orientation is never applied twice.
    for direction in (1, -1):
        last_img = last_mask = None
        previous = key
        for i in range(key, count if direction == 1 else -1, direction):
            if not observed[i]:
                continue
            mask = _visible_mask(source, obj["id"], rows[i], size)
            if deformable:
                # A spreading silhouette does not imply an approaching or rotating
                # rigid mesh. Use centroid motion at the anchor depth as a prior.
                if i != key:
                    anchor = np.asarray(rows[key]["center_px"])
                    delta = np.asarray(rows[i]["center_px"]) - anchor
                    depth = view[2, :3] @ positions[key] + view[2, 3]
                    positions[i] = positions[key] + view[:3, :3].T @ np.linalg.solve(K, [*delta, 0.]) * depth
            elif obj["dynamic"]:
                frame = cv2.imread(str(source / "frames" / f"{i:05d}.png"), cv2.IMREAD_GRAYSCALE)
                if frame is None or frame.shape != mask.shape:
                    raise ValueError(f"Missing or wrong-sized frame {i}")
                if i != key:
                    flow = (_flow(last_img, frame, last_mask, mask)
                            if abs(i-previous) == 1 else None)
                    pairs = _correspondences(points, positions[previous], rotations[previous],
                                             K, view, flow)
                    positions[i], rotations[i] = _fit(
                        points, mask, K, view, positions[previous], rotations[previous],
                        support, sphere, pairs)
                    rot_conf[i] = confidence[i] * (0.25 if pairs is None else .75)
                    if sphere and pairs is None:
                        rot_conf[i] = 0.
                last_img, last_mask, previous = frame, mask, i
            uv = _project(points @ rotations[i].T + positions[i], K, view)
            ious[i], errors[i] = _quality(mask, uv)
            confidence[i] = rows[i]["confidence"] * (1. if deformable else ious[i])
    _fill(positions, rotations, observed)
    if sphere:
        positions[:, 2] = np.maximum(positions[:, 2], obj["size"][2] / 2)
    else:
        positions[:, 2] = np.maximum(positions[:, 2], -(rotations[:, 2] @ points.T).min(1))
    summary = dict(keyframe=key, coverage=float(observed.mean()), centroid_prior=deformable,
                   median_center_error=float(np.median(list(errors.values()))),
                   median_projected_hull_iou=float(np.median(list(ious.values()))),
                   weak_frames=np.flatnonzero(confidence < .35).tolist(),
                   unobserved=np.flatnonzero(~observed).tolist(),
                   weak_rotation=np.flatnonzero(rot_conf < .35).tolist())
    return positions, rotations, observed, confidence, rot_conf, summary


def estimate(job):
    source, out = Path(job["source"]), Path(job["out"])
    scene = read(source / "scene_assets.json")
    objects = {obj["id"]: obj for obj in scene["objects"]}
    tracks = {name: {} for name in objects}
    for row in read(source / "tracks.json")["tracks"]:
        tracks[row["id"]][row["frame_index"]] = row
    ids = list(objects)
    measurements, metrics = [], {}
    for k, obj in objects.items():
        pos, rot, obs, conf, spin, summary = _estimate_object(source, scene, obj, tracks[k], objects)
        metrics[k] = summary
        measurements.append((pos, rot, obs, conf, spin))
    poses = {k: np.stack(values, axis=1) for k, values in zip(
        ("positions", "rotations", "observed", "confidence", "rotation_confidence"),
        zip(*measurements))}
    # A vessel's SAM anchor can be well after frame zero. Initialize its fill
    # inside the actual initial cavity, even if surface pixels first appear later.
    for j, obj in enumerate(objects.values()):
        if "fill" not in obj:
            continue
        parent = obj["fill"]["container"]
        v = ids.index(parent)
        local = np.asarray(obj["position"]) - objects[parent]["position"]
        center = poses["positions"][:, v] + poses["rotations"][:, v] @ local
        if poses["observed"][:, j].any():
            poses["positions"][:, j] += center[0] - poses["positions"][0, j]
            poses["rotations"][0, j] = poses["rotations"][0, v]
        else:
            # Only the visual preview follows the vessel. The solver receives
            # frame zero and a free material body with no measured trajectory.
            poses["positions"][:, j] = center
            poses["rotations"][:, j] = poses["rotations"][:, v]
    if not all(np.isfinite(v).all() for v in poses.values()):
        raise ValueError("Non-finite pose measurements")
    for j, obj in enumerate(objects.values()):
        pos = poses["positions"][0, j]
        obj.update(position=pos.tolist(), rotation=poses["rotations"][0, j].tolist(),
                   depth=float(np.linalg.norm(pos - scene["camera_position"])))
    folder = out / "visual_replay" / "motion"
    folder.mkdir(parents=True, exist_ok=True)
    for t in range(scene["frames"]):
        frame = {}
        for j, name in enumerate(ids):
            frame[f"{name}__pos"] = poses["positions"][t, j]
            frame[f"{name}__rot"] = poses["rotations"][t, j]
            # Occlusion and leaving the frustum do not delete a body.
            frame[f"{name}__present"] = True
        np.savez(folder / f"{t:05d}.npz", **frame)
    np.savez(out / "poses.npz", ids=np.asarray(ids, dtype=str), **poses)
    write_json(out / "pose_metrics.json", dict(objects=metrics))
    write_json(out / "scene.json", scene)


if __name__ == "__main__":
    estimate(json.load(sys.stdin))
